"""Nonblocking, explicitly owned collection-to-training handoff.

The caller supplies all 40 fresh ``audit_episode`` receipts and freshly read
collector progress snapshots, stops all launchers before polling, and persists
the returned dict. Only the exact planned GPU4 Qwen process can receive SIGTERM.
Collectors, teachers, other Qwen services and external GPU jobs are never killed.
No state files, sleeps, downloads or CUDA contexts are created here.
"""
import hashlib
import json
import os
from pathlib import Path
import signal
from collections import Counter

from .paths import ISAAC_PYTHON, RUN_ROOT, TASK, require_server
from .task_contract import AGENTS, TRAINING_SHAPES, DEMONSTRATIONS_PER_SHAPE

TERMINAL = {"collection_stopped", "collection_complete", "failed", "complete"}
QWEN_MODULE = TASK + ".serve_qwen"
COLLECT_MODULE = TASK + ".collect_and_train"


def _same(actual, expected):
    return actual is not None and all(actual.get(key) == expected.get(key)
                                      for key in ("pid", "start_ticks", "uid", "command"))


def _alive(row):
    return row is not None and row["state"] not in ("Z", "X", "x")


def _collection_process(row):
    args = row["command"]
    return COLLECT_MODULE in args or any(Path(arg).name == "cover_objects_teacher.py" for arg in args)


class LinuxProcesses:
    """Read /proc and use a pidfd; never signal a numeric PID directly."""

    def read(self, pid):
        base = Path("/proc") / str(int(pid))
        try:
            stat = (base / "stat").read_text().rsplit(")", 1)[1].split()
            status = (base / "status").read_text().splitlines()
            uids = next(line.split()[1:] for line in status if line.startswith("Uid:"))
            args = (base / "cmdline").read_bytes().split(b"\0")
            # Mixed real/effective/saved/fs UID cannot qualify as our process.
            uid = int(uids[0]) if len(set(uids)) == 1 else None
            result = dict(pid=int(pid), start_ticks=stat[19], state=stat[0], uid=uid,
                          command=[os.fsdecode(arg) for arg in args if arg])
            after = (base / "stat").read_text().rsplit(")", 1)[1].split()
            if after[19] != result["start_ticks"]:
                raise RuntimeError("Process identity changed while reading /proc")
            return result
        except (FileNotFoundError, ProcessLookupError):
            return None

    def scan(self):
        rows = [self.read(path.name) for path in Path("/proc").iterdir() if path.name.isdigit()]
        return [row for row in rows if row is not None]

    def terminate_exact(self, expected):
        require_server()
        args = expected["command"]
        if len(args) != 11:
            raise ValueError("Only the planned Qwen command can be retired")
        qwen_retirement_plan(dict(task=TASK, gpu=4, pid=expected["pid"], model=args[4]),
                             expected=expected | {"state": "S"}, port=args[8], audit=args[10])
        try:
            fd = os.pidfd_open(expected["pid"], 0)
        except ProcessLookupError:
            return "already_exited"
        try:
            current = self.read(expected["pid"])
            if not _alive(current):
                return "already_exited"
            if not _same(current, expected) or current["uid"] != os.getuid():
                return "identity_mismatch"
            # A second task scan closes the normal drain-to-signal window.
            # The caller must also quiesce launchers; a new concurrent launch is
            # forbidden throughout the handoff, not controlled by this helper.
            if any(_alive(row) and _collection_process(row) for row in self.scan()):
                return "collection_became_active"
            if not _same(self.read(expected["pid"]), expected):
                return "identity_mismatch"
            try:
                signal.pidfd_send_signal(fd, signal.SIGTERM)
            except ProcessLookupError:
                return "already_exited"
            return "sigterm_sent"
        finally:
            os.close(fd)


def qwen_retirement_plan(metadata, *, expected, port, audit):
    """Bind captured /health metadata to an independently captured /proc identity.

    ``expected`` is a LinuxProcesses.read() snapshot. The metadata must be from
    that service, not inferred from a port or process name. Preserve the plan;
    do not automatically refresh it after a PID/identity mismatch.
    """
    audit = Path(audit)
    if (metadata.get("task") != TASK or metadata.get("gpu") != 4
            or metadata.get("pid") != expected.get("pid") or not metadata.get("model")
            or expected.get("uid") != os.getuid() or not str(expected.get("start_ticks", "")).isdigit()
            or not _alive(expected) or not 1 <= int(port) <= 65535
            or not audit.is_absolute() or ".." in audit.parts
            or not audit.is_relative_to(RUN_ROOT / "logs")):
        raise ValueError("Invalid owned GPU4 Qwen metadata/identity")
    command = [str(ISAAC_PYTHON), "-m", QWEN_MODULE, "--model", metadata["model"],
               "--gpu", "4", "--port", str(port), "--audit", str(audit)]
    if expected.get("command") != command:
        raise ValueError("Qwen command does not exactly match metadata and plan")
    identity = {key: expected[key] for key in ("pid", "start_ticks", "uid", "command")}
    payload = dict(metadata=dict(metadata), expected=identity, port=int(port), audit=str(audit))
    return payload | {"sha256": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()}


def _audit_digest(audits):
    if len(audits) != 40:
        raise ValueError("Handoff requires 40 fresh full raw audit receipts")
    for key in ("source", "episode_id", "source_sha256"):
        if len({row[key] for row in audits}) != 40:
            raise ValueError("Repeated audited episode identity")
    if len({(row["shape"], row["spawn_seed"]) for row in audits}) != 40:
        raise ValueError("Repeated audited shape/seed")
    if Counter(row["shape"] for row in audits) != Counter(dict.fromkeys(TRAINING_SHAPES, DEMONSTRATIONS_PER_SHAPE)):
        raise ValueError("Handoff requires 20 audited rectangle and 20 audited cylinder successes")
    for row in audits:
        if (row.get("passed") is not True or row.get("frames", 0) <= 0
                or set(row.get("videos", {})) != {*(f"{agent}_wrist" for agent in AGENTS), "external_north", "external_south"}
                or any(count != row["frames"] for count in row["videos"].values())
                or not row.get("metadata_sha256") or not isinstance(row.get("inspection_images"), dict)
                or not {"inspect", "verify_object", "verify_cover"}.issubset(row.get("approved_boundaries", []))):
            raise ValueError("Incomplete full raw audit receipt")
    return hashlib.sha256(json.dumps(audits, sort_keys=True).encode()).hexdigest()


def poll_handoff(*, audits, collectors, plan, launchers_quiesced, previous=None, processes=None):
    """One drain/retirement step; persist result and call again with fresh progress.

    Collector entries are ``{run, phase, owner, worker}``; identities use pid and
    start_ticks from their progress. Nonterminal stale progress fails closed.
    The 40 receipts must come directly from the caller's full audit loop; their
    presence is not a substitute for running the audits against the inventory.
    """
    digest = _audit_digest(audits)
    # Reconstruct the plan every poll to reject tampering with its identity.
    validated = qwen_retirement_plan(plan["metadata"], expected=plan["expected"] | {"state": "S"},
                                     port=plan["port"], audit=plan["audit"])
    if validated != plan:
        raise ValueError("Qwen retirement plan changed")
    result = dict(phase="waiting_for_collection_drain", audit_sha256=digest,
                  plan_sha256=plan["sha256"], blockers=[],
                  signal="sigterm_sent" if previous and previous.get("signal") == "sigterm_sent" else None)
    if previous and (previous.get("audit_sha256") != digest or previous.get("plan_sha256") != plan["sha256"]):
        raise ValueError("Handoff provenance changed between polls")
    if not launchers_quiesced:
        result["blockers"].append({"reason": "launchers_not_quiesced"})
        return result
    if not collectors or len({row["run"] for row in collectors}) != len(collectors):
        raise ValueError("Explicit unique collector snapshots are required")
    if processes is None:
        require_server()
        processes = LinuxProcesses()
    for row in collectors:
        if row["phase"] not in TERMINAL:
            result["blockers"].append(dict(run=row["run"], reason="collector_not_terminal"))
        for role in ("owner", "worker"):
            identity = row.get(role)
            current = processes.read(identity["pid"]) if identity else None
            if _alive(current) and str(current["start_ticks"]) == str(identity["start_ticks"]):
                result["blockers"].append(dict(run=row["run"], role=role, pid=current["pid"], reason="process_live"))
    for row in processes.scan():
        if _alive(row) and _collection_process(row):
            result["blockers"].append(dict(pid=row["pid"], reason="collection_process_present"))
    if result["blockers"]:
        return result
    expected = plan["expected"]
    current = processes.read(expected["pid"])
    if not _alive(current):
        return result | {"phase": "handoff_complete", "qwen": "absent_or_exited"}
    if not _same(current, expected):
        return result | {"phase": "identity_mismatch", "blockers": [{"reason": "qwen_identity_mismatch"}]}
    if previous and previous.get("signal") == "sigterm_sent":
        return result | {"phase": "waiting_for_qwen_exit", "signal": "sigterm_sent"}
    outcome = processes.terminate_exact(expected)
    phase = {"sigterm_sent": "waiting_for_qwen_exit", "already_exited": "handoff_complete",
             "identity_mismatch": "identity_mismatch", "collection_became_active": "waiting_for_collection_drain"}[outcome]
    return result | {"phase": phase, "signal": outcome}


def training_memory_status(*, gpu, free_mib, processes, owned_pids, required_mib=85000):
    """Classify a fresh nvidia-smi snapshot; diagnostic only, never signals.

    ``processes`` contains GPU-indexed rows with pid/used_mib. ``owned_pids``
    must contain only identities independently verified live by the caller.
    Remaining unavailable memory can also include graphics/reserved allocations.
    """
    if gpu not in (0, 4) or min(free_mib, required_mib) < 0 or required_mib == 0:
        raise ValueError("Invalid permitted GPU/memory threshold")
    rows = [row for row in processes if row["gpu"] == gpu]
    owned = [row for row in rows if row["pid"] in owned_pids]
    external = [row for row in rows if row["pid"] not in owned_pids]
    phase = "training_gpu_ready" if free_mib >= required_mib else (
        "waiting_for_owned_gpu_release" if owned else "waiting_external_gpu")
    return dict(phase=phase, gpu=gpu, free_mib=free_mib, required_mib=required_mib,
                shortfall_mib=max(0, required_mib-free_mib), owned_processes=owned,
                external_processes=external, signal_targets=[])
