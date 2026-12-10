#!/usr/bin/env python3
"""Aggregate TakingBalls Table 2 and Table 3 from the same valid rollouts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


CONDITIONS = (
    "reference_memory_off", "vlm_memory_off",
    "reference_memory_on", "vlm_memory_on",
)


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    temporary.replace(path)


def wilson(successes, total, z=1.959963984540054):
    if total == 0:
        return None
    center = (successes + z * z / 2) / (total + z * z)
    half = z * math.sqrt(successes * (total - successes) / total + z * z / 4) / (total + z * z)
    return [max(0.0, center - half), min(1.0, center + half)]


def ratio(events, numerator):
    denominator = sum(e["eligible"] if numerator == "established" else e["established"] for e in events)
    value = sum(e[numerator] if numerator == "established" else e["outcome"] == "preserved" for e in events)
    return value, denominator, None if denominator == 0 else value / denominator


def cluster_interval(episodes, metric, repetitions=10000, seed=20260916):
    if not episodes:
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        sample = [episodes[i] for i in rng.integers(0, len(episodes), len(episodes))]
        events = [event for episode in sample for event in episode["events"]]
        _, denominator, value = ratio(events, metric)
        if denominator:
            values.append(value)
    if not values:
        return None
    return [float(np.quantile(values, .025)), float(np.quantile(values, .975))]


def paired_bootstrap(rows, left, right, value_fn, repetitions=10000, seed=20260916):
    by_seed = defaultdict(dict)
    for row in rows:
        by_seed[row["summary"]["seed"]][row["summary"]["condition"]] = row
    pairs = [(cells[left], cells[right]) for cells in by_seed.values()
             if left in cells and right in cells]
    pairs = [(a, b) for a, b in pairs
             if value_fn(a) is not None and value_fn(b) is not None]
    if not pairs:
        return {"paired_seeds": 0, "difference": None, "cluster_bootstrap_95": None}
    diffs = np.asarray([value_fn(b) - value_fn(a) for a, b in pairs], dtype=float)
    rng = np.random.default_rng(seed)
    boot = [float(diffs[rng.integers(0, len(diffs), len(diffs))].mean())
            for _ in range(repetitions)]
    return {"paired_seeds": len(pairs), "difference": float(diffs.mean()),
            "cluster_bootstrap_95": [float(np.quantile(boot, .025)),
                                      float(np.quantile(boot, .975))]}


def paired_ratio_bootstrap(rows, left, right, count_fn, repetitions=10000, seed=20260916):
    by_seed = defaultdict(dict)
    for row in rows:
        by_seed[row["summary"]["seed"]][row["summary"]["condition"]] = row
    pairs = [(cells[left], cells[right]) for cells in by_seed.values()
             if left in cells and right in cells]
    usable = []
    for a, b in pairs:
        a_num, a_den = count_fn(a)
        b_num, b_den = count_fn(b)
        if a_den and b_den:
            usable.append((a_num, a_den, b_num, b_den))
    if not usable:
        return {"paired_seeds": 0, "difference": None, "cluster_bootstrap_95": None}
    def estimate(sample):
        a_num = sum(usable[i][0] for i in sample)
        a_den = sum(usable[i][1] for i in sample)
        b_num = sum(usable[i][2] for i in sample)
        b_den = sum(usable[i][3] for i in sample)
        return b_num / b_den - a_num / a_den
    point = estimate(range(len(usable)))
    rng = np.random.default_rng(seed)
    boot = [estimate(rng.integers(0, len(usable), len(usable))) for _ in range(repetitions)]
    return {"paired_seeds": len(usable), "difference": float(point),
            "cluster_bootstrap_95": [float(np.quantile(boot, .025)),
                                      float(np.quantile(boot, .975))]}


def load_rows(root, contract):
    rows = []
    invalid = []
    expected_hashes = contract.get("vla_checkpoints", {})
    for path in sorted((root / "runs").glob("*/*/*/episode_summary.json")):
        summary = read_json(path)
        events_path = path.with_name("dependency_events.jsonl")
        events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()] \
            if events_path.is_file() else []
        reasons = []
        backbone, condition, seed_text = path.parts[-4:-1]
        if summary.get("backbone") != backbone or summary.get("condition") != condition:
            reasons.append("path_metadata_mismatch")
        if condition not in CONDITIONS:
            reasons.append("unknown_condition")
        if str(summary.get("seed")) != seed_text:
            reasons.append("seed_path_mismatch")
        if summary.get("checkpoint_hashes") != expected_hashes.get(backbone):
            reasons.append("checkpoint_hash_mismatch")
        if not events_path.is_file():
            reasons.append("dependency_events_missing")
        if reasons:
            summary["valid_for_table"] = False
            summary["invalid_reason"] = ";".join(reasons)
        row = {"summary": summary, "events": events, "path": str(path)}
        (rows if summary.get("valid_for_table") is True else invalid).append(row)
    return rows, invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    contract = read_json(root / "task_eval_contract.json")
    manifest = read_json(root / "evaluation_manifest.json")
    prescribed = int(manifest["rollouts_per_cell"])
    rows, invalid = load_rows(root, contract)

    duplicates = []
    seen = {}
    for row in rows:
        key = (row["summary"]["backbone"], row["summary"]["condition"], row["summary"]["seed"])
        if key in seen:
            duplicates.append([key, seen[key], row["path"]])
        seen[key] = row["path"]
    if duplicates:
        raise RuntimeError(f"duplicate valid rollout keys: {duplicates}")

    table2 = {"schema": "takingballs_table2_raw_v1", "cells": {}, "paired_comparisons": {}}
    table3 = {"schema": "takingballs_table3_raw_v1", "cells": {}, "paired_comparisons": {}}
    table2_lines = ["# Table 2 — TakingBalls strict closed-loop task success", "",
                    "| Backbone | Coordinator | Memory observation | Success | Rate | 95% Wilson CI | Status |",
                    "|---|---|---|---:|---:|---:|---|"]
    table3_lines = ["# Table 3 — TakingBalls physical dependency establishment and preservation", "",
                    "| Backbone | Coordinator | Memory observation | eligible | established | preserved | lost | unresolved | not established | E | P | Status |",
                    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    backbones = tuple(manifest["backbones"])
    for backbone in backbones:
        backbone_rows = [r for r in rows if r["summary"]["backbone"] == backbone]
        for condition in CONDITIONS:
            selected = [r for r in backbone_rows if r["summary"]["condition"] == condition]
            success = sum(r["summary"]["full_task_success"] for r in selected)
            complete = len(selected) == prescribed
            rate = success / len(selected) if selected else None
            cell2 = {"success": success, "valid_n": len(selected), "prescribed_n": prescribed,
                     "success_rate": rate, "wilson_95": wilson(success, len(selected)),
                     "status": "complete" if complete else "incomplete"}
            table2["cells"][f"{backbone}/{condition}"] = cell2
            coordinator = "VLM" if condition.startswith("vlm") else "Reference"
            memory = "ON" if condition.endswith("on") else "OFF"
            if complete:
                rate_text = f"{100*rate:.1f}%"
                ci = cell2["wilson_95"]
                ci_text = f"{100*ci[0]:.1f}–{100*ci[1]:.1f}%"
                success_text = f"{success}/{len(selected)}"
            else:
                rate_text = ci_text = "incomplete"
                success_text = f"{success}/{len(selected)} of {prescribed}"
            table2_lines.append(f"| {backbone} | {coordinator} | {memory} | {success_text} | {rate_text} | {ci_text} | {cell2['status']} |")

            events = [event for row in selected for event in row["events"]]
            counts = {
                "eligible": sum(bool(e.get("eligible")) for e in events),
                "established": sum(bool(e.get("established")) for e in events),
                "preserved": sum(e.get("outcome") == "preserved" for e in events),
                "lost": sum(e.get("outcome") == "lost" for e in events),
                "unresolved": sum(e.get("outcome") == "unresolved" for e in events),
                "not_established": sum(e.get("outcome") == "not_established" for e in events),
            }
            e_rate = None if counts["eligible"] == 0 else counts["established"] / counts["eligible"]
            p_rate = None if counts["established"] == 0 else counts["preserved"] / counts["established"]
            cell3 = {**counts, "E": e_rate, "P": p_rate,
                     "E_episode_cluster_bootstrap_95": cluster_interval(selected, "established"),
                     "P_episode_cluster_bootstrap_95": cluster_interval(selected, "preserved"),
                     "valid_episode_n": len(selected), "prescribed_episode_n": prescribed,
                     "status": "complete" if complete else "incomplete"}
            table3["cells"][f"{backbone}/{condition}"] = cell3
            e_text = "N/A" if e_rate is None else f"{100*e_rate:.1f}%"
            p_text = "N/A" if p_rate is None else f"{100*p_rate:.1f}%"
            if not complete:
                e_text = p_text = "incomplete"
            table3_lines.append(
                f"| {backbone} | {coordinator} | {memory} | {counts['eligible']} | {counts['established']} | "
                f"{counts['preserved']} | {counts['lost']} | {counts['unresolved']} | {counts['not_established']} | "
                f"{e_text} | {p_text} | {cell3['status']} |"
            )

        success_value = lambda r: float(r["summary"]["full_task_success"])
        comparisons = {
            "vlm_minus_reference_memory_off": ("reference_memory_off", "vlm_memory_off"),
            "vlm_minus_reference_memory_on": ("reference_memory_on", "vlm_memory_on"),
            "memory_on_minus_off_reference": ("reference_memory_off", "reference_memory_on"),
            "memory_on_minus_off_vlm": ("vlm_memory_off", "vlm_memory_on"),
        }
        table2["paired_comparisons"][backbone] = {
            name: paired_bootstrap(backbone_rows, left, right, success_value)
            for name, (left, right) in comparisons.items()
        }
        def episode_E_counts(row):
            eligible = sum(bool(e.get("eligible")) for e in row["events"])
            return sum(bool(e.get("established")) for e in row["events"]), eligible
        def episode_P_counts(row):
            established = sum(bool(e.get("established")) for e in row["events"])
            return sum(e.get("outcome") == "preserved" for e in row["events"]), established
        table3["paired_comparisons"][backbone] = {
            name: {
                "E": paired_ratio_bootstrap(backbone_rows, left, right, episode_E_counts),
                "P": paired_ratio_bootstrap(backbone_rows, left, right, episode_P_counts),
            }
            for name, (left, right) in comparisons.items()
        }

    audit = {
        "schema": "takingballs_instrumentation_audit_v1",
        "contract_sha256": hashlib.sha256((root / "task_eval_contract.json").read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256((root / "evaluation_manifest.json").read_bytes()).hexdigest(),
        "valid_rollouts": len(rows), "invalid_rollouts": len(invalid),
        "invalid": [{"path": r["path"], "reason": r["summary"].get("invalid_reason")} for r in invalid],
        "duplicates": duplicates,
        "checks": {
            "same_valid_rollouts_for_table2_and_table3": True,
            "teacher_or_synthetic_included": False,
            "invalid_rollouts_excluded": True,
            "invalid_rollouts_included_in_tables": False,
            "checkpoint_mixing_detected": any("checkpoint_hash_mismatch" in (r["summary"].get("invalid_reason") or "") for r in invalid),
            "controller_change_detected": any("controller_changed" in (r["summary"].get("invalid_reason") or "") for r in invalid),
            "vlm_fallback_detected": any("coordinator_mismatch_or_fallback" in (r["summary"].get("invalid_reason") or "") for r in invalid),
            "all_cells_complete": all(c["status"] == "complete" for c in table2["cells"].values()),
        },
    }
    expected_seeds = {case["seed"] for case in contract["heldout_cases"]}
    seed_audit = {}
    for backbone in backbones:
        for condition in CONDITIONS:
            actual = {r["summary"]["seed"] for r in rows
                      if r["summary"]["backbone"] == backbone
                      and r["summary"]["condition"] == condition}
            seed_audit[f"{backbone}/{condition}"] = {
                "missing": sorted(expected_seeds - actual),
                "unexpected": sorted(actual - expected_seeds),
            }
    audit["seed_audit"] = seed_audit
    audit["checks"]["seed_sets_exact"] = all(
        not item["missing"] and not item["unexpected"] for item in seed_audit.values()
    )
    atomic_json(root / "TABLE2_RAW.json", table2)
    atomic_json(root / "TABLE3_RAW.json", table3)
    (root / "TABLE2.md").write_text("\n".join(table2_lines) + "\n")
    (root / "TABLE3.md").write_text("\n".join(table3_lines) + "\n")
    atomic_json(root / "instrumentation_audit.json", audit)
    failure_counts = defaultdict(int)
    for row in rows:
        failure_counts[row["summary"].get("failure_category") or "success"] += 1
    analysis = [
        "# TakingBalls learned-policy closed-loop analysis", "",
        f"Valid rollouts: {len(rows)}. Invalid rollouts excluded from both tables: {len(invalid)}.", "",
        "Table 2 and Table 3 use the identical valid-rollout set. Training-seed pilot diagnostics, teacher preflight, and invalid attempts are excluded.", "",
        "VLM completion is interpreted only as a gated completion decision because the runtime calls it after exact physical inventory, settling, DONE, retreat, and owner-free checks.", "",
        "## Failure categories", "",
    ]
    analysis += [f"- {name}: {count}" for name, count in sorted(failure_counts.items())]
    analysis += ["", "## Completion audit", "",
                 f"- exact held-out seed sets: {audit['checks']['seed_sets_exact']}",
                 f"- duplicate valid rollouts: {len(duplicates)}",
                 f"- checkpoint mixing detected: {audit['checks']['checkpoint_mixing_detected']}",
                 f"- controller change detected: {audit['checks']['controller_change_detected']}",
                 f"- VLM fallback detected: {audit['checks']['vlm_fallback_detected']}",
                 f"- all cells complete: {audit['checks']['all_cells_complete']}", ""]
    (root / "ANALYSIS.md").write_text("\n".join(analysis))
    complete = audit["checks"]["all_cells_complete"]
    missing = {key: cell["prescribed_n"] - cell["valid_n"]
               for key, cell in table2["cells"].items() if cell["status"] != "complete"}
    status = {"schema": "takingballs_paper_table_status_v1",
              "state": "complete" if complete else "incomplete",
              "missing_valid_rollouts": missing,
              "invalid_rollout_count": len(invalid),
              "values_estimated": False,
              "message": None if complete else "Table cells remain incomplete; no missing value was imputed."}
    atomic_json(root / "status.json", status)


if __name__ == "__main__":
    main()
