#!/usr/bin/env python3
"""Audit completion perception on saved RGB without running or commanding robots."""

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from staged_coordination import completion_request, validate_completion

CAMERAS = tuple(f"vlm_{direction}_camera" for direction in
                ("northeast", "northwest", "southeast", "southwest"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--approach_jsonl", type=Path)
    parser.add_argument("--per_status", type=int, default=2)
    parser.add_argument("--event_dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.per_status < 1 or not (args.approach_jsonl or args.event_dirs):
        parser.error("Supply saved images and a positive per_status")
    with urlopen(args.endpoint.rstrip("/") + "/health", timeout=10) as response:
        health = json.load(response)
    cases = []
    if args.approach_jsonl:
        counts = Counter()
        for line in args.approach_jsonl.read_text().splitlines():
            row = json.loads(line)
            status = row["assistant_json"]["barcode_status"]
            if counts[status] >= args.per_status:
                continue
            counts[status] += 1
            paths = {Path(name).stem.split(".")[-1]: args.approach_jsonl.parent / name
                     for name in row["images"]}
            cases.append((f"initial_episode_{row['episode_index']}", paths, status == "up"))
    for directory in args.event_dirs:
        cases.append((str(directory), {name: directory / f"{name}.png" for name in CAMERAS}, None))
    results = []
    for name, paths, expected_up in cases:
        if set(paths) != set(CAMERAS):
            raise ValueError(f"Incomplete camera set: {name}")
        raw = {camera: path.read_bytes() for camera, path in paths.items()}
        # The annotation stays in this evaluator; the HTTP request has only RGB,
        # the task question, and the output schema.
        payload = completion_request({camera: base64.b64encode(data).decode("ascii")
                                      for camera, data in raw.items()})
        request = Request(args.endpoint, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=120) as response:
                verdict = json.load(response)
            validate_completion(verdict)
        except HTTPError as exc:
            verdict = {"error": f"HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}"}
        except (OSError, ValueError) as exc:
            verdict = {"error": f"{type(exc).__name__}: {exc}"}
        result = {"case": name, "expected_barcode_up_evaluator_only": expected_up,
                  "image_sha256": {camera: hashlib.sha256(data).hexdigest() for camera, data in raw.items()},
                  "response": verdict}
        if expected_up is not None:
            result["barcode_correct"] = verdict.get("barcode_up") is expected_up
        results.append(result)
        print(json.dumps({"case": name, "response": verdict}), flush=True)
    annotated = [r for r in results if "barcode_correct" in r]
    report = {"schema": "flipboxes_completion_replay_audit_v1", "health_before": health,
              "robot_commands_executed": False, "development_replay": True,
              "barcode_correct": sum(r["barcode_correct"] for r in annotated),
              "barcode_annotated_cases": len(annotated), "results": results}
    with urlopen(args.endpoint.rstrip("/") + "/health", timeout=10) as response:
        report["health_after"] = json.load(response)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
