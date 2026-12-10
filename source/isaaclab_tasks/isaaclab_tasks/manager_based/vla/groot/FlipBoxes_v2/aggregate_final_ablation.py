"""Aggregate the complete GR00T/PI0.5 VLM x memory ablation table."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


EXPECTED_CASES = 20
BACKENDS = ("groot", "pi05")
CONDITIONS = ((True, True), (True, False), (False, True), (False, False))


def atomic_text(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value)
    temporary.replace(path)


def load(root):
    grouped = defaultdict(list)
    sources = []
    for path in sorted(Path(root).rglob("review_required.json")):
        summary = json.loads(path.read_text())
        if not summary.get("completed") or summary.get("scope") != "final_heldout_ablation":
            continue
        key = (summary["backend"], bool(summary["vlm_on"]), bool(summary["memory_bank_on"]))
        grouped[key].extend(summary.get("results", []))
        sources.append(str(path))
    return grouped, sources


def summarize(key, results):
    backend, vlm_on, memory_on = key
    unique = {}
    for result in results:
        case = (result["seed"], result["mode"], float(result["yaw_deg"]))
        if case in unique and unique[case] != result:
            raise ValueError(f"Conflicting duplicate result for {key}/{case}")
        unique[case] = result
    results = list(unique.values())
    milestones = Counter()
    for result in results:
        milestones.update({m["event"] for m in result.get("terminal", {}).get("milestones", [])})
    modes = {}
    for mode in ("side", "down", "up"):
        subset = [r for r in results if r["mode"] == mode]
        modes[mode] = {"trials": len(subset), "successes": sum(r["success"] for r in subset)}
        modes[mode]["success_rate"] = modes[mode]["successes"] / len(subset) if subset else None
    successes = sum(r["success"] for r in results)
    return {
        "backend": backend, "vlm_on": vlm_on, "memory_bank_on": memory_on,
        "coordinator": "image_vlm" if vlm_on else "simulator_oracle",
        "trials": len(results), "successes": successes,
        "success_rate": successes / len(results) if results else None,
        "mode_results": modes,
        "milestone_counts": dict(milestones),
        "failure_stage_counts": dict(Counter(r.get("failure_stage") for r in results if not r["success"])),
        "face_plan_count": sum(r.get("face_plan_count", 0) for r in results),
        "face_plan_correct": sum(r.get("face_plan_correct", 0) for r in results),
        "completion_decision_count": sum(r.get("completion_decision_count", 0) for r in results),
        "completion_approval_count": sum(r.get("completion_approval_count", 0) for r in results),
        "complete": len(results) == EXPECTED_CASES,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--require_complete", action="store_true")
    args = parser.parse_args()
    grouped, sources = load(args.root)
    rows = [summarize((backend, vlm, memory), grouped[(backend, vlm, memory)])
            for backend in BACKENDS for vlm, memory in CONDITIONS]
    missing = [r for r in rows if not r["complete"]]
    if args.require_complete and missing:
        raise RuntimeError("Incomplete final cells: " + ", ".join(
            f"{r['backend']}/vlm={r['vlm_on']}/memory={r['memory_bank_on']} ({r['trials']}/{EXPECTED_CASES})"
            for r in missing))
    payload = {"schema": "flipboxes_final_ablation_v1", "expected_trials_per_cell": EXPECTED_CASES,
               "same_checkpoint_inference_ablation": True,
               "vlm_off_definition": "simulator-oracle coordinator supplies the same staged instruction contract",
               "rows": rows, "sources": sources, "complete": not missing}
    atomic_text(args.root / "final_ablation_results.json", json.dumps(payload, indent=2) + "\n")

    csv_path = args.root / "final_ablation_table.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("backend", "vlm_on", "memory_bank_on",
            "coordinator", "trials", "successes", "success_rate", "side_success",
            "down_success", "up_success", "button_count", "face_plan_accuracy"))
        writer.writeheader()
        for row in rows:
            count = row["face_plan_count"]
            writer.writerow({**{k: row[k] for k in ("backend", "vlm_on", "memory_bank_on",
                "coordinator", "trials", "successes", "success_rate")},
                "side_success": row["mode_results"]["side"]["successes"],
                "down_success": row["mode_results"]["down"]["successes"],
                "up_success": row["mode_results"]["up"]["successes"],
                "button_count": row["milestone_counts"].get("button", 0),
                "face_plan_accuracy": row["face_plan_correct"] / count if count else ""})
    temporary.replace(csv_path)

    lines = ["# FlipBoxes final ablation", "",
        "VLM OFF uses the declared simulator-oracle coordinator and the same trained checkpoint.", "",
        "| Model | VLM | Memory bank | Success | Side | Down | Up | Button |", 
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        modes = row["mode_results"]
        rate = f"{100 * row['success_rate']:.1f}% ({row['successes']}/{row['trials']})" if row["trials"] else "pending"
        lines.append(f"| {row['backend']} | {'ON' if row['vlm_on'] else 'OFF'} | "
                     f"{'ON' if row['memory_bank_on'] else 'OFF'} | {rate} | "
                     f"{modes['side']['successes']}/{modes['side']['trials']} | "
                     f"{modes['down']['successes']}/{modes['down']['trials']} | "
                     f"{modes['up']['successes']}/{modes['up']['trials']} | "
                     f"{row['milestone_counts'].get('button', 0)}/{row['trials']} |")
    atomic_text(args.root / "final_ablation_table.md", "\n".join(lines) + "\n")
    print(json.dumps({"complete": not missing, "cells": len(rows),
                      "completed_cells": len(rows) - len(missing)}, indent=2))


if __name__ == "__main__":
    main()
