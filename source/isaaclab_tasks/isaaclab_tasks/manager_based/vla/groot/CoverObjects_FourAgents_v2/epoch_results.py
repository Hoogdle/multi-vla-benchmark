"""Bind every full validation report to a saved epoch and retain its limitations."""
import hashlib
import json
from pathlib import Path
from .paths import artifact_path


def rebuild_evaluation_summary(output):
    """Rebuild selection state without reviving explicitly discarded checkpoints."""
    output = artifact_path(output)
    receipts = [json.loads(p.read_text()) for p in sorted(
        (output / "evaluations").glob("epoch_*/checkpoint_receipt.json"))]
    if not receipts:
        raise ValueError("Cannot summarize without an evaluated checkpoint")
    discard_path = output / "discarded_evaluation_epochs.json"
    discarded = set()
    if discard_path.is_file():
        discard_record = json.loads(discard_path.read_text())
        discarded = {int(epoch) for epoch in discard_record.get("epochs", [])}
    eligible = [receipt for receipt in receipts
                if int(receipt["epoch"]) not in discarded
                and artifact_path(receipt["checkpoint"]).is_dir()]
    if not eligible:
        raise ValueError("No retained, selection-eligible evaluated checkpoint")
    best = min(eligible, key=lambda r: (r["balanced_active_phase_ee_mae"], r["epoch"]))
    done_candidates = [receipt for receipt in eligible if receipt.get("causal_done_head")]
    done_best = None
    if done_candidates:
        done_best = min(done_candidates, key=lambda receipt: (
            -(receipt.get("causal_done_f1") if receipt.get("causal_done_f1") is not None else -1.0),
            receipt.get("causal_done_fp", 10**18),
            -(receipt.get("causal_done_recall")
              if receipt.get("causal_done_recall") is not None else -1.0),
            receipt["epoch"]))
    summary = dict(completed_epochs=len(receipts), target_epochs=15, last_epoch=receipts[-1],
        best_by_active_motion_error=best, selection_metric="chunk4 on recorded memory: equal-shape, equal-active-phase weighted relative EE MAE (m + 0.1 rad); excludes idle frames",
        selection_is_not_task_success=True, physics_success_verified=False,
        next_required_validation="Official checkpoint inference and closed-loop task execution",
        discarded_evaluation_epochs=sorted(discarded),
        selection_eligible_epochs=[int(receipt["epoch"]) for receipt in eligible],
        epochs=receipts)
    if done_best is not None:
        summary.update(
            best_by_causal_done=done_best,
            causal_done_selection_metric=(
                "highest current-observation DONE F1, then lowest false positives, "
                "highest recall, earliest epoch; physical full-task success supersedes"))
    temporary = output / "evaluation_summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False))
    temporary.replace(output / "evaluation_summary.json")
    return summary


def bind_epoch_checkpoint(output, report, checkpoint, step):
    output, checkpoint = artifact_path(output), artifact_path(checkpoint)
    files = sorted(p for p in checkpoint.rglob("*") if p.is_file())
    if not files:
        raise ValueError("Cannot bind validation to a missing checkpoint")
    hashes = {}
    for path in files:
        with path.open("rb") as stream:
            hashes[str(path.relative_to(checkpoint))] = hashlib.file_digest(stream, "sha256").hexdigest()
    metrics = output/"evaluations"/f"epoch_{report['epoch']:02d}"/"metrics.json"
    if json.loads(metrics.read_text()) != report:
        raise ValueError("Validation report changed before checkpoint binding")
    done = report.get("causal_done_metrics") or {}
    joint_done = report.get("joint_done_metrics") or {}
    receipt = dict(epoch=report["epoch"], optimizer_step=step, checkpoint=str(checkpoint), files_sha256=hashes,
                   metrics_sha256=hashlib.sha256(metrics.read_bytes()).hexdigest(),
                   balanced_shape_ee_mae=report["balanced_shape_ee_mae"],
                   balanced_active_phase_ee_mae=report["balanced_active_phase_ee_mae"],
                   review_flags=report["review_flags"],
                   inactive_violating_frames=report["inactive_violating_frames"],
                   message_false_positives=report["message_false_positives"],
                   message_false_negatives=report["message_false_negatives"], physics_success_verified=False,
                   causal_done_head=bool(report.get("causal_done_head")),
                   causal_done_tp=done.get("tp"), causal_done_fp=done.get("fp"),
                   causal_done_fn=done.get("fn"), causal_done_precision=done.get("precision"),
                   causal_done_recall=done.get("recall"), causal_done_f1=done.get("f1"),
                   joint_motion_done=bool(report.get("joint_motion_done")),
                   joint_done_tp=joint_done.get("tp"), joint_done_fp=joint_done.get("fp"),
                   joint_done_fn=joint_done.get("fn"), joint_done_precision=joint_done.get("precision"),
                   joint_done_recall=joint_done.get("recall"), joint_done_f1=joint_done.get("f1"))
    target = metrics.parent/"checkpoint_receipt.json"
    discard_path = output / "discarded_evaluation_epochs.json"
    discarded = set()
    if discard_path.is_file():
        discarded = {int(epoch) for epoch in
                     json.loads(discard_path.read_text()).get("epochs", [])}
    prior_receipts = [json.loads(p.read_text()) for p in sorted(
        (output/"evaluations").glob("epoch_*/checkpoint_receipt.json"))
        if p != target]
    expected_epochs = [epoch for epoch in range(1, report["epoch"] + 1)
                       if epoch not in discarded]
    prospective_epochs = sorted([int(value["epoch"]) for value in prior_receipts]
                                + [int(report["epoch"])])
    if prospective_epochs != expected_epochs:
        raise ValueError("Missing epoch checkpoint/evaluation")
    if target.is_file():
        if json.loads(target.read_text()) != receipt:
            raise ValueError("Existing checkpoint receipt changed before retry")
    else:
        with target.open("x") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
    rebuild_evaluation_summary(output)
    return receipt
