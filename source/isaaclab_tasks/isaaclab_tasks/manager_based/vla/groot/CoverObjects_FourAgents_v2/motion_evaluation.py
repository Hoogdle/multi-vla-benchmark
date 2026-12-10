"""Full-episode, teacher-forced action audit; never a physics success estimate.

All errors use original physical-unit labels, without temporal realignment or
clipping to training statistics. Padding beyond an episode is excluded.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .ee_delta import EE_ACTION_SCALE
from .task_contract import ACTION_DIM, ACTION_HORIZON, AGENTS, FPS, PHASES, NORTH, SOUTH


def numeric_summary(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(values):
        return dict(count=0, mean=None, rmse=None, p95=None, maximum=None)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite motion error")
    return dict(count=len(values), mean=float(values.mean()),
                rmse=float(np.sqrt(np.mean(values**2))),
                p95=float(np.quantile(values, .95)), maximum=float(values.max()))


def binary_summary(predicted, target):
    p, t = np.asarray(predicted, bool), np.asarray(target, bool)
    tp, fp = int((p & t).sum()), int((p & ~t).sum())
    fn, tn = int((~p & t).sum()), int((~p & ~t).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)


def transition_summary(predicted, target, tolerance_frames=2):
    """One-to-one event matching within 0.2 s; report unmatched chatter too."""
    p, t = np.asarray(predicted, bool), np.asarray(target, bool)
    result = {}
    for name, sign in (("rising", 1), ("falling", -1)):
        pi = np.flatnonzero(np.diff(p.astype(int)) == sign)+1
        ti = np.flatnonzero(np.diff(t.astype(int)) == sign)+1
        available = set(map(int, pi)); offsets = []
        for frame in ti:
            choices = sorted(available, key=lambda x: (abs(x-frame), x))
            if choices and abs(choices[0]-frame) <= tolerance_frames:
                match = choices[0]; available.remove(match)
                offsets.append(float((match-frame)/FPS))
        result[name] = dict(target_events=len(ti), predicted_events=len(pi),
                            matched=len(offsets), missed=len(ti)-len(offsets),
                            extra=len(available), signed_timing_error_seconds=offsets)
    result["initial_state_correct"] = bool(p[0] == t[0])
    result["tolerance_seconds"] = tolerance_frames/FPS
    return result


def plot_episode(path, predictions, actions, states, *, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    time = np.arange(len(actions))/FPS
    figure, axes = plt.subplots(6, 2, figsize=(16, 16), sharex=True)
    axes = axes.reshape(-1)
    labels = ["dx / scale", "dy / scale", "dz / scale", "rx / scale", "ry / scale",
              "rz / scale", "gripper", "READY", "CLEAR", "DONE"]
    consumed, _ = replay_chunk_commands(predictions, states)
    for column, label in enumerate(labels):
        axes[column].plot(time, actions[:, column], label="replay command", linewidth=1.2)
        axes[column].plot(time, predictions[:, 0, column], label="policy prediction", linewidth=.7, alpha=.8)
        axes[column].plot(time, consumed[:, column], label="chunk4 on recorded memory", linewidth=.6, alpha=.65)
        axes[column].set_ylabel(label)
        axes[column].grid(alpha=.2)
    axes[0].legend()
    axes[-1].step(time, states[:, 9:16].argmax(1), where="post")
    axes[-1].set_yticks(range(7), PHASES, fontsize=8)
    axes[-1].set_ylabel("recorded phase")
    for axis in axes[-2:]: axis.set_xlabel("episode time (seconds)")
    figure.suptitle(title+"\nRecorded observations; predicted commands, not a physics rollout", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, .97))
    figure.savefig(path, dpi=100)
    plt.close(figure)


def replay_chunk_commands(predictions, states, horizon=4):
    """Mirror chunk consumption on recorded memory; do not simulate message feedback."""
    if not 1 <= horizon <= ACTION_HORIZON:
        raise ValueError("Invalid executed chunk horizon")
    result, anchors = [], []
    anchor = 0
    for frame in range(len(states)):
        if frame-anchor >= horizon or (frame and not np.array_equal(states[frame, 9:], states[frame-1, 9:])):
            anchor = frame
        result.append(predictions[anchor, frame-anchor])
        anchors.append(anchor)
    return np.asarray(result), np.asarray(anchors)


def evaluate_episode(predictions, actions, states, *, agent, origins=None, include_chunk=True):
    pred, truth, state = (np.asarray(x, dtype=np.float64) for x in (predictions, actions, states))
    length = len(truth)
    if (agent not in AGENTS or length < 2 or truth.shape != (length, ACTION_DIM)
            or pred.shape != (length, ACTION_HORIZON, ACTION_DIM) or state.shape != (length, 26)
            or not all(np.isfinite(x).all() for x in (pred, truth, state))):
        raise ValueError("Expected complete finite physical-unit episode predictions, actions and states")
    phase_bits = state[:, 9:9+len(PHASES)]
    if not (np.isin(phase_bits, [0., 1.]).all() and np.all(phase_bits.sum(1) == 1)):
        raise ValueError("Invalid recorded phase one-hot")
    phases = phase_bits.argmax(1)
    first = pred[:, 0]
    # Stored/model motion values are raw action-term inputs.  Convert them back
    # to the physical delta applied by the controller before reporting m/rad.
    translation_error = np.abs(first[:, :3]-truth[:, :3])*EE_ACTION_SCALE
    rotation_error = np.abs(first[:, 3:6]-truth[:, 3:6])*EE_ACTION_SCALE
    weighted_error = np.c_[translation_error, .1*rotation_error]
    inactive = np.ones(length, bool)
    if agent in SOUTH:
        inactive[phases == PHASES.index("object_transfer")] = False
    if agent in NORTH:
        inactive[phases == PHASES.index("cover_assembly")] = False
    if agent == "north_left":
        inactive[phases == PHASES.index("dispatch")] = False
    hold_translation = np.linalg.norm(first[:, :3]*EE_ACTION_SCALE, axis=1)
    hold_rotation = np.linalg.norm(first[:, 3:6]*EE_ACTION_SCALE, axis=1)
    reference_hold_translation = np.linalg.norm(truth[:, :3]*EE_ACTION_SCALE, axis=1)
    reference_hold_rotation = np.linalg.norm(truth[:, 3:6]*EE_ACTION_SCALE, axis=1)

    def selected(mask):
        return dict(frames=int(mask.sum()), weighted_ee_absolute_error_m_equiv=numeric_summary(weighted_error[mask]),
                    translation_absolute_error_m=numeric_summary(translation_error[mask]),
                    rotation_absolute_error_rad=numeric_summary(rotation_error[mask]),
                    per_ee_axis_absolute_error=[numeric_summary(weighted_error[mask, j]) for j in range(6)],
                    gripper=binary_summary(first[mask, 6] > 0, truth[mask, 6] > 0),
                    messages={name: binary_summary(first[mask, col] >= .5, truth[mask, col] >= .5)
                              for name, col in (("ready", 7), ("clear", 8), ("done", 9))})

    report = selected(np.ones(length, bool))
    report["active_motion"] = selected(~inactive)
    report["active_motion"]["zero_delta_baseline_translation_m"] = numeric_summary(reference_hold_translation[~inactive])
    report["active_motion"]["zero_delta_baseline_rotation_rad"] = numeric_summary(reference_hold_rotation[~inactive])
    report["phases"] = {phase: selected(phases == i) for i, phase in enumerate(PHASES) if (phases == i).any()}
    report["horizons"] = {}
    for horizon in (1, 4, 8, 16):
        offsets = np.arange(horizon)
        future = np.arange(length)[:, None]+offsets
        valid = future < length
        labels = truth[np.minimum(future, length-1)]
        translation = np.abs(pred[:, :horizon, :3]-labels[:, :, :3])*EE_ACTION_SCALE
        rotation = np.abs(pred[:, :horizon, 3:6]-labels[:, :, 3:6])*EE_ACTION_SCALE
        report["horizons"][str(horizon)] = dict(valid_action_targets=int(valid.sum()),
            translation_absolute_error_m=numeric_summary(translation[valid]),
            rotation_absolute_error_rad=numeric_summary(rotation[valid]),
            weighted_ee_absolute_error_m_equiv=numeric_summary(np.concatenate((translation, .1*rotation), axis=-1)[valid]),
            gripper=binary_summary(pred[:, :horizon, 6][valid] > 0, labels[:, :, 6][valid] > 0),
            messages={name: binary_summary(pred[:, :horizon, col][valid] >= .5, labels[:, :, col][valid] >= .5)
                      for name, col in (("ready", 7), ("clear", 8), ("done", 9))})
    report["inactive_hold"] = dict(frames=int(inactive.sum()),
        translation_threshold_m=.003, rotation_threshold_rad=.03,
        predicted_translation_m=numeric_summary(hold_translation[inactive]),
        predicted_rotation_rad=numeric_summary(hold_rotation[inactive]),
        replay_translation_m=numeric_summary(reference_hold_translation[inactive]),
        replay_rotation_rad=numeric_summary(reference_hold_rotation[inactive]),
        violating_frames=int(((hold_translation[inactive] > .003) | (hold_rotation[inactive] > .03)).sum()),
        gripper_mismatch_frames=int(((first[inactive, 6] > 0) != (truth[inactive, 6] > 0)).sum()))
    report["delta_rate_error"] = dict(translation_m_s=numeric_summary(
        np.abs(np.diff(first[:, :3], axis=0)-np.diff(truth[:, :3], axis=0))*EE_ACTION_SCALE*FPS),
        rotation_rad_s=numeric_summary(
        np.abs(np.diff(first[:, 3:6], axis=0)-np.diff(truth[:, 3:6], axis=0))*EE_ACTION_SCALE*FPS))
    report["transitions"] = {name: transition_summary(first[:, col] > 0 if col == 6 else first[:, col] >= .5,
                                                        truth[:, col] > 0 if col == 6 else truth[:, col] >= .5)
                              for name, col in (("gripper_positive", 6), ("ready", 7), ("clear", 8), ("done", 9))}
    if include_chunk:
        commands, _ = replay_chunk_commands(pred, state)
        chunk_predictions = pred.copy(); chunk_predictions[:, 0] = commands
        chunk_report = evaluate_episode(chunk_predictions, truth, state, agent=agent, include_chunk=False)
        chunk_report.pop("horizons")
        chunk_report["context"] = "Recorded memory and phase; predicted communication is not fed back"
        chunk_report["execution_horizon"] = 4
        report["recorded_context_chunk_execution"] = chunk_report
    return report


class ReplayReferences:
    """Exact converted episode ordering, retaining raw, unnormalized targets."""
    def __init__(self, root, manifest, agent, *, causal_done_candidates=False):
        import pyarrow.parquet as pq
        root = Path(root)/agent
        info = json.loads((root/"meta/info.json").read_text())
        entries = [json.loads(line) for line in (root/"meta/episodes.jsonl").read_text().splitlines()]
        if len(entries) != len(manifest["episodes"]):
            raise ValueError("Converted episode coverage mismatch")
        self.episodes = []
        self.locations = []
        for index, (entry, source) in enumerate(zip(entries, manifest["episodes"])):
            if entry["episode_index"] != index:
                raise ValueError("Unexpected converted episode order")
            path = root/info["data_path"].format(episode_chunk=index//info["chunks_size"], episode_index=index)
            table = pq.read_table(path)
            stored_actions = np.asarray(table["action"].to_pylist(), np.float32)
            actions = stored_actions[:, :ACTION_DIM]
            if causal_done_candidates:
                from .done_head_model import causal_done_candidate_mask
                episodes = np.asarray(table["episode_index"], dtype=np.int64)
                frames = np.asarray(table["frame_index"], dtype=np.int64)
                candidates, _ = causal_done_candidate_mask(
                    stored_actions, episodes=episodes, frames=frames)
                actions = actions.copy()
                actions[:, 9] = candidates.astype(np.float32)
            states = np.asarray(table["observation.state"].to_pylist(), np.float32)
            if len(actions) != entry["length"]:
                raise ValueError("Missing replay frames")
            self.episodes.append(dict(source=source, actions=actions, states=states))
            self.locations.extend((index, frame) for frame in range(len(actions)))


class EpochMotionAudit:
    def __init__(self, references, *, agent, epoch, output, training_digest, validation_digest):
        from .paths import artifact_path
        self.references, self.agent, self.epoch = references, agent, epoch
        self.output = artifact_path(output)
        self.training_digest, self.validation_digest = training_digest, validation_digest
        if not 1 <= epoch <= 15 or any(len(x) != 64 for x in (training_digest, validation_digest)):
            raise ValueError("Invalid epoch or manifest identity")
        self.predictions = [np.full((len(e["actions"]), ACTION_HORIZON, ACTION_DIM), np.nan, np.float32) for e in references.episodes]
        self.seen = [np.zeros(len(p), bool) for p in self.predictions]
        self.loss_sum = 0.; self.loss_count = 0

    def add(self, locations, predictions, *, native_loss):
        predictions = np.asarray(predictions, np.float32)
        if (predictions.shape != (len(locations), ACTION_HORIZON, ACTION_DIM) or not np.isfinite(predictions).all()
                or not np.isfinite(native_loss) or not len(locations)):
            raise ValueError("Invalid model validation output")
        for (episode, frame), prediction in zip(locations, predictions):
            if not (0 <= episode < len(self.seen) and 0 <= frame < len(self.seen[episode])):
                raise ValueError("Prediction outside held-out episode")
            if self.seen[episode][frame]:
                raise ValueError("Duplicate validation frame")
            self.predictions[episode][frame] = prediction
            self.seen[episode][frame] = True
        self.loss_sum += float(native_loss)*len(locations)
        self.loss_count += len(locations)

    def finish(self):
        if len(self.seen) != 8 or not all(s.all() for s in self.seen):
            raise ValueError("Every frame of all eight held-out episodes must be evaluated")
        records = []
        self.output.mkdir(parents=True, exist_ok=False)
        for index, (reference, predictions) in enumerate(zip(self.references.episodes, self.predictions)):
            record = evaluate_episode(predictions, reference["actions"], reference["states"], agent=self.agent)
            record.update(episode_id=reference["source"]["episode_id"], shape=reference["source"]["shape"])
            trace = self.output/f"episode_{index:02d}.npz"
            chunk_commands, anchors = replay_chunk_commands(predictions, reference["states"])
            np.savez_compressed(trace, predictions=predictions, actions=reference["actions"], states=reference["states"],
                                chunk4_commands=chunk_commands, chunk4_prediction_anchor=anchors)
            record.update(trace=trace.name, trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())
            plot = self.output/f"episode_{index:02d}_motion.png"
            plot_episode(plot, predictions, reference["actions"], reference["states"],
                         title=f"{self.agent} | epoch {self.epoch} | {record['shape']} | episode {record['episode_id']}")
            record.update(motion_plot=plot.name, motion_plot_sha256=hashlib.sha256(plot.read_bytes()).hexdigest())
            records.append(record)
        shapes = {shape: float(np.mean([e["weighted_ee_absolute_error_m_equiv"]["mean"] for e in records if e["shape"] == shape]))
                  for shape in ("rectangle", "cylinder")}
        active_phases = ["object_transfer"] if self.agent in SOUTH else ["cover_assembly"]
        if self.agent == "north_left":
            active_phases.append("dispatch")
        active_shapes = {shape: float(np.mean([
            np.mean([e["recorded_context_chunk_execution"]["phases"][phase]["weighted_ee_absolute_error_m_equiv"]["mean"] for phase in active_phases])
            for e in records if e["shape"] == shape])) for shape in shapes}
        report = dict(schema="coverobjects_epoch_ee_motion_v2", epoch=self.epoch, agent=self.agent,
            evaluation_kind="teacher_forced_full_heldout_episodes", physics_success_verified=False,
            training_manifest_sha256=self.training_digest, validation_manifest_sha256=self.validation_digest,
            native_validation_loss=self.loss_sum/self.loss_count, evaluated_frames=self.loss_count,
            episode_count=len(records), episodes=records, shape_macro_ee_mae=shapes,
            balanced_shape_ee_mae=float(np.mean(list(shapes.values()))),
            active_phase_shape_ee_mae=active_shapes,
            balanced_active_phase_ee_mae=float(np.mean(list(active_shapes.values()))),
            active_selection_predictions="chunk4 commands using recorded memory context",
            worst_weighted_ee_error_m_equiv=max(e["weighted_ee_absolute_error_m_equiv"]["maximum"] for e in records),
            inactive_violating_frames=sum(e["inactive_hold"]["violating_frames"] for e in records),
            message_false_positives=sum(e["messages"][name]["fp"] for e in records for name in ("ready", "clear", "done")),
            message_false_negatives=sum(e["messages"][name]["fn"] for e in records for name in ("ready", "clear", "done")))
        consumed = [e["recorded_context_chunk_execution"] for e in records]
        report.update(chunk4_inactive_violating_frames=sum(e["inactive_hold"]["violating_frames"] for e in consumed),
            chunk4_message_false_positives=sum(e["messages"][name]["fp"] for e in consumed for name in ("ready", "clear", "done")),
            chunk4_message_false_negatives=sum(e["messages"][name]["fn"] for e in consumed for name in ("ready", "clear", "done")))
        report["review_flags"] = [name for name, count in (
            ("inactive_ee_motion", report["inactive_violating_frames"]),
            ("false_communication_signals", report["message_false_positives"]),
            ("missed_communication_signals", report["message_false_negatives"]),
            ("chunk4_inactive_ee_motion", report["chunk4_inactive_violating_frames"]),
            ("chunk4_false_communication_signals", report["chunk4_message_false_positives"]),
            ("chunk4_missed_communication_signals", report["chunk4_message_false_negatives"]),
            ("inactive_gripper_mismatch", sum(e["inactive_hold"]["gripper_mismatch_frames"] for e in records)),
            ("gripper_event_mismatch", sum(e["transitions"]["gripper_positive"][edge][kind]
                for e in records for edge in ("rising", "falling") for kind in ("missed", "extra")))) if count]
        (self.output/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        return report
