"""Check actual Qwen assembly perception on recorded bare and seated closeups."""
import argparse
import hashlib
import json

import av
import numpy as np
from PIL import Image

from .final_coordinator import FINAL_PROMPT, FinalQwenCoordinator, encode_views
from .handoff_coordinator import json_document
from .paths import RUN_ROOT, artifact_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source, output = artifact_path(args.source), artifact_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((source/"episode.json").read_text())
    rows = list(map(json.loads, (source/"frames.jsonl").read_text().splitlines()))
    coordinator = FinalQwenCoordinator(
        "http://127.0.0.1:18930/v1/chat/completions", "Qwen/Qwen2.5-VL-3B-Instruct",
        handoff_endpoint="http://127.0.0.1:18931/v1/chat/completions",
        handoff_model="Qwen/Qwen2.5-VL-7B-Instruct",
        final_endpoint="http://127.0.0.1:18932/v1/chat/completions",
        final_model="Qwen/Qwen3-VL-8B-Instruct",
        final_reference=RUN_ROOT/"datasets/raw/pilot_rectangle_010")
    if meta["episode_id"] == coordinator.reference_audit["episode_id"]:
        raise ValueError("The query must be independent of the labeled reference")
    report = dict(kind="recorded_closeup_perception_not_live_task_success",
                  source=str(source), reference=coordinator.reference_audit,
                  model=coordinator.final_model, cases=[])
    history = None
    for phase, expected in (("verify_object", False), ("verify_cover", True)):
        boundary = next(d for d in meta["result"]["qwen_decisions"] if d["phase"] == phase)
        image_record = boundary["inspection_images"]["assembly"]
        image_path = artifact_path(image_record["path"])
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != image_record["sha256"]:
            raise ValueError("Closeup hash mismatch")
        closeup = np.asarray(Image.open(image_path).convert("RGB"))
        # Match the recorded control step, rather than selecting a nearby phase.
        index = next(i for i, row in enumerate(rows) if row["control_step"] == boundary["frame"])
        views = {}
        for camera in ("external_north", "external_south"):
            with av.open(str(source/(camera+".mp4"))) as stream:
                views[camera] = next(frame.to_ndarray(format="rgb24")
                    for i, frame in enumerate(stream.decode(video=0)) if i == index)
        details = []
        if history is not None:
            details += [dict(type="text", text="Earlier fixed center closeup after object transfer, before cover operation; history only."),
                        coordinator._image(history, (0, 0, 448, 448))]
        details += [dict(type="text", text="Current fixed center closeup. Inspect the sleeve rim, enclosure and seating; use full views for gripper clearance."),
                    coordinator._image(closeup, (0, 0, 448, 448))]
        messages = [dict(role="system", content=FINAL_PROMPT), *coordinator.reference_examples,
                    dict(role="user", content=[dict(type="text", text=
                         "Current query. Is this assembly complete and clear for dispatch?")]
                         +encode_views(views)+details)]
        # Phase labels, expected answers and physical success are report-only.
        answer = coordinator._request(messages, 350, endpoint=coordinator.final_endpoint,
                                      model=coordinator.final_model)
        finding = json_document(answer)
        passed = (finding.get("decision") == "approve" and finding.get("cover_seated") is True
                  and finding.get("all_clear") is True) if expected else (
                      finding.get("decision") in ("reject", "wait") and finding.get("cover_seated") is not True)
        row = dict(phase=phase, expected_seated=expected, passed=passed, finding=finding,
                   control_step=boundary["frame"], video_frame=index, closeup=image_record,
                   has_earlier_closeup=history is not None)
        report["cases"].append(row)
        output.write_text(json.dumps(report, indent=2))
        print(json.dumps(row), flush=True)
        history = closeup


if __name__ == "__main__":
    main()
