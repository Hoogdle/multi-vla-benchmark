"""Evaluate fixed belt-detail crops with actual Qwen on positive and negative recordings."""
import argparse
import base64
import io
import json

import av
import numpy as np
from PIL import Image

from .final_coordinator import FINAL_PROMPT, FinalQwenCoordinator, encode_views
from .handoff_coordinator import json_document
from .paths import RUN_ROOT, artifact_path


BELT_DETAIL = (160,160,285,265)


def with_details(content):
    result = list(content)
    camera = "external view"
    for item in content:
        if item["type"]=="text":
            camera = item["text"]
        elif item["type"]=="image_url":
            pixels = Image.open(io.BytesIO(base64.b64decode(item["image_url"]["url"].split(",",1)[1])))
            detail = pixels.crop(BELT_DETAIL).resize((448,376),Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            detail.save(buffer,format="PNG")
            result.extend([dict(type="text",text=camera+" fixed center-belt detail (same image, enlarged)"),
                dict(type="image_url",image_url=dict(url="data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode()))])
    return result


def recorded_views(source,phase):
    source = artifact_path(source)
    rows = list(map(json.loads,(source/"frames.jsonl").read_text().splitlines()))
    indices = [i for i,row in enumerate(rows) if row["phase"]==phase]
    index = indices[min(5,len(indices)-1)]
    views = {}
    for camera in ("external_north","external_south"):
        with av.open(str(source/(camera+".mp4"))) as stream:
            for i,frame in enumerate(stream.decode(video=0)):
                if i==index:
                    views[camera]=frame.to_ndarray(format="rgb24")
                    break
    return views,index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--all-shapes",action="store_true")
    parser.add_argument("--temporal",action="store_true")
    args = parser.parse_args()
    output = artifact_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    coordinator = FinalQwenCoordinator("http://127.0.0.1:18930/v1/chat/completions","Qwen/Qwen2.5-VL-3B-Instruct",
        handoff_endpoint="http://127.0.0.1:18931/v1/chat/completions",handoff_model="Qwen/Qwen2.5-VL-7B-Instruct",
        final_endpoint="http://127.0.0.1:18932/v1/chat/completions",final_model="Qwen/Qwen3-VL-8B-Instruct",
        final_reference=RUN_ROOT/"datasets/raw/pilot_rectangle_010")
    examples = [dict(message,content=with_details(message["content"])) if message["role"]=="user" else message
                for message in coordinator.reference_examples]
    sources = ["pilot_rectangle_014"]
    if args.all_shapes:
        sources += ["pilot_cylinder_005","pilot_triangle_006"]
    cases = []
    for name in sources:
        source = RUN_ROOT/"datasets/raw"/name
        meta = json.loads((source/"episode.json").read_text())
        if not meta["success"] or not meta["dispatch_verified"] or meta["episode_id"]==coordinator.reference_audit["episode_id"]:
            raise ValueError("Queries require independent completed examples")
        for phase,expected in (("verify_object",False),("verify_cover",True)):
            views,index = recorded_views(source,phase)
            before,_ = recorded_views(source,"verify_object") if args.temporal else (None,None)
            cases.append((name+"/"+phase,views,expected,dict(source=str(source),video_frame=index),before))
    current = RUN_ROOT/"evaluations/full_rectangle_corner_005"
    trace = map(json.loads,(current/"teacher_trace.jsonl").read_text().splitlines())
    measurement = next(row["measurement"] for row in trace if row["event"]=="assembly_measurement")
    if measurement["assembly_verified"] is not True:
        raise ValueError("Current assembly has not passed its physical checks")
    views = {camera:np.asarray(Image.open(current/(camera+".png")).convert("RGB"))
             for camera in ("external_north","external_south")}
    before,_ = recorded_views(RUN_ROOT/"datasets/raw/pilot_rectangle_corner_005","verify_object") if args.temporal else (None,None)
    cases.append(("corner005_physical_assembly",views,True,dict(source=str(current),measurement=measurement),before))
    floating = RUN_ROOT/"evaluations/rectangle_cover_wall_carry_probe_003"
    views = {camera:np.asarray(Image.open(floating/(camera+".png")).convert("RGB"))
             for camera in ("external_north","external_south")}
    cases.append(("floating_cover",views,False,dict(source=str(floating)),None))
    report = dict(kind="recorded_visual_classifier_evaluation_not_live_task_success",crop=BELT_DETAIL,
        reference=coordinator.reference_audit,model=coordinator.final_model,temporal=args.temporal,cases=[])
    for name,views,expected,evidence,before in cases:
        # Expected labels and physics evidence are never included in Qwen input.
        context = ([dict(type="text",text="Earlier views from this same episode, before the cover operation. These are history, not the current state.")]
                   +with_details(encode_views(before))) if before is not None else []
        messages = [dict(role="system",content=FINAL_PROMPT),*examples,
            dict(role="user",content=context+[dict(type="text",text="Current query views follow. Compare with the earlier views if provided, then judge the current assembly and gripper clearance from visible evidence.")]
                 +with_details(encode_views(views)))]
        answer = coordinator._request(messages,350,endpoint=coordinator.final_endpoint,model=coordinator.final_model)
        finding = json_document(answer)
        passed = (finding.get("decision")=="approve" and finding.get("cover_seated") is True
                  and finding.get("all_clear") is True) if expected else finding.get("decision") in ("reject","wait")
        row = dict(name=name,expected_assembled=expected,passed=passed,finding=finding,evidence=evidence)
        report["cases"].append(row)
        output.write_text(json.dumps(report,indent=2))
        print(json.dumps(row),flush=True)


if __name__=="__main__":
    main()
