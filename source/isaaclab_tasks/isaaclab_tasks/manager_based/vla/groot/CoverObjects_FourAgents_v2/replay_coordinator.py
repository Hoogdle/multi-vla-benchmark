"""Server-only vision coordinator replay on real recorded boundary observations.

Expected shape/phase labels are used only to score responses, never in prompts.
Bare-object negatives ask a final-inspection question about an actual earlier
handoff image. They are explicit counterfactual protocol tests, not task episodes.
"""
import argparse
import json

from .paths import artifact_path, require_server
from .task_contract import AGENTS, MemoryBank
from .qwen_coordinator import QwenCoordinator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes",nargs="*",default=[])
    parser.add_argument("--preflights",nargs="*",default=[])
    parser.add_argument("--endpoint",required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--decomposed",action="store_true")
    parser.add_argument("--object-endpoint")
    parser.add_argument("--object-model",default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--final-reference")
    parser.add_argument("--final-endpoint")
    parser.add_argument("--final-model",default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--phases",nargs="+",choices=("inspect","verify_object","verify_cover"),default=["inspect","verify_object","verify_cover"])
    parser.add_argument("--output",required=True)
    args = parser.parse_args()
    if args.object_endpoint and not args.decomposed:
        parser.error("Dedicated object model requires --decomposed")
    if bool(args.final_reference) != bool(args.final_endpoint) or (args.final_reference and not args.decomposed):
        parser.error("Final reference and endpoint require each other and --decomposed")
    require_server()
    import av
    import numpy as np
    from PIL import Image
    output = artifact_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    cases = []
    for name in args.episodes:
        source = artifact_path(name)
        meta = json.loads((source/"episode.json").read_text())
        rows = [json.loads(line) for line in (source/"frames.jsonl").read_text().splitlines()]
        selected = []
        for phase in ("inspect","verify_object","verify_cover"):
            indices = [i for i,row in enumerate(rows) if row["phase"]==phase]
            if indices:
                current = indices[min(5,len(indices)-1)]
                previous = max(0,current-5)
                selected.append((phase,current,previous))
        needed = {index for _,current,previous in selected for index in (current,previous)}
        pictures = {index:{} for index in needed}
        for camera in ("external_north","external_south"):
            with av.open(str(source/(camera+".mp4"))) as container:
                for i,frame in enumerate(container.decode(video=0)):
                    if i in needed:
                        pictures[i][camera] = frame.to_ndarray(format="rgb24")
                    if needed and i>=max(needed):
                        break
        for phase,current,previous in selected:
            row = rows[current]
            case = dict(source=str(source),shape=meta["shape"],source_phase=phase,phase=phase,
                        frame=row["control_step"],video_frame=current,previous_video_frame=previous,
                        episode_id=meta["episode_id"],stage_id=row["stage_id"],memory=row["memory"],
                        images=pictures[current],previous_images=pictures[previous],
                        elapsed_seconds=(current-previous)/10.,expected_approval=True,counterfactual_stage=False)
            cases.append(case)
            if phase=="verify_object":
                cases.append(dict(case,phase="verify_cover",stage_id=4,expected_approval=False,counterfactual_stage=True))
    for name in args.preflights:
        source = artifact_path(name)
        meta = json.loads((source/"geometry.json").read_text())
        if meta.get("cargo_on_equipment") is not True:
            raise ValueError("Initial inspection replay requires cargo on the equipment")
        views = {camera:np.asarray(Image.open(source/(camera+".png")).convert("RGB"))
                 for camera in ("external_north","external_south")}
        cases.append(dict(source=str(source),shape=meta["shape"],source_phase="inspect",phase="inspect",
                          frame=0,episode_id=0,stage_id=0,memory=MemoryBank().observation(),
                          images=views,previous_images=None,elapsed_seconds=None,
                          expected_approval=True,counterfactual_stage=False))
    cases = [case for case in cases if case["phase"] in args.phases]
    if not cases:
        parser.error("At least one boundary source is required")
    report = dict(diagnostic_only=True,task_success_measured=False,model=args.model,
                  endpoint=args.endpoint,decomposed=args.decomposed,object_endpoint=args.object_endpoint,
                  object_model=args.object_model if args.object_endpoint else None,cases=[],complete=False)
    report.update(final_reference=args.final_reference,final_endpoint=args.final_endpoint,
                  final_model=args.final_model if args.final_endpoint else None)
    with output.open("x") as stream:
        json.dump(report,stream,indent=2)
    for case in cases:
        coordinator = QwenCoordinator(args.endpoint,args.model)
        if args.decomposed:
            from .handoff_coordinator import HandoffQwenCoordinator
            coordinator_class,extra = HandoffQwenCoordinator,{}
            if args.final_reference:
                from .final_coordinator import FinalQwenCoordinator
                coordinator_class = FinalQwenCoordinator
                extra = dict(final_reference=args.final_reference,final_endpoint=args.final_endpoint,final_model=args.final_model)
            coordinator = coordinator_class(args.endpoint,args.model,handoff_endpoint=args.endpoint,
                                                 handoff_model=args.model,inspect_crops=True,
                                                 object_endpoint=args.object_endpoint,
                                                 object_model=args.object_model if args.object_endpoint else None,**extra)
        vector = case["memory"]
        memory = MemoryBank(episode_id=case["episode_id"],phase=case["phase"],stage_id=case["stage_id"],
            ready={a:bool(vector[7+i]) for i,a in enumerate(AGENTS)},
            clear={a:bool(vector[11+i]) for i,a in enumerate(AGENTS)},
            object_approved=bool(vector[15]),dispatch_approved=bool(vector[16]))
        row = {k:v for k,v in case.items() if k not in ("images","previous_images","memory")}
        row["passed"] = False
        try:
            temporal = case["phase"]!="inspect"
            value = coordinator.decide(case["images"],memory,frame=case["frame"],
                previous_images=case["previous_images"] if temporal else None,
                elapsed_seconds=case["elapsed_seconds"] if temporal else None)
            row["decision"] = value
            row["coordinator_audit"] = getattr(coordinator,"last_audit",None)
            row["passed"] = ((value["decision"]=="approve") == case["expected_approval"])
            if case["phase"]=="inspect":
                row["passed"] &= all(value[k]==case["shape"] for k in ("object_shape","cover_shape"))
        except Exception as error:
            row["error"] = str(error)
        report["cases"].append(row)
        output.write_text(json.dumps(report,indent=2))
        print(json.dumps(row),flush=True)
    report.update(complete=True,passed_cases=sum(row["passed"] for row in report["cases"]),total_cases=len(cases))
    output.write_text(json.dumps(report,indent=2))
    return report["passed_cases"]==len(cases)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 2)
