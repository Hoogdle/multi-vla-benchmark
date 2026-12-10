"""Evaluate all 50 actual Qwen command generations on supplied scene videos."""
import argparse
import base64
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

from serve_vlm import load_contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8092")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include_implicit", action="store_true", help="Also test 25 blue-first requests with omitted robot assignment")
    args = parser.parse_args()
    from PIL import Image
    import imageio.v2 as imageio
    images = {}
    for name in ("external_north", "external_south"):
        reader = imageio.get_reader(str(args.episode / f"{name}.mp4"))
        frame = reader.get_data(50)
        reader.close()
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG")
        images[name] = base64.b64encode(buf.getvalue()).decode()
    contract = load_contract()
    results = []
    cases = [(plan, "explicit", f"빨간 공은 {plan.agent('red')}로 옮겨서 {plan.red_keep}개만 남기고, "
              f"파란 공은 {plan.agent('blue')}로 옮겨서 {plan.blue_keep}개만 남겨줘.") for plan in contract.all_plans()]
    if args.include_implicit:
        cases += [(contract.TaskPlan(red,blue,"north"), "implicit", f"파란 공 {blue}개, 빨간 공 {red}개만 남겨줘.")
                  for red in range(1,6) for blue in range(1,6)]
    for index, (plan, category, instruction) in enumerate(cases):
        row = {"index": index, "category": category, "instruction": instruction, "expected": plan.to_dict()}
        try:
            data = {"event": "plan_task", "images": images, "instruction": instruction}
            request = Request(args.endpoint, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=180) as response:
                actual = json.load(response)
            row.update(actual=actual, passed=contract.TaskPlan.from_dict(actual) == plan)
        except Exception as exc:
            row.update(passed=False, error=str(exc))
        results.append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"model_generations": len(results), "passed": sum(r["passed"] for r in results),
            "image_episode": str(args.episode), "results": results}, ensure_ascii=False, indent=2))
        print(json.dumps({"index": index, "passed": row["passed"], "error": row.get("error")}), flush=True)
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
