"""Task-specific Qwen VLM coordinator, initial plan and final button instruction."""
from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


def load_contract():
    path = Path(__file__).resolve().with_name("task_contract.py")
    spec = importlib.util.spec_from_file_location("takingballs_contract", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


COMPLETION_PROMPT = """You are the TakingBalls final VLM coordinator.
Your independent visual inspection counted destination balls without seeing the
task plan or memory. Its report is visual_inventory. expected_destination_inventory
is calculated from the user's plan. visual_counts_match compares these two reports,
including every color and both baskets. robots_ready checks memory [0,0,1,1].
Issue the final robot instruction using this rule:
If visual_counts_match is true AND robots_ready is true, instruct north to press
the button and south to hold. Otherwise instruct both to wait (decision=wait).
There are no other prerequisites: the physical button press happens NEXT, after
your instruction. An empty destination is correct for a zero-transfer task.
Return ONLY exactly
{"decision":"press_button","button_agent":"north","other_agent_action":"hold"}
or {"decision":"wait","button_agent":"north","other_agent_action":"hold"}.
"""


DESTINATION_INVENTORY_PROMPT = """Count the balls INSIDE each labeled white destination
basket in these two cropped camera images. The images show DIFFERENT baskets,
one NORTH and one SOUTH. Count red and blue balls separately. Ignore robot parts,
the conveyor, and anything outside the basket. An empty basket has zero red and
zero blue balls. Report only what is visible; no desired task counts are provided.
Output a JSON object with exactly two keys, north and south. Each value must be
an object containing the integer counts under red and blue. Count each sphere
from left to right, including a partially visible colored sphere behind the rim.
A single visible red sphere means red=1, even if the rest of the basket is empty.
Do not invent hidden balls. Use zero only when no ball of that color is visible.
"""

SINGLE_BASKET_PROMPT = """Look at this ONE white basket. Count visible red spheres
and visible blue spheres INSIDE the basket. Ignore the robot, table, conveyor,
and anything outside the basket. Include a partially visible sphere behind its
rim. Do not invent hidden spheres. Output ONLY a JSON object with two keys, red
and blue, whose values are the actual integer counts. A color that is absent has
count zero. Count the spheres individually from left to right before answering.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="Physical CUDA device index to expose to the VLM process.",
    )
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--completion_prompt_file", type=Path, help="Optional prompt file read at each completion request")
    parser.add_argument("--inventory_prompt_file", type=Path, help="Optional image-counting prompt read at each request")
    parser.add_argument("--mask_baskets", action="store_true", help="Experimental calibrated fixture silhouette masking")
    parser.add_argument("--empty_reference_episode", type=Path, help="Fixed empty-basket calibration images, independent of the current scene")
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be a non-negative physical CUDA device index")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from PIL import Image
    from camera_regions import masked_basket
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    contract = load_contract()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
        attn_implementation="sdpa").eval()
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    reference_images = {}
    if args.empty_reference_episode:
        reference_result = json.loads((args.empty_reference_episode / "result.json").read_text())
        if any(reference_result["inventory"][a][c] for a in ("north", "south") for c in ("red", "blue")):
            raise ValueError("calibration episode must have empty destination baskets")
        for view in ("external_north", "external_south"):
            reference_images[view] = Image.open(sorted(args.empty_reference_episode.glob(f"vlm_plan_completion_*_{view}.jpg"))[-1]).convert("RGB")

    def validate_inventory(response):
        if not isinstance(response, dict) or set(response) != {"north", "south"}:
            raise ValueError("two destination inventories required")
        for counts in response.values():
            if not isinstance(counts, dict) or set(counts) != {"red", "blue"} or any(
                    n is not None and (type(n) is not int or not 0 <= n <= 5) for n in counts.values()):
                raise ValueError("invalid visual ball counts")

    def destination_content(images, near=False, agent=None):
        # Fixed basket ROIs refer only to camera calibration, never ball poses.
        content = []
        for name, view in (("north", "external_south"), ("south", "external_north")):
            if agent is not None and name != agent:
                continue
            if near:
                view = f"external_{name}"
            full = Image.open(io.BytesIO(base64.b64decode(images[view], validate=True))).convert("RGB")
            def crop_basket(frame):
                if args.mask_baskets:
                    return masked_basket(frame,view,name)
                box = (.015,.51,.37,.86) if near else (.61,.18,.87,.45)
                return frame.crop(tuple(int(v*frame.size[i%2]) for i,v in enumerate(box))).resize((448,448))
            crop = crop_basket(full)
            if reference_images:
                content += [{"type":"text","text":"Calibration example: this basket is EMPTY (red=0, blue=0). Its rim colors, shadows, and robot parts are not balls."},
                            {"type":"image","image":crop_basket(reference_images[view])},
                            {"type":"text","text":"Now count only the balls in the CURRENT image below. Do not copy the calibration answer; the current basket may contain balls."}]
            content += [{"type":"text","text":f"{name.upper()} destination basket"}, {"type":"image","image":crop}]
        inventory_prompt = args.inventory_prompt_file.read_text() if args.inventory_prompt_file else SINGLE_BASKET_PROMPT if agent else DESTINATION_INVENTORY_PROMPT
        content.append({"type":"text","text":inventory_prompt})
        return content

    def infer(content, validator, retry_hint):
        messages = [{"role":"user","content":content}]
        attempts = []
        for attempt in range(3):
            inputs = processor.apply_chat_template(messages, add_generation_prompt=True,
                tokenize=True, return_dict=True, return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=320, do_sample=False)
            raw = processor.decode(output[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()
            if raw.startswith("```"):
                raw = raw.split("\n",1)[1].rsplit("```",1)[0].strip()
            try:
                response = json.loads(raw)
                validator(response)
                attempts.append({"raw":raw,"valid":True})
                return response, attempts
            except (ValueError, TypeError, KeyError) as exc:
                attempts.append({"raw":raw,"valid":False,"error":str(exc)})
                if attempt == 2:
                    raise ValueError(json.dumps({"error":str(exc),"attempts":attempts})) from exc
                messages.extend([
                    {"role":"assistant","content":[{"type":"text","text":raw}]},
                    {"role":"user","content":[{"type":"text","text":
                        "Validation rejected this output: " + str(exc) + ". " + retry_hint}]},
                ])

    def inspect_visual(images):
        reports = {}
        for name, near in (("far",False),("near",True)):
            reports[name] = {"counts":{},"attempts":{}}
            for agent in ("north","south"):
                def validate_single(counts):
                    if not isinstance(counts,dict) or set(counts) != {"red","blue"} or any(
                            n is not None and (type(n) is not int or not 0 <= n <= 5) for n in counts.values()):
                        raise ValueError("return one basket's red and blue counts")
                counts, attempts = infer(destination_content(images,near,agent),validate_single,
                    "Count only the one pictured basket. Return the integer red and blue counts as JSON.")
                reports[name]["counts"][agent] = counts
                reports[name]["attempts"][agent] = attempts
        if "destination_north" in images:
            reports["outside"] = {"counts":{}, "attempts":{}}
            for agent in ("north", "south"):
                picture = Image.open(io.BytesIO(base64.b64decode(images[f"destination_{agent}"],validate=True))).convert("RGB")
                content = [{"type":"image","image":picture}, {"type":"text","text":SINGLE_BASKET_PROMPT}]
                counts, attempts = infer(content,validate_single,"Count only visible spheres inside this basket.")
                reports["outside"]["counts"][agent] = counts
                reports["outside"]["attempts"][agent] = attempts
        # Each view is a visible lower bound under occlusion. Never add counts
        # from opposite views: the same physical sphere appears in both.
        combined = {a:{c:max((r["counts"][a][c] for r in reports.values() if r["counts"][a][c] is not None),default=None)
                       for c in ("red","blue")} for a in ("north","south")}
        return combined, reports

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.respond(200, {"status":"ok","model":args.model,"gpu":args.gpu,
                               "completion_mode":"independent_visual_inventory",
                               "mask_baskets":args.mask_baskets,
                               "empty_reference_episode":str(args.empty_reference_episode) if args.empty_reference_episode else None})

        def respond(self, status, value):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            audit = {"model":args.model}
            try:
                length = int(self.headers.get("Content-Length",0))
                if not 0 < length <= 8_000_000:
                    raise ValueError("invalid request length")
                payload = json.loads(self.rfile.read(length))
                event = payload["event"]
                audit["event"] = event
                if set(payload["images"]) not in ({"external_north","external_south"},
                        {"external_north","external_south","destination_north","destination_south"}):
                    raise ValueError("two synchronized external views, optionally with both destination views, required")
                if event == "inspect_destinations":
                    response, reports = inspect_visual(payload["images"])
                    audit.update(visual_views=reports,combined_inventory=response,
                                 aggregation="per_color_max_visible_count",validated=True)
                else:
                    visual = None
                    if event == "plan_task":
                        prompt = contract.VLM_SYSTEM_PROMPT
                        context = payload["instruction"]
                    elif event == "plan_completion":
                        plan = contract.TaskPlan.from_dict(payload["plan"])
                        visual, reports = inspect_visual(payload["images"])
                        audit.update(visual_inventory=visual,visual_views=reports,aggregation="per_color_max_visible_count")
                        prompt = args.completion_prompt_file.read_text() if args.completion_prompt_file else COMPLETION_PROMPT
                        expected_visual = {a:{c:plan.remove(c) if plan.agent(c) == a else 0
                                              for c in ("red","blue")} for a in ("north","south")}
                        context = json.dumps({"plan":payload["plan"],"memory":payload["memory"],"visual_inventory":visual,
                            "expected_destination_inventory":expected_visual,"visual_counts_match":visual == expected_visual,
                            "robots_ready":payload["memory"] == [0,0,1,1]})
                    else:
                        raise ValueError("unknown event")
                    content = []
                    if event == "plan_task":
                        for name, encoded in payload["images"].items():
                            picture = Image.open(io.BytesIO(base64.b64decode(encoded,validate=True))).convert("RGB")
                            content += [{"type":"text","text":name},{"type":"image","image":picture}]
                    content.append({"type":"text","text":prompt + "\nCURRENT REQUEST:\n" + context})
                    def validate_response(response):
                        if event == "plan_task":
                            contract.TaskPlan.from_dict(response)
                            return
                        if response not in [{"decision":d,"button_agent":"north","other_agent_action":"hold"}
                                            for d in ("wait","press_button")]:
                            raise ValueError("invalid completion response")
                        if response["decision"] == "press_button":
                            if payload["memory"] != [0,0,1,1]:
                                raise ValueError("VLM requested early completion; return wait")
                            for agent in ("north","south"):
                                for color in ("red","blue"):
                                    expected = plan.remove(color) if plan.agent(color) == agent else 0
                                    if visual[agent][color] != expected:
                                        raise ValueError("independent visual inventory contradicts the plan; return wait")
                    response, attempts = infer(content,validate_response,
                        "Re-read the original request. Keep 1/2/3/4/5 means remove 4/3/2/1/0. "
                        "Keep color assignments unchanged. For completion, compare the independent visual inventory "
                        "with the plan and return wait on any mismatch. Never invent a visual count.")
                    audit.update(context=context,attempts=attempts,raw=attempts[-1]["raw"],validated=True)
                with args.audit.open("a") as log:
                    log.write(json.dumps(audit)+"\n")
                self.respond(200,response)
            except Exception as exc:
                audit.update(error=str(exc),validated=False)
                with args.audit.open("a") as log:
                    log.write(json.dumps(audit)+"\n")
                self.respond(422,{"error":str(exc)})

    print(f"TakingBalls Qwen ready on 127.0.0.1:{args.port}, physical GPU {args.gpu}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
