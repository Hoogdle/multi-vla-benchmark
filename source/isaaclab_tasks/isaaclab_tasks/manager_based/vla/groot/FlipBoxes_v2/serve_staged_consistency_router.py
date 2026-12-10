"""Cross-check a proposed barcode-up no-op with a second fresh visual reading.

No simulator state or expected condition enters this service. Hidden-barcode
plans retain the staged model's neutral grasp semantics. Conflicting hidden/up
readings fail explicitly instead of fabricating an L face or a neutral target.
"""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import threading
from urllib.request import Request, urlopen

from .external_vlm_planner import ExternalVlmPlannerClient
from .staged_vlm_contract import validate_staged_approach


def reconcile_up(staged, reading):
    validate_staged_approach(staged)
    if staged["barcode_status"] != "up":
        return staged
    if reading["barcode_status"] == "up":
        return staged
    if reading["barcode_status"] == "down_hidden":
        raise ValueError("Visual models disagree between up and hidden; no grasp target is inferred")
    return validate_staged_approach({
        "schema": "flipboxes_vlm_approach_v3",
        "barcode_evidence_by_camera": reading["barcode_evidence_by_camera"],
        "barcode_status": "side_visible", "requires_flip": True,
        "manipulation_stage": "final_flip", "visible_face_labels": reading["visible_face_labels"],
        "targets": {a: {"target_key": t["target_key"]} for a, t in reading["targets"].items()},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18895)
    parser.add_argument("--staged_endpoint", default="http://127.0.0.1:18894")
    parser.add_argument("--reading_endpoint", default="http://127.0.0.1:18893")
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    reader = ExternalVlmPlannerClient(args.reading_endpoint, timeout_s=180)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, value):
            content = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"error": "not found"})
            self.reply(200, {"status": "ok", "staged_approach": True,
                            "image_encodings": ["jpeg", "png"],
                            "event_execution": {"plan_staged_approach": "staged_qwen_then_visual_up_crosscheck"},
                            "upstream_staged": args.staged_endpoint, "upstream_reading": args.reading_endpoint,
                            "uses_simulator_state": False})

        def do_POST(self):
            record = {}
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 32 * 1024 * 1024:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(size))
                if payload.get("event") != "plan_staged_approach":
                    raise ValueError("Router only supports staged approach; use the separate completion endpoint")
                with urlopen(Request(args.staged_endpoint, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}), timeout=180) as response:
                    staged = validate_staged_approach(json.load(response))
                record["staged_response"] = staged
                result = staged
                if staged["barcode_status"] == "up":
                    import numpy as np
                    from PIL import Image
                    encoded = payload.get("images_base64", payload.get("images_jpeg_base64", {}))
                    images = {name: np.asarray(Image.open(BytesIO(base64.b64decode(value))).convert("RGB"))
                              for name, value in encoded.items()}
                    reading = reader.plan_approach(images)
                    record["fresh_reading"] = reading
                    result = reconcile_up(staged, reading)
                record["result"] = result
                self.reply(200, result)
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                self.reply(400, {"error": type(exc).__name__, "detail": str(exc)})
            finally:
                with lock, args.audit.open("a") as log:
                    log.write(json.dumps(record) + "\n")

    print(f"STAGED_CONSISTENCY_ROUTER port={args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
