"""Deterministic non-VLM coordinator for the TakingBalls VLM ablation.

This service replaces language parsing and final visual reasoning only.  The
simulator still enforces exact physical inventory, settled objects, both DONE
bits, a free shared region, and the peer-hold rule before it sends a completion
request or accepts a button action.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def parse_instruction(text: str) -> dict:
    values = {}
    for color, korean in (("red", "빨간"), ("blue", "파란")):
        match = re.search(rf"{korean}\s*공은\s*(north|south)로.*?([1-5])개", text)
        if match is None:
            raise ValueError(f"cannot deterministically parse {color} assignment/count")
        values[color] = (match.group(1), int(match.group(2)))
    if values["red"][0] == values["blue"][0]:
        raise ValueError("the two colors must be assigned to different robots")
    plan = {
        "schema": "takingballs_plan_v1",
        "keep": {c: values[c][1] for c in ("red", "blue")},
        "assign": {c: values[c][0] for c in ("red", "blue")},
        "remove": {c: 5 - values[c][1] for c in ("red", "blue")},
        "button_agent": "north",
    }
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8096)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def respond(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            audit = {"time": time.time(), "source_sha256": source_sha256}
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 20_000_000:
                    raise ValueError("invalid request length")
                payload = json.loads(self.rfile.read(length))
                event = payload.get("event")
                audit.update(event=event, image_names=sorted(payload.get("images", {})))
                if event == "plan_task":
                    response = parse_instruction(payload.get("instruction", ""))
                    audit["instruction"] = payload.get("instruction")
                elif event == "plan_completion":
                    # The frozen simulator calls this endpoint only after exact
                    # inventory and geometry checks.  Keep an independent READY
                    # guard here so the ablation cannot authorize an early press.
                    if payload.get("memory") != [0, 0, 1, 1]:
                        response = {"decision": "wait", "button_agent": "north", "other_agent_action": "hold"}
                    else:
                        plan = payload.get("plan")
                        if not isinstance(plan, dict) or plan.get("button_agent") != "north":
                            raise ValueError("invalid completion plan")
                        response = {"decision": "press_button", "button_agent": "north", "other_agent_action": "hold"}
                    audit["memory"] = payload.get("memory")
                else:
                    raise ValueError("unknown event")
                audit.update(response=response, validated=True)
                with args.audit.open("a") as stream:
                    stream.write(json.dumps(audit, ensure_ascii=False) + "\n")
                self.respond(200, response)
            except Exception as exc:
                audit.update(error=repr(exc), validated=False)
                with args.audit.open("a") as stream:
                    stream.write(json.dumps(audit, ensure_ascii=False) + "\n")
                self.respond(422, {"error": str(exc)})

    print(f"TakingBalls deterministic coordinator ready on 127.0.0.1:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
