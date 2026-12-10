#!/usr/bin/env python3
"""Serve the fine-tuned Chair Qwen coordinator with finite JSON decoding."""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import threading

from .assignment_code import (
    ASSIGNMENT_CODE_PROMPT,
    assignment_code_candidates,
    expand_assignment_code,
    validate_assignment_code,
)
from .decision_token import (
    ASSIGNMENT_TOKEN_CONTRACT,
    ASSIGNMENT_TOKEN_PROMPT,
    COMPLETION_TOKEN_CONTRACT,
    COMPLETION_TOKEN_PROMPT,
    assignment_token_candidates,
    completion_token_candidates,
    expand_assignment_token,
    expand_completion_token,
    validate_token,
)
from .evaluate_qwen_adapter import (
    multimodal_content,
    prefix_constraint,
    qwen_processor_source,
)
from .vlm_contract import (
    CAMERA_CONTRACTS,
    DEFAULT_CAMERA_CONTRACT,
    PROMPT_SERIALIZATION_CONTRACT,
    adapt_prompt_to_camera_contract,
    assignment_candidates,
    completion_candidates,
    cameras_for_contract,
    validate_assignment,
    validate_completion,
)


def open_audit_stream(audit: Path, *, resume: bool):
    """Open a lossless VLM audit, rejecting accidental overwrite."""

    if audit.exists() and not resume:
        raise FileExistsError(audit)
    audit.parent.mkdir(parents=True, exist_ok=True)
    stream = audit.open("a" if resume else "x")
    if resume:
        stream.write(json.dumps({
            "event": "server_session_resumed",
            "pid": os.getpid(),
            "prior_audit_preserved": True,
        }) + "\n")
        stream.flush()
    return stream


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18931)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument(
        "--resume-audit",
        action="store_true",
        help="Append to an existing audit after a validated evaluator resume.",
    )
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--max-pixels", type=int, default=448 * 448)
    parser.add_argument(
        "--camera-contract", choices=tuple(CAMERA_CONTRACTS),
        default=DEFAULT_CAMERA_CONTRACT,
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--compact-assignment-code", action="store_true",
        help="Decode chair_rank_code_v1 internally and expand it to the public task schema",
    )
    output_group.add_argument(
        "--decision-token",
        action="store_true",
        help="Decode one assignment/completion token internally and expand public JSON",
    )
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    adapter = args.adapter.expanduser().resolve()
    audit = args.audit.expanduser().resolve()
    if audit.exists() and not args.resume_audit:
        raise FileExistsError(audit)
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    base_model = adapter_config["base_model_name_or_path"]

    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if args.min_pixels <= 0 or args.max_pixels < args.min_pixels:
        raise ValueError("Invalid Chair Qwen pixel bounds")
    # Epoch snapshots contain LoRA/tokenizer state but the Qwen trainer only
    # writes vision-processor files to the final output.  The processor itself
    # is not trained, so intermediate and final adapters must use the same
    # fallback contract as evaluate_qwen_adapter.
    processor_source = qwen_processor_source(adapter, base_model)
    processor = AutoProcessor.from_pretrained(
        processor_source, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="flash_attention_2",
    )
    model = PeftModel.from_pretrained(base, adapter).eval()
    lock = threading.Lock()
    counts = {"plan_leg_assignments": 0, "plan_completion": 0}
    stream = open_audit_stream(audit, resume=args.resume_audit)

    def predict(request: dict) -> dict:
        event = request.get("event")
        if event == "plan_leg_assignments":
            camera_event = "assignment"
            cameras = cameras_for_contract(args.camera_contract, camera_event)
            if args.decision_token:
                candidates = assignment_token_candidates()
                validator = lambda value: validate_token(
                    value, tuple(candidates), ASSIGNMENT_TOKEN_CONTRACT
                )
            elif args.compact_assignment_code:
                candidates, validator = assignment_code_candidates(), validate_assignment_code
            else:
                candidates, validator = assignment_candidates(), validate_assignment
        elif event == "plan_completion":
            camera_event = "completion"
            cameras = cameras_for_contract(args.camera_contract, camera_event)
            if args.decision_token:
                candidates = completion_token_candidates()
                validator = lambda value: validate_token(
                    value, tuple(candidates), COMPLETION_TOKEN_CONTRACT
                )
            else:
                candidates, validator = completion_candidates(), validate_completion
        else:
            raise ValueError(f"Unknown Chair VLM event: {event!r}")
        encoded = request.get("images_base64")
        if request.get("camera_contract") != args.camera_contract:
            raise ValueError(
                f"{event} camera contract mismatch: expected {args.camera_contract!r}"
            )
        if not isinstance(encoded, dict) or set(encoded) != set(cameras):
            raise ValueError(f"{event} requires exactly {cameras}")
        images = []
        for camera in cameras:
            image = Image.open(BytesIO(base64.b64decode(encoded[camera], validate=True))).convert("RGB")
            image.load()
            images.append(image)
        if args.decision_token:
            prompt_text = (
                ASSIGNMENT_TOKEN_PROMPT
                if event == "plan_leg_assignments"
                else COMPLETION_TOKEN_PROMPT
            )
        elif event == "plan_leg_assignments" and args.compact_assignment_code:
            prompt_text = ASSIGNMENT_CODE_PROMPT
        else:
            prompt_text = str(request.get("prompt", "")).strip()
        prompt_text = adapt_prompt_to_camera_contract(
            prompt_text, camera_event, args.camera_contract
        )
        training_prompt = prompt_text.strip() + "\n\n" + "\n".join(
            f"current {camera}\n<image>" for camera in cameras
        )
        messages = [{"role": "user", "content": multimodal_content(training_prompt, images)}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to("cuda:0")
        with lock, torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                prefix_allowed_tokens_fn=prefix_constraint(
                    processor.tokenizer, candidates, inputs.input_ids.shape[1]
                ),
            )
        answer_text = processor.batch_decode(
            generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )[0].strip()
        answer = answer_text if args.decision_token else json.loads(answer_text)
        validator(answer)
        counts[event] += 1
        stream.write(json.dumps({"event": event, "answer": answer}) + "\n")
        stream.flush()
        if event == "plan_leg_assignments" and args.decision_token:
            return expand_assignment_token(answer)
        if event == "plan_completion" and args.decision_token:
            return expand_completion_token(answer)
        if event == "plan_leg_assignments" and args.compact_assignment_code:
            return expand_assignment_code(answer)
        return answer

    metadata = {
        "task": "PegInHole_Middle_Chair_v1",
        "model": str(adapter),
        "base_model": str(base_model),
        "gpu": args.gpu,
        "pid": os.getpid(),
        "audit_mode": "append_resume" if args.resume_audit else "exclusive_new",
        "assignment_schema": "chair_distance_rank_assignment_v2",
        "finite_assignment_candidates": 6,
        "assignment_model_output_contract": (
            ASSIGNMENT_TOKEN_CONTRACT
            if args.decision_token
            else "chair_rank_code_v1"
            if args.compact_assignment_code
            else "chair_distance_rank_assignment_v2"
        ),
        "completion_model_output_contract": (
            COMPLETION_TOKEN_CONTRACT if args.decision_token else "chair_completion_v1"
        ),
        "assignment_http_output_contract": "chair_distance_rank_assignment_v2",
        "completion_http_output_contract": "chair_completion_v1",
        "finite_completion_candidates": 4 if args.decision_token else 16,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "prompt_serialization_contract": PROMPT_SERIALIZATION_CONTRACT,
        "camera_contract": args.camera_contract,
        "assignment_cameras": list(
            cameras_for_contract(args.camera_contract, "assignment")
        ),
        "completion_cameras": list(
            cameras_for_contract(args.camera_contract, "completion")
        ),
    }

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, value: dict) -> None:
            payload = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self.reply(200 if self.path == "/health" else 404, {**metadata, "generation_counts": counts})

        def do_POST(self):
            if self.path != "/v1/chair":
                self.reply(404, {"error": "unknown endpoint"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 64 * 1024 * 1024:
                    raise ValueError("Invalid Chair VLM request size")
                self.reply(200, predict(json.loads(self.rfile.read(size))))
            except Exception as error:
                stream.write(json.dumps({"error": repr(error)}) + "\n")
                stream.flush()
                self.reply(400, {"error": str(error)})

        def log_message(self, *_args):
            return

    print("CHAIR_QWEN_READY " + json.dumps(metadata), flush=True)
    try:
        HTTPServer((args.host, args.port), Handler).serve_forever()
    finally:
        stream.close()


if __name__ == "__main__":
    main()
