#!/usr/bin/env python3
"""fine-tuned Qwen2.5-VL coordinator를 FlipBoxes HTTP endpoint로 제공한다.

``ExternalVlmPlannerClient``가 보내는 네 JPEG로 접근 또는 착지 후 완료를 판단한다.
simulator pose, face oracle, teacher phase는 받지 않는다. 완료 판단은 새로운
``plan_completion`` 생성이며, 이전 접근 계획에서 완료 승인을 만들어 내지 않는다.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    from .coordinator_image_preprocessing import (
        load_preprocessing_spec,
        preprocess_pil_image,
    )
    from .completion_vlm_input import completion_image_views, completion_model_prompt
    from .staged_vlm_contract import staged_approach_model_prompt, validate_staged_approach, staged_approach_candidates, serialize_staged_answer
    from .staged_approach_input import load_approach_view_spec, approach_image_views, approach_model_prompt, DETAIL_VIEW_SPEC
except ImportError:  # ``python serve_coordinator_vlm_qwen.py`` 직접 실행도 지원한다.
    from coordinator_image_preprocessing import (
        load_preprocessing_spec,
        preprocess_pil_image,
    )
    from completion_vlm_input import completion_image_views, completion_model_prompt
    from staged_vlm_contract import staged_approach_model_prompt, validate_staged_approach, staged_approach_candidates, serialize_staged_answer
    from staged_approach_input import load_approach_view_spec, approach_image_views, approach_model_prompt, DETAIL_VIEW_SPEC


CAMERA_ORDER = (
    "vlm_northeast_camera",
    "vlm_northwest_camera",
    "vlm_southeast_camera",
    "vlm_southwest_camera",
)
MAX_REQUEST_BYTES = 20 * 1024 * 1024


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base_model", default=None,
                        help="Optional consistency check; LoRA base defaults to its saved adapter configuration.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--gpu", default="4")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--num_beams", type=int, default=1,
                        help="Deterministic generation beam width; 1 preserves greedy decoding.")
    parser.add_argument("--repetition_penalty", type=float, default=None,
                        help="Override the bundle's generation penalty; 1.0 allows repeated JSON schema values without a prose penalty.")
    parser.add_argument("--completion_barcode_pass", action="store_true",
                        help="Read fresh completion RGB with the trained face schema before judging support/clearance.")
    parser.add_argument("--staged_approach", action="store_true",
                        help="Enable v3 neutral-reveal/L-regrasp requests for the staged model profile.")
    parser.add_argument("--staged_approach_grammar", action="store_true",
                        help="Constrain v3 JSON to all 79 valid evidence/face-assignment answers.")
    parser.add_argument(
        "--bearer_token_env",
        default=None,
        help="Optional env var whose value clients must send as Bearer token.",
    )
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.max_new_tokens <= 0:
        parser.error("port and max_new_tokens must be positive/valid")
    if not 1 <= args.num_beams <= 8:
        parser.error("num_beams must be between 1 and 8")
    if args.repetition_penalty is not None and (not math.isfinite(args.repetition_penalty) or args.repetition_penalty <= 0):
        parser.error("repetition_penalty must be finite and positive")
    if args.staged_approach and args.completion_barcode_pass:
        parser.error("The staged model uses direct completion; legacy v2 barcode-pass inference must be disabled")
    if args.staged_approach_grammar and not args.staged_approach:
        parser.error("Staged approach grammar requires --staged_approach")
    return args


def _resolve_base_model(adapter: Path, kind: str, requested: str | None) -> str:
    if kind != "lora":
        return str(adapter)
    configured = json.loads((adapter / "adapter_config.json").read_text()).get("base_model_name_or_path")
    if not isinstance(configured, str) or not configured.strip():
        raise ValueError("LoRA adapter must identify its training base model")
    if requested is not None and requested != configured:
        same_path = Path(requested).exists() and Path(configured).exists() and Path(requested).resolve() == Path(configured).resolve()
        if not same_path:
            raise ValueError(f"Requested LoRA base {requested!r} differs from training base {configured!r}")
    return configured


def _candidate_prefix_constraint(tokenizer, verdicts, input_length, *, serialize=None):
    eos = tokenizer.eos_token_id
    serialize = serialize or (lambda value: json.dumps(value, separators=(",", ":")))
    candidates = [tokenizer.encode(serialize(candidate), add_special_tokens=False) + [eos]
                  for candidate in verdicts]
    def allowed_tokens(batch_id, token_ids):
        del batch_id
        prefix = token_ids[input_length:].tolist()
        allowed = {sequence[len(prefix)] for sequence in candidates
                   if len(sequence) > len(prefix) and sequence[:len(prefix)] == prefix}
        if not allowed and any(prefix[:len(sequence)] == sequence and all(t == eos for t in prefix[len(sequence):])
                               for sequence in candidates):
            return [eos]
        if not allowed:
            raise ValueError("Generation left its output grammar")
        return sorted(allowed)
    return allowed_tokens


def _strip_json_fence(text: str) -> str:
    """모델이 실수로 붙인 하나의 Markdown fence만 제거하고 JSON 자체는 보존한다."""

    value = text.strip()
    if value.startswith("```") and value.endswith("```"):
        lines = value.splitlines()
        if len(lines) >= 3:
            value = "\n".join(lines[1:-1]).strip()
    return value


def _validate_model_generated_response(payload: dict, result: dict) -> dict:
    """Qwen raw JSON을 검증하고 flip semantics만 VLA용 문장으로 compile한다."""

    try:
        from .external_vlm_planner import parse_approach_plan
    except ImportError:
        from external_vlm_planner import parse_approach_plan

    event = payload.get("event")
    if event == "plan_staged_approach":
        return validate_staged_approach(result)
    if event == "plan_completion":
        try:
            from .staged_coordination import validate_completion
        except ImportError:
            from staged_coordination import validate_completion
        validate_completion(result)
        return result
    if event == "plan_approach":
        # 공용 parser는 oracle/중간 dataset의 legacy semantic JSON도 읽기 때문에
        # evidence field를 선택적으로 허용한다. 실제 image Qwen server 경계에서는
        # 네 영상을 각각 판독했다는 결과가 반드시 있어야 하므로 더 엄격히 검사한다.
        evidence = result.get("barcode_evidence_by_camera")
        if not isinstance(evidence, dict) or set(evidence) != set(CAMERA_ORDER):
            raise ValueError(
                "Qwen plan_approach must include barcode_evidence_by_camera "
                "with exactly the four coordinator cameras"
            )
        parse_approach_plan(result)
        return result
    raise ValueError(f"Unknown event: {event!r}")


class QwenCoordinator:
    def __init__(self, args: argparse.Namespace):
        # CUDA_VISIBLE_DEVICES를 torch import보다 먼저 설정한다. process 내부 cuda:0은
        # CLI로 선택한 physical GPU 하나에만 대응한다.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.image_preprocessing = load_preprocessing_spec(args.adapter)
        self.approach_view_spec = load_approach_view_spec(args.adapter)
        if self.approach_view_spec == DETAIL_VIEW_SPEC and self.image_preprocessing['mode'] != 'none':
            raise ValueError('Full/detail approach inputs must preserve the full source images')
        processor_min_pixels = int(self.image_preprocessing["processor_min_pixels"])
        processor_max_pixels = int(self.image_preprocessing["processor_max_pixels"])
        self.processor = AutoProcessor.from_pretrained(
            # Trainer가 adapter root에 저장한 processor/chat template를 그대로
            # 다시 연다. base-model default를 새로 만들면 transformers version의
            # fast/slow default 변화가 학습 시점과 다른 입력을 만들 수 있다.
            str(args.adapter),
            min_pixels=processor_min_pixels,
            max_pixels=processor_max_pixels,
        )
        bundle_kind = _model_bundle_kind(args.adapter)
        if bundle_kind == "lora":
            from peft import PeftModel

            base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                args.base_model,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map={"": 0},
            )
            self.model = PeftModel.from_pretrained(base, str(args.adapter)).eval()
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(args.adapter),
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map={"": 0},
            ).eval()
        self.max_new_tokens = int(args.max_new_tokens)
        self.num_beams = int(args.num_beams)
        override_penalty = getattr(args, 'repetition_penalty', None)
        self.repetition_penalty = float(self.model.generation_config.repetition_penalty
                                        if override_penalty is None else override_penalty)
        self.completion_barcode_pass = bool(args.completion_barcode_pass)
        self.staged_approach = bool(args.staged_approach)
        self.staged_approach_grammar = bool(getattr(args, "staged_approach_grammar", False))
        # ThreadingHTTPServer의 동시 request가 같은 generate/cache를 건드리지 않는다.
        self.lock = threading.Lock()
        # health 조회는 긴 model generation lock을 기다리지 않아야 한다. counter만
        # 보호하는 짧은 lock을 따로 두어 monitoring timeout이 추론을 방해하지 않는다.
        self.counter_lock = threading.Lock()
        # 평가가 HTTP 응답 존재만 보고 deterministic compiler를 실제 VLM 추론으로
        # 오인하지 않도록 event별 model.generate 호출 수를 health에 공개한다.
        self.generation_counts = {"plan_approach": 0, "plan_staged_approach": 0, "plan_flip": 0, "plan_completion": 0}
        self.validated_generation_counts = dict(self.generation_counts)

    @staticmethod
    def _decode_images(payload: dict):
        from PIL import Image

        explicit = "images_base64" in payload
        if explicit and "images_jpeg_base64" in payload:
            raise ValueError("Ambiguous image payload fields")
        encoding = payload.get("image_encoding") if explicit else None
        if explicit and encoding not in {"jpeg", "png"}:
            raise ValueError("Explicit image payload requires jpeg or png encoding")
        encoded = payload.get("images_base64" if explicit else "images_jpeg_base64")
        if not isinstance(encoded, dict) or set(encoded) != set(CAMERA_ORDER):
            raise ValueError(f"Request must contain exactly four cameras: {CAMERA_ORDER}")
        images = {}
        for name in CAMERA_ORDER:
            try:
                raw = base64.b64decode(encoded[name], validate=True)
                source = Image.open(BytesIO(raw))
                if explicit and source.format != {"jpeg": "JPEG", "png": "PNG"}[encoding]:
                    raise ValueError("Image bytes disagree with declared encoding")
                image = source.convert("RGB")
                image.load()
            except Exception as exc:
                raise ValueError(f"Could not decode {name} image") from exc
            images[name] = image
        return images

    @staticmethod
    def _request_text(payload: dict) -> str:
        event = payload.get("event")
        prompt = str(payload.get("prompt", "")).strip()
        response_schema = payload.get("response_schema")
        if not prompt or not isinstance(response_schema, dict):
            raise ValueError("Request requires prompt and response_schema")
        if event == "plan_completion":
            return completion_model_prompt(payload)
        if event == "plan_staged_approach":
            return staged_approach_model_prompt(payload)
        if event == "plan_approach":
            # SFT의 convert_coordinator_vlm_to_qwen._human_prompt와 글자 단위로
            # 같은 suffix를 사용한다. 여기서 전체 schema 예시 JSON을 넣으면 작은
            # LoRA가 image reasoning 결과 대신 그 예시를 그대로 복사한다.
            return (
                f"{prompt}\n\n"
                "First inspect each image independently. Before the other fields, include "
                "barcode_evidence_by_camera with exactly the four named cameras and one of "
                "side_barcode, top_barcode, or absent for each camera. Use a barcode value "
                "only when the barcode marking is visibly present in that RGB image. "
                "Return only one JSON object with schema flipboxes_vlm_approach_v2. "
                "Do not add Markdown fences or explanatory text."
            )
        raise ValueError(f"Unknown event: {event!r}")

    def infer(self, payload: dict) -> dict:
        event = payload.get("event")
        if event == "plan_staged_approach" and not getattr(self, "staged_approach", False):
            raise ValueError("Endpoint has not enabled the staged v3 approach profile")
        if event == "plan_approach" and getattr(self, "staged_approach", False):
            raise ValueError("Staged endpoint requires plan_staged_approach; legacy v2 semantics are disabled")
        decoded_images = self._decode_images(payload)
        # Unknown/legacy events are rejected before image preprocessing/generation.
        request_text = self._request_text(payload)
        if event == "plan_staged_approach":
            request_text = approach_model_prompt(request_text, getattr(self, 'approach_view_spec', None))
        barcode_reading = None
        if event == "plan_completion" and self.completion_barcode_pass:
            try:
                from .external_vlm_planner import FACE_RULE_PROMPT, APPROACH_RESPONSE_SCHEMA
            except ImportError:
                from external_vlm_planner import FACE_RULE_PROMPT, APPROACH_RESPONSE_SCHEMA
            from PIL import Image
            reading_images = {}
            for name, rgb in decoded_images.items():
                buffer = BytesIO()
                rgb.resize((224, 224), Image.Resampling.LANCZOS).save(buffer, format="JPEG", quality=95)
                reading_images[name] = base64.b64encode(buffer.getvalue()).decode("ascii")
            # Reuse this model's trained face-reading interface on *these new*
            # frames. No earlier approach plan or simulator orientation enters
            # the request. This is a real additional model.generate invocation.
            barcode_reading = self.infer({"event": "plan_approach", "prompt": FACE_RULE_PROMPT,
                                         "response_schema": APPROACH_RESPONSE_SCHEMA,
                                         "images_jpeg_base64": reading_images})
            request_text += ("\nYour fresh face reading of these same images was: "
                             + json.dumps(barcode_reading)
                             + "\nKeep the barcode orientation consistent with that visual reading. "
                             "Independently inspect belt support and pad separation in the full views.")
            print("QWEN_COMPLETION_FRESH_BARCODE_READING " + json.dumps(barcode_reading, sort_keys=True), flush=True)
        # Completion must include the pads and belt, which the tight box ROI
        # used for barcode reading can crop away.
        images = (decoded_images if event == "plan_completion" else {
            name: preprocess_pil_image(image, self.image_preprocessing)
            for name, image in decoded_images.items()
        })
        content = []
        views = (completion_image_views(images) if event == "plan_completion" else
                 approach_image_views(images, getattr(self, 'approach_view_spec', None)) if event == "plan_staged_approach" else
                 [(f"Image {index}: {name}", images[name]) for index, name in enumerate(CAMERA_ORDER, 1)])
        for label, image in views:
            content.append({"type": "text", "text": label})
            content.append({"type": "image", "image": image})
        # The official dataset builder strips each text segment, including the
        # final prompt. Keep the same user-token prefix during inference.
        content.append({"type": "text", "text": request_text.strip()})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda:0")
        input_length = int(inputs["input_ids"].shape[-1])
        generation_options = {}
        if event == "plan_completion":
            try:
                from .staged_coordination import completion_candidates
            except ImportError:
                from staged_coordination import completion_candidates
            # Finite output grammar: the model still selects each visual flag
            # from its image-conditioned logits. Schema/command consistency is
            # guaranteed without fixing an expected visual answer or consulting
            # the simulator. A negative verdict can never carry a button command.
            tokenizer = self.processor.tokenizer
            verdicts = completion_candidates()
            if barcode_reading is not None:
                evidence = barcode_reading["barcode_evidence_by_camera"].values()
                barcode_up = (barcode_reading["barcode_status"] == "up"
                              and "top_barcode" in evidence and "side_barcode" not in evidence)
                # The barcode flag is this same VLM's fresh, validated visual
                # classification. It is not an oracle label or expected answer.
                verdicts = [v for v in verdicts if v["barcode_up"] == barcode_up]
            generation_options["prefix_allowed_tokens_fn"] = _candidate_prefix_constraint(
                tokenizer, verdicts, input_length, serialize=serialize_staged_answer if self.staged_approach else None)
        elif event == "plan_staged_approach" and self.staged_approach_grammar:
            generation_options["prefix_allowed_tokens_fn"] = _candidate_prefix_constraint(
                self.processor.tokenizer, staged_approach_candidates(), input_length, serialize=serialize_staged_answer)
        with self.lock, self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                # An explicit 1.0 permits schema values to repeat prompt words.
                # Keep the trained bundle's default unless a compared profile
                # requests an override: neutral penalty can change other scenes.
                repetition_penalty=self.repetition_penalty,
                num_beams=self.num_beams,
                use_cache=True,
                **generation_options,
            )
            with self.counter_lock:
                self.generation_counts[event] += 1
        decoded = self.processor.decode(
            generated[0, input_length:], skip_special_tokens=True
        )
        print(
            "QWEN_COORDINATOR_GENERATION "
            f"event={event} input_tokens={input_length} "
            f"output_tokens={int(generated.shape[-1]) - input_length}",
            flush=True,
        )
        try:
            result = json.loads(_strip_json_fence(decoded))
        except json.JSONDecodeError:
            # Fine-tuned model의 실제 raw generation을 남겨 JSON truncation,
            # duplicate object, Markdown suffix 중 무엇인지 재현 가능하게 한다.
            # 이미지나 prompt는 출력하지 않고 assistant text만 길이를 제한해 기록한다.
            print(
                "QWEN_COORDINATOR_RAW_INVALID_JSON "
                f"{decoded[:8192]!r}",
                flush=True,
            )
            raise
        if not isinstance(result, dict):
            raise TypeError("Qwen response must decode to a JSON object")
        # 같은 parser를 client와 server 양쪽에서 실행해 malformed output이 VLA까지
        # 전달되지 않게 한다. approach는 원본 strict JSON, flip은 검증된 compact
        # semantics를 학습 당시의 canonical VLA language로 compile해 반환한다.
        try:
            response = _validate_model_generated_response(payload, result)
        except (TypeError, ValueError):
            print(
                "QWEN_COORDINATOR_RAW_INVALID_SEMANTICS "
                f"{decoded[:8192]!r}",
                flush=True,
            )
            raise
        with self.counter_lock:
            self.validated_generation_counts[event] += 1
        return response

    def generation_snapshot(self) -> dict[str, dict[str, int]]:
        """event별 생성/semantic 검증 통과 횟수를 thread-safe하게 읽는다."""

        with self.counter_lock:
            return {
                "generated": {
                    key: int(value) for key, value in self.generation_counts.items()
                },
                "validated": {
                    key: int(value)
                    for key, value in self.validated_generation_counts.items()
                },
            }


def _validate_adapter_bundle(adapter: Path) -> Path:
    """config와 실제 LoRA weight가 있는 최소 추론 bundle만 허용한다."""

    adapter = adapter.expanduser().resolve()
    # dry-run도 실제 server와 같은 최소 추론 bundle을 검사한다. config만 남고
    # LoRA weight가 삭제된 directory를 정상이라고 보고하면 긴 VLA 평가를 시작한
    # 뒤 PeftModel 로딩 단계에서야 실패하기 때문이다.
    required_adapter_files = (
        adapter / "adapter_config.json",
        adapter / "adapter_model.safetensors",
    )
    missing_adapter_files = [
        str(path)
        for path in required_adapter_files
        if not path.is_file() or path.stat().st_size <= 0
    ]
    if missing_adapter_files:
        raise FileNotFoundError(
            f"Qwen LoRA adapter is incomplete: missing={missing_adapter_files}"
        )
    return adapter


def _model_bundle_kind(bundle: Path) -> str:
    """추론 bundle이 LoRA인지 full model인지 파일 계약으로 판별한다."""

    bundle = bundle.expanduser().resolve()
    if (bundle / "adapter_config.json").is_file():
        _validate_adapter_bundle(bundle)
        return "lora"
    full_weights = [
        path
        for path in bundle.glob("model*.safetensors")
        if path.is_file() and path.stat().st_size > 0
    ]
    if not (bundle / "config.json").is_file() or not full_weights:
        raise FileNotFoundError(
            f"Qwen bundle is neither a complete LoRA nor full model: {bundle}"
        )
    return "full_llm_merger"


def _bundle_identity(bundle: Path, *, kind: str) -> dict:
    """health 응답으로 실제 로드한 bundle을 평가 결과와 결박한다.

    수 GB weight 전체를 매 server 시작마다 다시 hash하지는 않는다. 대신 load에
    사용된 절대 경로, config/provenance hash와 모든 weight shard의 이름·크기를
    기록한다. 완료 감사에서는 같은 bundle을 직접 다시 검사한다.
    """

    bundle = bundle.expanduser().resolve()
    config_name = "adapter_config.json" if kind == "lora" else "config.json"
    config = bundle / config_name
    provenance = bundle / "flipboxes_coordinator_training_provenance.json"
    preprocessing = bundle / "flipboxes_coordinator_image_preprocessing.json"
    weight_pattern = "adapter_model.*" if kind == "lora" else "model*.safetensors"
    weights = sorted(
        path for path in bundle.glob(weight_pattern) if path.is_file() and path.stat().st_size > 0
    )
    return {
        "path": str(bundle),
        "kind": kind,
        "config_sha256": _sha256(config),
        "training_provenance_sha256": _sha256(provenance) if provenance.is_file() else None,
        "image_preprocessing_sha256": _sha256(preprocessing) if preprocessing.is_file() else None,
        "weight_files": [
            {"name": path.name, "size_bytes": path.stat().st_size} for path in weights
        ],
    }


def main() -> None:
    args = parse_args()
    adapter = args.adapter.expanduser().resolve()
    bundle_kind = _model_bundle_kind(adapter)
    args.adapter = adapter
    args.base_model = _resolve_base_model(adapter, bundle_kind, args.base_model)
    bundle_identity = _bundle_identity(adapter, kind=bundle_kind)
    if args.dry_run:
        print(
            f"QWEN_COORDINATOR_SERVER_DRY_RUN adapter={adapter} "
            f"kind={bundle_kind} host={args.host} port={args.port} gpu={args.gpu}"
        )
        return
    required_token = None
    if args.bearer_token_env:
        required_token = os.environ.get(args.bearer_token_env)
        if not required_token:
            raise RuntimeError(f"Bearer token env is empty: {args.bearer_token_env}")
    coordinator = QwenCoordinator(args)

    class Handler(BaseHTTPRequestHandler):
        def _json_response(self, status: int, value: dict) -> None:
            raw = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path != "/health":
                self._json_response(404, {"error": "not found"})
                return
            self._json_response(
                200,
                {
                    "status": "ok",
                    "model": args.base_model,
                    "bundle": bundle_identity,
                    "image_preprocessing": coordinator.image_preprocessing,
                    "image_encodings": ["jpeg", "png"],
                    "staged_preferred_image_encoding": "png",
                    "decoding": {"do_sample": False, "num_beams": coordinator.num_beams,
                                 "repetition_penalty": coordinator.repetition_penalty,
                                 "max_new_tokens": coordinator.max_new_tokens},
                    "completion_views": "four_full_frames_plus_fixed_station_details_v1",
                    "completion_decoding": "eight_visual_verdicts_with_consistent_commands_v1",
                    "completion_barcode_pass": coordinator.completion_barcode_pass,
                    "staged_approach": coordinator.staged_approach,
                    "approach_view_spec": coordinator.approach_view_spec,
                    "staged_approach_decoding": ("79_consistent_visual_answers_v1" if coordinator.staged_approach_grammar else "unconstrained"),
                    "answer_serialization": ("sft_sorted_keys_spaced_json_v1" if coordinator.staged_approach else "legacy_compact_json_v1"),
                    "event_execution": {
                        "plan_approach": "disabled" if coordinator.staged_approach else "qwen_generate",
                        "plan_staged_approach": "qwen_generate_v3" if coordinator.staged_approach else "disabled",
                        "plan_flip": "disabled_deterministic_compiler_in_runner",
                        "plan_completion": "qwen_generate_full_frame",
                    },
                    "generation_counts": coordinator.generation_snapshot(),
                },
            )

        def do_POST(self):
            if required_token is not None and self.headers.get("Authorization") != f"Bearer {required_token}":
                self._json_response(401, {"error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError(f"Invalid request size: {length}")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict):
                    raise TypeError("Request body must be a JSON object")
                result = coordinator.infer(payload)
            except Exception as exc:
                print(f"QWEN_COORDINATOR_REQUEST_ERROR {type(exc).__name__}: {exc}", flush=True)
                self._json_response(400, {"error": type(exc).__name__, "detail": str(exc)})
                return
            print(f"QWEN_COORDINATOR_EVENT event={payload.get('event')}", flush=True)
            self._json_response(200, result)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"QWEN_COORDINATOR_SERVER adapter={adapter} host={args.host} "
        f"port={args.port} visible_gpu={args.gpu}",
        flush=True,
    )
    print(
        "QWEN_COORDINATOR_BUNDLE "
        + json.dumps(bundle_identity, ensure_ascii=False, separators=(",", ":")),
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
