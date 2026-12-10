"""Server-owned Qwen base/full-model or PEFT-adapter endpoint for CoverObjects."""
import argparse
import base64
import io
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .paths import artifact_path, configure_caches, require_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--gpu", type=int, choices=(0, 4), required=True)
    parser.add_argument("--port", type=int, default=18930)
    parser.add_argument("--audit", required=True)
    args = parser.parse_args()
    require_server()
    audit = artifact_path(args.audit)
    if audit.exists():
        raise FileExistsError("Use a new Qwen audit file")
    configure_caches()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration
    torch.set_num_threads(2)
    requested_model = Path(args.model).expanduser().resolve() if Path(args.model).expanduser().exists() else args.model
    adapter_config_path = Path(requested_model) / "adapter_config.json" if isinstance(requested_model, Path) else None
    adapter_config = None
    base_model = requested_model
    if adapter_config_path is not None and adapter_config_path.is_file():
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
        base_model = adapter_config.get("base_model_name_or_path")
        if not base_model:
            raise ValueError("Qwen adapter_config lacks base_model_name_or_path")
    config = AutoConfig.from_pretrained(base_model)
    classes = {"qwen2_5_vl":Qwen2_5_VLForConditionalGeneration,"qwen3_vl":Qwen3VLForConditionalGeneration}
    if config.model_type not in classes:
        raise ValueError(f"Unsupported vision model architecture: {config.model_type}")
    processor_source = requested_model if isinstance(requested_model, Path) and any(
        (requested_model / name).is_file() for name in ("processor_config.json", "preprocessor_config.json")
    ) else base_model
    processor = AutoProcessor.from_pretrained(processor_source, min_pixels=224*224, max_pixels=448*448)
    model = classes[config.model_type].from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
    if adapter_config is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, requested_model)
    model.eval()
    audit.parent.mkdir(parents=True, exist_ok=True)
    stream = audit.open("x")
    metadata = dict(task="CoverObjects_FourAgents_v2", model=str(requested_model),
                    base_model=str(base_model), peft_adapter=adapter_config is not None,
                    model_type=config.model_type, gpu=args.gpu, pid=os.getpid())

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200 if self.path == "/health" else 404, metadata)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.reply(404, {"error": "unknown endpoint"})
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 32*1024*1024:
                    raise ValueError("Invalid request size")
                request = json.loads(self.rfile.read(size))
                messages = []
                images = []
                for message in request["messages"]:
                    content = message["content"]
                    if isinstance(content, list):
                        converted = []
                        for item in content:
                            if item["type"] == "image_url":
                                url = item["image_url"]["url"]
                                if not url.startswith("data:image/png;base64,"):
                                    raise ValueError("Only inline PNG inputs are accepted")
                                image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1], validate=True))).convert("RGB")
                                converted.append({"type": "image", "image": image})
                                images.append(image)
                            else:
                                converted.append(item)
                        content = converted
                    elif config.model_type == "qwen3_vl":
                        # Qwen3's processor tokenizes multimodal messages
                        # directly and requires typed text blocks as well.
                        content = [{"type":"text","text":content}]
                    messages.append({"role": message["role"], "content": content})
                if config.model_type == "qwen3_vl":
                    inputs = processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                           return_dict=True,return_tensors="pt").to("cuda:0")
                else:
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[text], images=images or None, padding=True, return_tensors="pt").to("cuda:0")
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=min(int(request.get("max_tokens", 700)), 1024),
                                               do_sample=False)
                answer = processor.batch_decode(generated[:, inputs.input_ids.shape[1]:],
                                                skip_special_tokens=True)[0].strip()
                stream.write(json.dumps({"request": request, "answer": answer}) + "\n")
                stream.flush()
                self.reply(200, {"model": args.model, "choices": [{"message": {"role": "assistant", "content": answer}}]})
            except Exception as error:
                stream.write(json.dumps({"error": repr(error)}) + "\n")
                stream.flush()
                self.reply(400, {"error": str(error)})

    print("COVEROBJECTS_QWEN_READY " + json.dumps(metadata), flush=True)
    try:
        HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    finally:
        stream.close()


if __name__ == "__main__":
    main()
