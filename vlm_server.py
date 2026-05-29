#!/usr/bin/env python3
"""OpenAI-compatible VLM server for Qwen2.5-VL-7B-VRAG on port 8002."""
import argparse, torch, uvicorn, base64, io
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

app = FastAPI()
model = None
processor = None

class ChatMessage(BaseModel):
    role: str
    content: str | List[dict]

class ChatRequest(BaseModel):
    model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    messages: List[ChatMessage]
    temperature: float = 0.0
    max_tokens: int = 512
    max_new_tokens: int = 512

@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    messages = []
    for msg in req.messages:
        content_list = []
        if isinstance(msg.content, str):
            content_list.append({"type": "text", "text": msg.content})
        else:
            for item in msg.content:
                if item.get("type") == "image_url":
                    url = item["image_url"].get("url", "")
                    if url.startswith("data:"):
                        b64 = url.split(",", 1)[1]
                        img = Image.open(io.BytesIO(base64.b64decode(b64)))
                        content_list.append({"type": "image", "image": img})
                    elif url.startswith("http"):
                        import requests
                        img = Image.open(io.BytesIO(requests.get(url, timeout=10).content))
                        content_list.append({"type": "image", "image": img})
                    else:
                        img = Image.open(url)
                        content_list.append({"type": "image", "image": img})
                elif item.get("type") == "text":
                    content_list.append({"type": "text", "text": item["text"]})

        messages.append({"role": msg.role, "content": content_list})

    # Use processor's chat template to properly format with vision tokens
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    imgs = [img for msg in messages for item in msg["content"]
            if isinstance(item, dict) and item.get("type") == "image"
            for img in [item["image"]]]

    inputs = processor(
        text=[prompt],
        images=imgs if imgs else None,
        return_tensors="pt",
        padding=True,
    ).to(model.device)

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature if req.temperature > 0 else 1.0,
            do_sample=req.temperature > 0,
        )
    response_text = processor.batch_decode(
        generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
    )[0]

    return {
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": response_text},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    }

@app.get("/health")
async def health():
    return {"status": "ok"}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/ai/root/VRAG/models/VRAG-7B")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    global model, processor
    print(f"Loading {args.model}...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    )
    processor = Qwen2_5_VLProcessor.from_pretrained(args.model, trust_remote_code=True)
    print(f"Model loaded. Device: {model.device}")
    uvicorn.run(app, host=args.host, port=args.port)

if __name__ == "__main__":
    main()
