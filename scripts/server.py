"""
vlm_server.py

Simple HTTP server that exposes a /infer endpoint:

Request JSON:
{
  "query": "Where is the chair relative to the camera?",
  "image_base64": "<PNG-encoded image as base64 string>"
}

Response JSON:
{
  "answer": "front-left",
  "raw": {... optional debug info ...}
}
"""

from __future__ import annotations
import base64
import io
from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel
from PIL import Image

from src.model_zoo import load_model  # assumes you implemented this

app = FastAPI(title="VLM Server")
# load model once at startup
model = load_model("qwen2_vl_2b")  # or whatever key you use


class InferRequest(BaseModel):
    query: str
    image_base64: str


class InferResponse(BaseModel):
    answer: str
    raw: Dict[str, Any]


def decode_image(b64_str: str) -> Image.Image:
    """Decode a base64 string (PNG/JPEG) into a PIL Image."""
    img_bytes = base64.b64decode(b64_str)
    buf = io.BytesIO(img_bytes)
    img = Image.open(buf).convert("RGB")
    return img


@app.post("/infer", response_model=InferResponse)
def infer(req: InferRequest) -> InferResponse:
    img = decode_image(req.image_base64)
    out = model.infer(img, req.query)
    answer = out.get("answer", "")
    return InferResponse(answer=answer, raw=out)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("scripts.vlm_server:app", host="0.0.0.0", port=8000, reload=False)
