"""
model_zoo.py

minimal adapters for VLMs with a unified .infer(image_path, query) interface

usage:
    from src.model_zoo import load_model
    model = load_model("model_name")    # or dummy
    output = model.infer("path/to/image.jpg", "where is the black leather jacket")
    print(output["answer"])
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np




class BaseVLM:
    """all models expose: infer(image_path, query) -> Dict[str, Any]"""
    name : str

    def infer(self, image_path: str, query: str) -> Dict[str, Any]:
        raise NotImplementedError("BaseVLM is an abstract class")
    

class DummyVLM(BaseVLM):
    """a dummy model that returns the same output."""
    name = "dummy"

    def infer(self, image, query: str) -> Dict[str, Any]:
        return {
            "answer": "N/A",
            "raw": {
                "model": self.name,
                "image": image,
                "query": query,
                "note": "This is a stub. replace with a real model (see Qwen2-VLM, MiniGPT4, etc.)"
            },
        }
    

def _pick_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda().is_available() else "cpu"
    except Exception:
        return "cpu"
    

# --------------------------------
# Qwnen2-VL adapter (HuggingFace)
# --------------------------------

@dataclass
class Qwen2VLMConfig:
    repo_id: str = "Qwen/Qwen2-VL-2B-Instruct"       # small and easy to run
    max_new_tokens: int = 1000
    dtype: Optional[str] = "float16"
    device: Optional[str] = None


class Qwen2VLM(BaseVLM):
    """adapter for Qwen2-VL Instruct models from HuggingFace"""

    def __init__(self, cfg: Optional[Qwen2VLMConfig] = None):
        self.cfg = cfg or Qwen2VLMConfig()
        self.name = f"qwen2-vl({self.cfg.repo_id})"
        # self._device = self.cfg.device or _pick_device()
        self._device = "cuda"
        self._load()

    def _load(self) -> None:
        import torch
        from transformers import AutoProcessor, AutoModelForVision2Seq

        if self.cfg.dtype is not None:
            if self.cfg.dtype == "float16" and self._device == "cpu":
                torch_dtype = torch.float32
            else:
                torch_dtype = getattr(torch, self.cfg.dtype)
        else:
            if self._device == "cuda":
                torch_dtype = torch.float16
            else:
                torch_dtype = torch.float32
        

        # load model and processor
        self.processor = AutoProcessor.from_pretrained(self.cfg.repo_id, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            self.cfg.repo_id,
            dtype=torch_dtype,
            device_map="auto" if self._device == "cuda" else None,
            trust_remote_code=True,
        )
        if self._device == "cpu":
            self.model.to("cpu")
        

    def infer(self, image: str | np.array, query: str) -> Dict[str, Any]:
        from PIL import Image
        import torch

        if isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        elif isinstance(image, str):
            image = Image.open(image)
        else:
            raise ValueError("image must be a file path or a numpy array")

        
        # Qwen2-VL uses a chat template with mixed image and text inputs
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": query}
                ],
            }
        ]

        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt")
        if self._device == "cuda":
            inputs = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k,v in inputs.items()}
        
        with torch.no_grad():
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=False,
            )

            # some models append input tokens; keep only newly generated
            if gen_ids.shape[1] > inputs["input_ids"].shape[1]:
                gen_only = gen_ids[:, inputs["input_ids"].shape[1]:]
            else:
                gen_only = gen_ids
            
            text = self.processor.batch_decode(gen_only, skip_special_tokens=True)[0].strip()

            return {
                "answer": text,
                "raw": {
                    "model": self.name,
                    "repo": self.cfg.repo_id,
                    "device": self._device,
                },
            }


# --------------------------------
# Qwen3-VL adapter (HuggingFace)
# --------------------------------

@dataclass
class Qwen3VLMConfig:
    repo_id: str = "Qwen/Qwen3-VL-2B-Instruct"
    max_new_tokens: int = 300
    dtype: Optional[str] = "float16"
    device: Optional[str] = None


class Qwen3VLM(BaseVLM):
    """adapter for Qwen3-VL Instruct models from HuggingFace"""

    def __init__(self, cfg: Optional[Qwen3VLMConfig] = None):
        self.cfg = cfg or Qwen3VLMConfig()
        self.name = f"qwen3-vl({self.cfg.repo_id})"
        self._device = self.cfg.device or _pick_device()
        self._load()

    def _load(self) -> None:
        import torch
        from transformers import AutoProcessor, AutoModelForVision2Seq

        # pick dtype
        if self.cfg.dtype is not None:
            if self.cfg.dtype == "float16" and self._device == "cpu":
                torch_dtype = torch.float32
            else:
                torch_dtype = getattr(torch, self.cfg.dtype)
        else:
            torch_dtype = torch.float16 if self._device == "cuda" else torch.float32

        # load processor + model
        self.processor = AutoProcessor.from_pretrained(
            self.cfg.repo_id,
            trust_remote_code=True,
        )

        self.model = AutoModelForVision2Seq.from_pretrained(
            self.cfg.repo_id,
            torch_dtype=torch_dtype,
            device_map="auto" if self._device == "cuda" else None,
            trust_remote_code=True,
        )

        if self._device == "cpu":
            self.model.to("cpu")

        self.model.eval()

    def infer(self, image: str | np.ndarray, query: str) -> Dict[str, Any]:
        from PIL import Image
        import torch

        # load image
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        elif isinstance(image, str):
            image = Image.open(image).convert("RGB")
        else:
            raise ValueError("image must be a file path or a numpy array")

        # Qwen3-VL chat format
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": query},
                ],
            }
        ]

        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.processor(
            text=[prompt],
            images=[image],
            return_tensors="pt",
        )

        if self._device == "cuda":
            inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        with torch.no_grad():
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=False,
            )

            # keep only generated tokens
            input_len = inputs["input_ids"].shape[1]
            gen_only = gen_ids[:, input_len:]

            text = self.processor.batch_decode(
                gen_only,
                skip_special_tokens=True,
            )[0].strip()

        return {
            "answer": text,
            "raw": {
                "model": self.name,
                "repo": self.cfg.repo_id,
                "device": self._device,
            },
        }

# ------------------------
# Registry / Loader
# ------------------------

_MODEL_REGISTRY = {
    "dummy": lambda **_: DummyVLM(),
    "qwen_vl_2b": lambda **kwargs: Qwen2VLM(**kwargs),
    "qwen3_vl_2b": lambda **kwargs: Qwen3VLM(**kwargs),
    # add more models here as needed
}


def available_models() -> Dict[str, str]:
    """return a dict of available model names and their descriptions"""
    return {
        name: cls().__class__.__doc__ or "No description"
        for name, cls in _MODEL_REGISTRY.items()
    }


def load_model(name: str, **kwargs) -> BaseVLM:
    """load a model by name from the registry"""

    if name not in _MODEL_REGISTRY:
        raise ValueError(f"Model '{name}' not found. Available models: {list(_MODEL_REGISTRY.keys())}")
    return _MODEL_REGISTRY[name](**kwargs)



if __name__ == "__main__":
    # model = load_model("dummy")   
    # output = model.infer("path/to/image.jpg", "where is the black leather jacket")
    # print(output)
    import torch
    print(torch.cuda.is_available())
    print(_pick_device())