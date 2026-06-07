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


from transformers import BitsAndBytesConfig


class BaseVLM:
    """all models expose: infer(image_path_or_paths, query) -> Dict[str, Any]"""
    name : str

    def infer(self, image_path: str | list[str], query: str) -> Dict[str, Any]:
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
        return "cuda" if torch.cuda.is_available() else "cpu"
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
    device: Optional[str] = "cuda"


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
        self.processor = AutoProcessor.from_pretrained(self.cfg.repo_id, trust_remote_code=True, use_fast=False)
        self.model = AutoModelForVision2Seq.from_pretrained(
            self.cfg.repo_id,
            dtype=torch_dtype,
            device_map="cuda",
            trust_remote_code=True,
        )
        if self._device == "cuda":
            self.model.to("cuda")

        print("Model device:", next(self.model.parameters()).device)
        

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
# Qwnen2.5-VL adapter (HuggingFace)
# --------------------------------

@dataclass
class Qwen25VLMConfig:
    repo_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"       # small and easy to run
    max_new_tokens: int = 400
    dtype: Optional[str] = "float16"
    device: Optional[str] = "auto"


class Qwen25VLM(BaseVLM):
    """adapter for Qwen2.5-VL Instruct models from HuggingFace"""

    def __init__(self, cfg: Optional[Qwen25VLMConfig] = None):
        self.cfg = cfg or Qwen25VLMConfig()
        self.name = f"qwen2.5-vl({self.cfg.repo_id})"
        # Ensure device is cuda (or fallback to _pick_device if explicitly set otherwise)
        if self.cfg.device == "auto" or self.cfg.device is None:
            self._device = _pick_device()
        else:
            self._device = self.cfg.device
        self._load()

    def _load(self) -> None:
        import torch
        from transformers import AutoProcessor, AutoModelForVision2Seq
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
        from qwen_vl_utils import process_vision_info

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
        self.processor = AutoProcessor.from_pretrained(self.cfg.repo_id, trust_remote_code=True, use_fast=False)
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16
        )


        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.cfg.repo_id,
            quantization_config=bnb_config,
            #torch_dtype=torch.bfloat16,
            #attn_implementation="flash_attention_2",
            device_map="cuda",
        )
        if self._device == "cuda":
            self.model.to("cuda")

        print("Model device:", next(self.model.parameters()).device)
        print(f"Device set to: {self._device}")
        

    def infer(self, image: str | np.array, query: str) -> Dict[str, Any]:
        from PIL import Image
        import torch

        if isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        elif isinstance(image, str):
            image = Image.open(image)
        else:
            raise ValueError("image must be a file path or a numpy array")

        
        # Qwen2.5-VL uses a chat template with mixed image and text inputs (also videos)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": query}
                ],
            }
        ]

#        messages = [
#            {
#                "role": "user",
#                "content": [
#                    {
#                        "type": "video",
#                        "video": [
#                            "file:///path/to/frame1.jpg",
#                            "file:///path/to/frame2.jpg",
#                            "file:///path/to/frame3.jpg",
#                            "file:///path/to/frame4.jpg",
#                        ],
#                    },
#                    {"type": "text", "text": "Describe this video."},
#                ],
#            }'
#]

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
class Qwen3VLM2BConfig:
    repo_id: str = "Qwen/Qwen3-VL-2B-Instruct" 
    max_new_tokens: int = 200
    dtype: Optional[str] = "float16"
    device: Optional[str] = "cuda"


class Qwen3VLM2B(BaseVLM):
    """adapter for Qwen3-VL Instruct models from HuggingFace"""

    def __init__(self, cfg: Optional[Qwen3VLMConfig] = None):
        self.cfg = cfg or Qwen3VLM2BConfig()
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
            use_fast=False
        )



        self.model = AutoModelForVision2Seq.from_pretrained(
            self.cfg.repo_id,
            dtype=torch_dtype,
            device_map="cuda",  # 自动选择GPU
            trust_remote_code=True,
        )

        if self._device == "cuda":
            self.model.to("cuda")

        self.model.eval()

        print("Model device:", next(self.model.parameters()).device)

    def infer(
        self,
        image: str | np.ndarray | list[str | np.ndarray] | tuple[str | np.ndarray, ...],
        query: str,
    ) -> Dict[str, Any]:
        from PIL import Image
        import torch

        def load_image(img: str | np.ndarray):
            if isinstance(img, np.ndarray):
                return Image.fromarray(img).convert("RGB")
            if isinstance(img, str):
                return Image.open(img).convert("RGB")
            raise ValueError("each image must be a file path or a numpy array")

        # Accept the original single-image call plus a 1- or 2-image list/tuple.
        if isinstance(image, (list, tuple)):
            if not 1 <= len(image) <= 2:
                raise ValueError("Qwen3VLM supports 1 or 2 images per request")
            images = [load_image(img) for img in image]
        else:
            images = [load_image(image)]

        image_content = [{"type": "image", "image": img} for img in images]

        # Qwen3-VL chat format
        messages = [
            {
                "role": "user",
                "content": image_content + [{"type": "text", "text": query}],
            }
        ]

        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.processor(
            text=[prompt],
            images=images,
            padding=True,
            return_tensors="pt",
        )

        if self._device == "cuda":
            inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        with torch.no_grad():
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=False,
                use_cache=True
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
                "image_count": len(images),
            },
        }


@dataclass
class Qwen3VLMConfig:
    repo_id: str = "Qwen/Qwen3-VL-4B-Instruct" 
    max_new_tokens: int = 512
    dtype: Optional[str] = "float16"
    device: Optional[str] = "cuda"


class Qwen3VLM(BaseVLM):
    """adapter for Qwen3-VL Instruct models from HuggingFace"""

    def __init__(self, cfg: Optional[Qwen3VLMConfig] = None):
        self.cfg = cfg or Qwen3VLMConfig()
        self.name = f"qwen3-vl({self.cfg.repo_id})"
        self._device = self.cfg.device or _pick_device()
        self._load()

    def _load(self) -> None:
        import torch
        from transformers import AutoProcessor, AutoModelForVision2Seq, Qwen3VLForConditionalGeneration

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
            use_fast=False
        )

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16
        )

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.cfg.repo_id,
            quantization_config=bnb_config,
            device_map="cuda",  # 自动选择GPU
            trust_remote_code=True,
        )

        self.model.eval()

        print("Model device:", next(self.model.parameters()).device)

    def infer(
        self,
        image: str | np.ndarray | list[str | np.ndarray] | tuple[str | np.ndarray, ...],
        query: str,
    ) -> Dict[str, Any]:
        from PIL import Image
        import torch

        def load_image(img: str | np.ndarray):
            if isinstance(img, np.ndarray):
                return Image.fromarray(img).convert("RGB")
            if isinstance(img, str):
                return Image.open(img).convert("RGB")
            raise ValueError("each image must be a file path or a numpy array")

        # Accept the original single-image call plus a 1- or 2-image list/tuple.
        if isinstance(image, (list, tuple)):
            if not 1 <= len(image) <= 2:
                raise ValueError("Qwen3VLM supports 1 or 2 images per request")
            images = [load_image(img) for img in image]
        else:
            images = [load_image(image)]

        image_content = [{"type": "image", "image": img} for img in images]

        # Qwen3-VL chat format
        messages = [
            {
                "role": "user",
                "content": image_content + [{"type": "text", "text": query}],
            }
        ]

        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.processor(
            text=[prompt],
            images=images, # image.resize((224,224)),
            padding=True,
            return_tensors="pt",
        )

        if self._device == "cuda":
            inputs = inputs.to("cuda")

        with torch.no_grad():
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=False,
                use_cache=True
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
                "image_count": len(images),
            },
        }


# --------------------------------
# SmolVLM adapter (HuggingFace)
# --------------------------------

@dataclass
class SmolVLMConfig:
    repo_id: str = "HuggingFaceTB/SmolVLM-Instruct"
    max_new_tokens: int = 200
    dtype: Optional[str] = "float16"
    device: Optional[str] = "cuda"


class SmolVLM(BaseVLM):
    """adapter for Smol-VL Instruct models from HuggingFace"""

    def __init__(self, cfg: Optional[SmolVLMConfig] = None):
        self.cfg = cfg or SmolVLMConfig()
        self.name = f"smol-vl({self.cfg.repo_id})"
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
            device_map="cuda",
            trust_remote_code=True,
        )

        if self._device == "gpu":
            self.model.to("gpu")

        self.model.eval()

        print("Model device:", next(self.model.parameters()).device)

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

        # Smol-VL chat format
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
    "qwen25_vl_3b": lambda **kwargs: Qwen25VLM(**kwargs),
    "qwen3_vl_2b": lambda **kwargs: Qwen3VLM2B(**kwargs),
    "qwen3_vl_4b": lambda **kwargs: Qwen3VLM(**kwargs),
    "SmolVLM": lambda **kwargs: SmolVLM(**kwargs),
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
