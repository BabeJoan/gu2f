
Raw weights memory ≈ params × bytes_per_param.  
For **2B parameters**:
- **FP4 (0.5 byte effective)** → ~1.0 GB
- **FP8 (1 byte)** → ~2.0 GB   
- **FP16 (2 bytes)** → ~4.0 GB just for weights  

However, **inference VRAM ≠ weights only** — you must also account for:
- The **vision tower/projector** (~0.3–0.6 B extra params → +0.6–1.2 GB FP16-equivalent when quantized/mixed)
- **KV cache / activations** (context-length dependent; typically +1–4 GB)
- **Quantization overheads** (scales, grouping metadata, etc.)

So a realistic **2 B-class VLM** ends up around:

- **FP4 inference:** ≈ 2.5–3 GB (weights + overheads)  
- **FP8 inference:** ≈ 4–5 GB  
- **FP16 inference:** ≈ 7–8 GB  
- **FP32 inference:** ≈ 12–14 GB

This table summarizes candidate vision–language models (VLMs) and their estimated hardware requirements.

- ✅ = Fits locally on 2 × 24 GB RTX 4090 (≈ 48 GB VRAM).
- ⚠️ = Possible with offload / quantization / reduced context.
- ❌ = Not feasible even with heavy quantization.

| Model                         | Params (B) | Inference VRAM (FP4 / FP8 / FP16 / FP32) | Approx. Training VRAM (FP4 / FP8 / FP16 / FP32) |       Fits on 2 × 24 GB 4090?       | Notes                                   |
| :---------------------------- | :--------: | :--------------------------------------: | :---------------------------------------------: | :---------------------------------: | :-------------------------------------- |
| **InternVL3-2B**              |      2     |            ≈ 3 / 5 / 8 / 14 GB           |              ≈ 12 / 18 / 25 / 45 GB             |       ✅ (training + inference)      | Compact baseline for debugging.         |
| **Qwen-VL2.5-3B**             |      3     |            ≈ 4 / 6 / 9 / 16 GB           |              ≈ 18 / 25 / 30 / 55 GB             |       ✅ (training + inference)      | Efficient general-purpose VLM.          |
| **SpaceQwen2.5-VL-3B**        |      3     |            ≈ 4 / 6 / 9 / 16 GB           |              ≈ 18 / 25 / 30 / 55 GB             |       ✅ (training + inference)      | Spatially fine-tuned Qwen variant.      |
| **SpaceThinker-Qwen2.5VL-3B** |      3     |            ≈ 4 / 6 / 9 / 16 GB           |              ≈ 18 / 25 / 30 / 55 GB             |       ✅ (training + inference)      | Geometric-reasoning-oriented.           |
| **SpatialBot-3B**             |      3     |            ≈ 4 / 6 / 9 / 16 GB           |              ≈ 18 / 25 / 30 / 55 GB             |       ✅ (training + inference)      | Depth-aware reasoning; RGB-D alignment. |
| **Gemma-3-4B**                |      4     |           ≈ 5 / 8 / 12 / 20 GB           |              ≈ 22 / 30 / 35 / 65 GB             |       ✅ (training + inference)      | Open, efficient; fast iteration.        |
| **Qwen-VL2.5-7B**             |      7     |           ≈ 8 / 12 / 18 / 32 GB          |             ≈ 35 / 45 / 65 / 120 GB             |          ✅ (inference only)         | Balanced scale vs accuracy.             |
| **LLaVA-1.5-Vicuna-7B**       |      7     |           ≈ 8 / 12 / 18 / 32 GB          |             ≈ 35 / 45 / 60 / 115 GB             |          ✅ (inference only)         | Stable VQA baseline.                    |
| **LLaVA-OneVision-Qwen2-7B**  |      7     |           ≈ 8 / 12 / 18 / 32 GB          |             ≈ 35 / 45 / 65 / 120 GB             |          ✅ (inference only)         | Enhanced perception; robust encoder.    |
| **RoboPoint-Vicuna-7B-LoRA**  |      7     |           ≈ 8 / 12 / 18 / 32 GB          |             ≈ 28 / 35 / 55 / 100 GB             |  ✅ (training + inference via LoRA)  | LoRA-tuned for manipulation.            |
| **InternVL3-8B**              |      8     |           ≈ 9 / 14 / 20 / 36 GB          |             ≈ 40 / 50 / 70 / 130 GB             |          ✅ (inference only)         | High spatial accuracy baseline.         |
| **Gemma-3-12B**               |     12     |          ≈ 13 / 20 / 30 / 55 GB          |             ≈ 55 / 65 / 80 / 150 GB             |  ⚠️ (inference only, with offload)  | Needs quantization/offload.             |
| **SpaceMantis-13B**           |     13     |          ≈ 14 / 22 / 33 / 60 GB          |             ≈ 60 / 75 / 95 / 170 GB             |  ⚠️ (inference only, heavy quant.)  | Spatially specialized.                  |
| **InternVL3-14B**             |     14     |          ≈ 15 / 23 / 35 / 65 GB          |             ≈ 65 / 80 / 110 / 200 GB            | ⚠️ (inference only, offload + FSDP) | Large-scale reasoning; slow locally.    |
| **RoboPoint-Vicuna-13B**      |     13     |          ≈ 14 / 22 / 33 / 60 GB          |             ≈ 60 / 75 / 90 / 165 GB             | ⚠️ (inference only, offload needed) | Robot control; LoRA feasible.           |
| **Gemma-3-27B**               |     27     |          ≈ 26 / 40 / 60 / 110 GB         |            ≈ 110 / 140 / 180 / 320 GB           |            ❌ – too large            | Requires ≥ 4 GPUs or TPU v4-32.         |
| **Qwen-VL2.5-32B**            |     32     |          ≈ 30 / 45 / 70 / 130 GB         |            ≈ 130 / 160 / 230 / 420 GB           |            ❌ – too large            | Server-class multi-GPU only.            |

