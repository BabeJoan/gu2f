
# Guide U 2 Find
A minimal prototype for running visual–spatial reasoning and object navigation using existing vision–language models.

Our project aims to test how existing spatial reasoning models perform in real, interactive conditions.
Using a smartphone’s built-in sensors, the system captures visual input, interprets object relations in the environment, and produces short, language-based navigation cues.
Unlike prior work focused on static benchmarks, this prototype brings spatial reasoning into an on-device, egocentric context. inking perception, reasoning, and user interaction in a single lightweight framework.

# ECCV/IROS 2026 - How hard can this be!

# Installation
TBD

# Model Zoo & Hardware Requirements
This section provides an overview of candidate VLMs considered for our experiments.  
The goal is to understand their **parameter scale, memory footprint, and realistic inference/training requirements**, so we can choose models that balance capability with the available hardware. See [**MODELS.md**](./MODELS.md)

# Testing
'''
(gu2f)~/gu2f$ PYTHONPATH=. uvicorn scripts.vlm_nav_server:app --host 0.0.0.0 --port 8000
(habitat)~/habitat-sim$ python3 src/cli.py --config session_config.yaml
(habitat)~/habitat-sim$ uvicorn viz_server:app --host 0.0.0.0 --port 8001

http://localhost:8001/vis

'''


# LICENSE
TBD

# Citation
