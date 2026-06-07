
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
(habitat) caoadm@innb02882-linux:~/EnvisionExplore/habitat-lab$ python examples/example_on.py

http://localhost:8001/vis

(habitat) ~/EnvisionExplore/habitat-lab$ python3 examples/example_on_live_viz.py
(habitat) ~/EnvisionExplore/habitat-lab$ python3 examples/live_viz_server.py
http://127.0.0.1:8010/live
'''

# NoMap Ablation Config
Edit `config/nomap_config.json`:

```json
{
  "navigation": {
    "nav_ablation": "baseline"
  },
  "obstacle_avoidance": {
    "depth_gate": "footprint",
    "blocked_forward": "turn_retry"
  }
}
```

`navigation.nav_ablation` options:
- `baseline`
- `waypoint_check`
- `step_check`
- `step_check_no_replan`
- `replan_check`

`obstacle_avoidance.depth_gate` options:
- `front_crop`: old center-bottom crop check
- `full_image`: conservative whole-depth-image minimum check
- `footprint`: approximate agent-footprint corridor check

`obstacle_avoidance.blocked_forward` options:
- `skip`: old behavior; drop unsafe `move_forward` and execute the next queued action
- `turn_retry`: turn toward the deeper side and retry the same `move_forward` on later frames

Optional environment overrides are still supported:
- `NOMAP_CONFIG_FILE=/path/to/nomap_config.json`
- `NOMAP_NAV_ABLATION=waypoint_check`
- `NOMAP_DEPTH_GATE=full_image`
- `NOMAP_BLOCKED_FORWARD=skip`


# LICENSE
TBD

# Citation
