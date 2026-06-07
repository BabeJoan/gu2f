# NOMAP_POLICY Requirement Specification

# Project Overview

This project introduces a new object navigation policy named `nomap_policy`.

The new policy is an alternative of the existing `scene_graph_policy` in the current Object Navigation pipeline.

Unlike traditional map-based navigation methods, `nomap_policy` does NOT use:
- metric maps
- SLAM maps
- precise localization
- geometric trajectory planning

Instead, the system is designed as a qualitative, memory-driven, MLLM-centric cognitive navigation framework.

The agent performs navigation using:
- semantic scene understanding
- commonsense reasoning
- space memory
- action history
- dynamic desire switching
- qualitative navigation decisions

The system follows a BOID-inspired architecture:
- Belief
- Obligation
- Intention
- Desire

The navigation process is fully driven by MLLM reasoning and memory updates.
```

---

# 1. System Pipeline

# System Pipeline

The navigation pipeline contains three major stages:

1. Initialization
2. Search
3. Navigation

The agent transitions dynamically between these stages depending on current observations and reasoning results.
```

---

# 2. Initialization Stage

```md id="m7j3bg"
# Initialization Stage

At the beginning of an episode:

- The agent rotates 360 degrees in place.
- RGB observations are analyzed using MLLM.
- Each frame generates a sub-memory.
- Sub-memory is merged into global space memory.

During initialization:
- if the target object becomes visible,
  initialization stops immediately,
  and the system switches directly to Navigation stage.

Initialization ends when:
- full 360° rotation is completed
- AND target object is not detected
```

---

# 3. Search Stage

```md id="uhh5yn"
# Search Stage

The Search stage is responsible for:
- semantic reasoning
- commonsense reasoning
- subgoal generation
- exploration decisions

The agent uses:
- current RGB image
- space memory
- action history
- target object category
- MLLM commonsense knowledge

to determine:
- where the target is likely to exist
- what intermediate goal should be explored next

Examples:
- "bed is unlikely to exist in living room"
- "I should leave the current room"
- "I should search for a doorway or hallway"

The search stage may generate intermediate goals such as:
- doorway
- hallway
- unexplored opening

The search stage outputs:
- next intention
- short-horizon action sequence
- or navigation subgoal
```

---

# 4. Navigation Stage

```md id="mp9jjt"
# Navigation Stage

Navigation stage is activated when:
- target object becomes visible
OR
- an intermediate navigation target is identified

The navigation target may be:
- final target object
- doorway
- hallway
- another semantic subgoal

Navigation is qualitative rather than metric.

The system does NOT perform:
- global path planning
- metric localization
- coordinate-based navigation

Instead, navigation relies on:
- current visual observation
- spatial reasoning from MLLM
- action history
- qualitative directional reasoning

The navigation module outputs:
- short-horizon action sequences

Allowed atomic actions:
- move_forward (0.25m)
- turn_left (30°)
- turn_right (30°)
```

---

# 5. BOID Architecture

```md id="4rph53"
# BOID Architecture

## Belief

Belief contains:
- current RGB image
- depth image
- target object category
- action history
- space memory
- MLLM commonsense knowledge

Belief represents the agent's current understanding of:
- environment semantics
- room type
- previously observed objects
- exploration history

---

## Obligation

Obligation is responsible for safety constraints.

Current obligation:
- obstacle avoidance

Before every move_forward action:
- depth image must be checked
- if obstacle distance < 0.25m,
  the action must be cancelled

Obligation has higher priority than intention execution.

Obstacle checking should NOT rely on MLLM reasoning.
It should be implemented as deterministic hard-coded logic.

---

## Intention

Intention represents the currently selected action plan.

Examples:
- move toward doorway
- enter hallway
- approach target object

Intentions are executed through atomic actions.

The system should use short-horizon planning.
Long open-loop trajectories are NOT allowed.

After every executed action:
- new observation is collected
- belief is updated
- reasoning is re-evaluated

---

## Desire

Desire is dynamic and can change during navigation.

Primary desire:
- find target object
- navigate to within 1 meter of target

Secondary desires:
- find doorway
- leave current room
- explore new room
- search hallway

Desire switching is determined by:
- current room semantics
- target likelihood reasoning
- current observations
```

---

# 6. Memory System

```md id="txu7tp"
# Memory System

The system contains two memory structures:

1. Space Memory
2. Action History

The system does NOT use:
- metric map memory
- SLAM map
- precise geometric localization
- episodic memory graph
```

---

# 7. Space Memory

```md id="9lhrrm"
# Space Memory

Space memory stores semantic understanding of explored spaces.

Structure example:

living_room_1:
    chair: [1,2,4]
    sofa: [3,4]
    door: [6,7]

bedroom_1:
    bed: [18,19]
    drawer: [20]

Transitions:
    living_room_1 -> bedroom_1 : frame16

Each object category stores:
- list of observed frame indices

Space memory is qualitative and semantic.
It does NOT store:
- coordinates
- poses
- metric geometry
```

---

# 8. Sub-Memory Generation

```md id="r6quk5"
# Sub-Memory Generation

For every incoming frame:

MLLM scene understanding generates a sub-memory.

Sub-memory contains:
- inferred room type
- visible object categories
- target visibility
- optional scene description

Example:

{
  "room_type": "living_room",
  "objects": ["chair", "sofa", "door"]
}
```

---

# 9. Memory Merge Logic

```md id="jlwmzh"
# Memory Merge Logic

Memory merging must be implemented using deterministic hard-coded logic.

MLLM should NOT perform memory merge decisions.

Merge rules:

1. Same room type:
- merge object categories
- append new frame indices

2. New object category:
- create new object entry

3. New room discovered:
- create new room memory
- store transition relation

Example:
living_room_1 -> bedroom_1 : frame16

4. Repeated room type:
- compare current observation with representative frame from existing room
- use MLLM similarity reasoning ONLY for room identity checking

If same room:
- merge into existing room

If different room:
- create living_room_2
```

---

# 10. Action History

```md id="0nprvv"
# Action History

Action history stores executed action sequence.

Example:

frame1 -> turn_left
frame2 -> move_forward
frame3 -> move_forward

The system uses action history for:
- qualitative backtracking
- revisiting previous observations
- navigation reasoning

The system does NOT reconstruct metric trajectories.
```

---

# 11. Prompt Architecture

```md id="vhm4gq"
# Prompt Architecture

The system contains four independent MLLM prompts.

Each prompt has a single responsibility.
```

---

# 12. scene_understanding_prompt

```md id="y3xq1t"
# scene_understanding_prompt

Responsibilities:
- infer room type
- identify visible objects
- generate sub-memory

Inputs:
- RGB image
- target category

Outputs:
{
  room_type,
  visible_objects
}
```

---

# 13. visibility_check_prompt 

```md id="h0pm8j"
# visibility_check_prompt

Responsibilities:
- determine whether target object is visible in current image

Inputs:
- RGB image
- target category

Outputs:
{
  target_visible: true/false
}
```

---

# 14. search_prompt 

```md id="i4s5n3"
# search_prompt

Responsibilities:
- semantic reasoning
- commonsense reasoning
- desire generation
- subgoal selection
- exploration planning

Inputs:
- current RGB image
- target category
- space memory
- action history

Outputs:
{
  current_desire,
  reasoning,
  subgoal,
  next_actions
}
```

---

# 15. navigation_prompt

```md id="s5lqif"
# navigation_prompt

Activated when:
- target object is visible
OR
- intermediate navigation target is visible

Responsibilities:
- qualitative spatial reasoning
- short-horizon navigation planning

Inputs:
- RGB image
- target object
- action history

Outputs:
{
  target_direction,
  next_actions
}
```

---

# 16. Replanning Policy

```md id="vhrvwb"
# Replanning Policy

The system operates in closed-loop mode.

After EVERY executed action:
1. capture new observation
2. update belief (visibility check & scene understanding)
3. update space memory
4. re-run reasoning
5. generate next action sequence


```

---

# 17. Failure Handling

```md id="knh8ep"
# Failure Handling

The system must handle:

- target not found
- blocked forward path
- no visible doorway
- repeated room exploration
- ambiguous room identity

If no doorway is detected:
- prefer unexplored open direction
- continue semantic exploration

If target disappears:
- switch back to Search stage
```

---

# 18. Design Constraints

```md id="tjlwmc"
# Design Constraints

The system must NOT use:
- SLAM maps
- occupancy maps
- metric localization
- coordinate-based planning
- geometric trajectory optimization

The navigation behavior should remain:
- qualitative
- semantic
- memory-driven
- MLLM-centric
```


