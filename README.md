# Reinforcement Learning-Based Robust Stabilization for Thruster-Driven Capsule Robots under Parameter Uncertainty

This repository is an open-source subset focused on the **TP37_vol** task for Isaac Gym.
It contains only the core task logic and its physics/actuation/domain-randomization modules.

## Overview

This project studies pitch-axis stabilization and target tracking for a thruster-driven capsule robot under model uncertainty.
The key idea is to combine:
- a compact task-specific observation/action design,
- physics-aware actuation and hydrodynamic modeling,
- domain randomization during training for robustness.

The goal is not to release a one-click benchmark package, but to share the core implementation structure and control logic.

## Project Scope

Included:
- `tasks/TP37_vol/` (core task implementation)
- `cfg/task/TP37_vol.yaml` (task config)
- `cfg/train/TP37_volPPO.yaml` (PPO config)

Excluded:
- training logs and checkpoints (`runs/`, `*.pth`, `*.pt`, `*.ckpt`)
- local analysis artifacts (`error/`, `_export/`)
- cache and local-only folders (`__pycache__/`, nested `.git/`, `.claude/`)

## Control Principle (High Level)

- The policy outputs control commands for differential thrust behavior used to regulate pitch dynamics.
- The actuation layer maps policy commands into physically valid thruster inputs with saturation-aware handling.
- The hydrodynamics layer computes fluid-related forces/moments and couples them with rigid-body simulation.
- The task layer evaluates tracking performance and stability through reward/termination logic.
- Domain randomization perturbs environment and actuator conditions to improve policy robustness.

## Training Philosophy (Abstract)

- Learn in simulation with randomized conditions rather than only nominal dynamics.
- Emphasize stable tracking and controllable behavior instead of overfitting to a single trajectory.
- Keep implementation modular so task logic, actuation logic, and randomization logic can be adjusted independently.

This repository intentionally does **not** include full experiment recipes, exhaustive hyperparameter sweeps, or deployment-specific tuning details.

## Directory Layout

```text
.
├── cfg
│   ├── task
│   │   └── TP37_vol.yaml
│   └── train
│       └── TP37_volPPO.yaml
└── tasks
    └── TP37_vol
        ├── TP37_task_vol.py
        ├── zx2_env_vol.py
        ├── actuation/
        │   ├── thrusters.py
        │   └── propulsor_lut.py
        ├── dr/
        │   ├── flow_dr.py
        │   └── com_dr.py
        ├── physics/
        │   └── hydrodynamics.py
        └── __init__.py
```

## Prerequisites

- Ubuntu Linux
- Python environment with Isaac Gym + IsaacGymEnvs dependencies
- GPU with CUDA support (recommended)

This repository is intended to be used alongside an IsaacGymEnvs workspace.

## Core Modules

- `tasks/TP37_vol/TP37_task_vol.py`
Main task definition, observation/reward/termination logic, and sim step orchestration.

- `tasks/TP37_vol/zx2_env_vol.py`
Environment-side glue code connecting task logic and underlying simulation modules.

- `tasks/TP37_vol/actuation/*`
Thruster command mapping and actuator-side processing.

- `tasks/TP37_vol/physics/*`
Hydrodynamic force and moment modeling utilities.

- `tasks/TP37_vol/dr/*`
Domain-randomization components for uncertainty injection.

## Minimal Usage (inside IsaacGymEnvs workspace)

Example entry command:

```bash
python train.py \
  task=TP37_vol \
  train=TP37_volPPO \
  num_envs=<N> \
  headless=True
```

## Reproducibility Notes

- Exact performance depends on simulator version, hardware, random seeds, and training schedule.
- For fair comparison, keep training/evaluation protocol consistent across runs.
- This repository is designed for method understanding and secondary development, not for direct score replication.

## Notes

- This is a cleaned source package for open publication.
- If you reproduce experiments, keep your runtime outputs in local `runs/` and do not commit them.
