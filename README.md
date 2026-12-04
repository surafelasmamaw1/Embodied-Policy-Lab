# Robotics Scholarship Lab

Personal robotics and embodied-AI research workspace for my scholarship journey — exploring real-world robot control, imitation learning policies, dataset pipelines, and reinforcement learning in PyTorch.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/downloads/)

---

## Project Focus

- **Control & Hardware Abstraction:** Unified `Robot` lifecycle (`connect`, `get_observation`, `send_action`, `disconnect`) with deterministic loop timing (`precise_sleep`, `rate_limit_sleep`).
- **Imitation Learning & Policies:** Studying and experimenting with Action Chunking with Transformers (ACT), Diffusion Policy, VQ-BeT, and Vision-Language-Action (VLA) architectures.
- **Datasets & Evaluation:** Working with Parquet + MP4 robotics trajectories and evaluating rollouts with custom trajectory metrics.
- **Custom Utilities & Study Labs:** Pure-Python kinematics labs, rollout evaluators, connection retry decorators, and structured study notes.

---

## Repository Structure

```text
robotics-scholarship-lab/
├── src/lerobot/                # Core robotics, dataset, policy, and utility modules
│   └── utils/                  # Timing, error handling, IO, language, and process helpers
├── scholarship/                # Personal study roadmap, labs, notes, and experiment log
│   ├── ROADMAP.md              # Study plan and module index
│   ├── EXPERIMENTS.md          # Experiment tracking log
│   ├── labs/                   # Kinematics & trajectory evaluation labs
│   └── notes/                  # Architecture notes (ACT, Diffusion, datasets, control)
├── tests/                      # Unit tests (including custom utils & scholarship lab tests)
├── examples/                   # Example scripts and tutorials
└── docs/                       # Reference documentation
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -e .
# Optional extras as needed:
# pip install -e ".[dataset]"
# pip install -e ".[training]"
```

### 2. Run Custom Utility & Lab Tests

```bash
python tests/utils/test_errors_and_decorators.py
python tests/utils/test_robot_utils_timing.py
python tests/utils/test_io_utils_helpers.py
python tests/utils/test_language_helpers.py
python tests/utils/test_process_summary.py
python tests/scholarship/test_kinematics_lab.py
python tests/scholarship/test_trajectory_metrics.py
```

### 3. Example Control Loop Pattern

```python
import time
from lerobot.utils.robot_utils import rate_limit_sleep

# Inside a 30 Hz robot control loop:
loop_start = time.perf_counter()
obs = robot.get_observation()
action = policy.select_action(obs)
robot.send_action(action)
rate_limit_sleep(loop_start, target_fps=30.0)
```

---

## Study Notes & Labs

- **[Study Roadmap](./scholarship/ROADMAP.md)** — Phased learning plan from kinematics to real-world deployment.
- **[Imitation Learning Notes](./scholarship/notes/imitation_learning_policies.md)** — ACT and Diffusion Policy architecture breakdown.
- **[Dataset & Control Architecture](./scholarship/notes/dataset_and_control_architecture.md)** — Robot lifecycle and Parquet/MP4 dataset structure.
- **[Kinematics Lab](./scholarship/labs/kinematics_lab.py)** — 2D/3D rotation matrices, ZYX Euler conversions, and joint interpolation.
- **[Trajectory Metrics](./scholarship/labs/trajectory_metrics.py)** — Action MSE/MAE, smoothness, and rollout success-rate helpers.
- **[Experiment Log](./scholarship/EXPERIMENTS.md)** — Personal log of runs and milestones.

---

## License & Attribution

Maintained by **Surafel Asmamaw** as a personal robotics scholarship repository.  
Built upon the open-source [LeRobot](https://github.com/huggingface/lerobot) codebase under the [Apache 2.0 License](./LICENSE).
