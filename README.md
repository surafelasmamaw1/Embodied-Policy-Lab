# Embodied Policy Lab

Personal robotics and embodied-AI workspace — exploring real-world robot control, imitation learning policies, Vision-Language-Action (VLA) models, dataset pipelines, and reinforcement learning in PyTorch.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/downloads/)
[![Amharic README](https://img.shields.io/badge/README-%E1%8A%A0%E1%88%9B%E1%88%AD%E1%8A%9B%20(Amharic)-078930.svg)](./README.am.md)

---

## Project Focus

- **Control & Hardware Abstraction:** Unified `Robot` lifecycle (`connect`, `get_observation`, `send_action`, `disconnect`) with deterministic loop timing (`precise_sleep`, `rate_limit_sleep`).
- **Imitation Learning & Policies:** Studying and experimenting with Action Chunking with Transformers (ACT), Diffusion Policy, VQ-BeT, and Vision-Language-Action (VLA) architectures.
- **Datasets & Evaluation:** Working with Parquet + MP4 robotics trajectories and evaluating rollouts with custom trajectory metrics.
- **Custom Utilities & Study Labs:** Pure-Python kinematics labs, rollout evaluators, connection retry decorators, and structured study notes.

---

## Repository Structure

```text
embodiedpolicylab/
├── src/lerobot/                # Core robotics, dataset, policy, and utility modules
│   └── utils/                  # Timing, error handling, IO, language, and process helpers
├── scholarship/                # Study roadmap, labs, notes, and experiment log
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
python scripts/run_unit_tests.py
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

## PushT Imitation-Learning Study (`ACT: chunk_size=10 vs 50`)

### Research Question
How does action chunking horizon (`chunk_size = n_action_steps = 10` vs `50`) affect closed-loop task success rate and end-effector trajectory smoothness when training Action Chunking with Transformers (ACT) on the 2D planar pushing task (`PushT-v0`)?

### Method
- **Task & Dataset:** `PushT-v0` (`--env.type=pusht`, `--dataset.repo_id=lerobot/pusht`).
- **Policy:** ACT (`--policy.type=act`) trained for `20,000` steps with `batch_size=16` and `seed=42` (sized to fit a free Google Colab T4 GPU).
- **Controlled Comparison:**
  - `act_pusht_chunk10`: `--policy.chunk_size=10 --policy.n_action_steps=10` ([config](./study/configs/act_pusht_chunk10.json))
  - `act_pusht_chunk50`: `--policy.chunk_size=50 --policy.n_action_steps=50` ([config](./study/configs/act_pusht_chunk50.json))
- **Evaluation:** 20 closed-loop episodes via `lerobot-eval`, scored with [evaluate_rollouts.py](./study/evaluate_rollouts.py) and [trajectory_metrics.py](./scholarship/labs/trajectory_metrics.py).

### Results
> [!NOTE]
> Training and closed-loop simulation rollouts require `torch` and `gym_pusht` (not installed in the local Windows CPU environment). Run the Colab notebook [pusht_act_study.ipynb](./study/pusht_act_study.ipynb) or `python study/run_pusht_study.py` on a GPU machine to populate `study/results/results_table.md`, `study/results/summary.json`, and `study/results/pusht_comparison.png`.

| Condition | Chunk Size | Seed | Episodes | Success Rate | Avg Max Reward | Smoothness (L2 step) | Offline Action MSE | Offline Action MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `act_pusht_chunk10` | 10 | 42 | 20 | *Run on GPU/Colab* | *Pending* | *Pending* | *Pending* | *Pending* |
| `act_pusht_chunk50` | 50 | 42 | 20 | *Run on GPU/Colab* | *Pending* | *Pending* | *Pending* | *Pending* |

### Metric Relevance & Limitations
- **Success Rate & Avg Max Reward:** Directly measure whether the T-block reaches the target pose (`PushT-v0` coverage threshold).
- **Trajectory Smoothness (`trajectory_smoothness`):** Measures mean L2 step-to-step change in 2D pusher actions `(x, y)`, which directly captures whether longer action chunks reduce high-frequency control jitter.
- **Offline `action_mse` / `action_mae`:** Useful for checking training fit on held-out demonstrations, **but** low offline MSE does not guarantee closed-loop PushT success because small compounding errors can push the block into out-of-distribution states (covariate shift).
- **Study Limitations:** Single random seed (`42`), `20,000`-step budget for Colab T4 feasibility, and no temporal ensembling (`temporal_ensemble_coeff=None`).

### How to Reproduce
1. **Google Colab (Recommended — Free T4 GPU):** Open [study/pusht_act_study.ipynb](./study/pusht_act_study.ipynb) and run all cells.
2. **Local GPU Environment (Python 3.10–3.12):**
   ```bash
   pip install -e ".[pusht]" matplotlib
   python study/run_pusht_study.py
   ```
3. **Dry-Run & Unit Tests (No GPU required):**
   ```bash
   python study/run_pusht_study.py --dry-run
   python tests/study/test_pusht_study.py
   ```

### What I Changed from LeRobot
- Added the PushT study harness ([study/run_pusht_study.py](./study/run_pusht_study.py), [study/evaluate_rollouts.py](./study/evaluate_rollouts.py), [study/generate_report.py](./study/generate_report.py), [study/experiment_registry.py](./study/experiment_registry.py), [study/configs/](./study/configs/), [study/pusht_act_study.ipynb](./study/pusht_act_study.ipynb)) supporting ACT (`chunk_size=10`, `50`, temporal ensembling), Diffusion Policy, `--seeds` sweeps, config fingerprinting, CSV/HTML reporting, and multi-seed aggregation.
- Added pure-Python rollout evaluation & kinematics modules ([trajectory_metrics.py](./scholarship/labs/trajectory_metrics.py) with MSE/MAE, smoothness, jerk, dimensionless jerk, DTW distance, chunk consistency, path efficiency, goal convergence; [kinematics_lab.py](./scholarship/labs/kinematics_lab.py) with 2D/3D rotations, `Quaternion`/SLERP, 2-link FK/IK/Jacobian, 3-link FK/Jacobian, cubic Hermite, trapezoidal, and minimum-jerk trajectory planning).
- Enhanced `src/lerobot/utils/` with `PIDController` ([pid_controller.py](./src/lerobot/utils/pid_controller.py)), `ActionSafetyLimiter`, `ActionWatchdog` & `VelocityAccelerationLimiter` ([safety_limiter.py](./src/lerobot/utils/safety_limiter.py)), `ExponentialMovingAverageFilter`/`SlidingWindowFilter`/`MedianFilter`/`KalmanFilter1D` ([signal_filters.py](./src/lerobot/utils/signal_filters.py)), `EpisodeBuffer` ([episode_buffer.py](./src/lerobot/utils/episode_buffer.py)), `TrajectorySchemaValidator` & `EpisodeStatisticsAggregator` ([schema_validator.py](./src/lerobot/utils/schema_validator.py)), Amharic/Ethiopic-numeral NLP & structured action-plan parsing ([amharic_nlp.py](./src/lerobot/utils/amharic_nlp.py)) + bilingual prompt benchmark ([bilingual_eval.py](./study/bilingual_eval.py), [README.am.md](./README.am.md)), `rate_limit_sleep`/`ControlLoopProfiler`/`ControlLoopBudgetMonitor`/`RateLimiter` ([robot_utils.py](./src/lerobot/utils/robot_utils.py)), `DeviceTimeoutError`/`DeviceConfigurationError` ([errors.py](./src/lerobot/utils/errors.py)), `retry_on_connection_error` ([decorators.py](./src/lerobot/utils/decorators.py)), `safe_load_json`/`atomic_write_json`/`append_jsonl` ([io_utils.py](./src/lerobot/utils/io_utils.py)), bilingual semantic message helpers ([language.py](./src/lerobot/utils/language.py)), and `get_system_info_summary`/`format_system_info_markdown` ([process.py](./src/lerobot/utils/process.py)), all verified via [scripts/run_unit_tests.py](./scripts/run_unit_tests.py).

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

Maintained by **Surafel Asmamaw** as a personal embodied-AI and robot learning repository.  
Built upon the open-source [LeRobot](https://github.com/huggingface/lerobot) codebase under the [Apache 2.0 License](./LICENSE).
