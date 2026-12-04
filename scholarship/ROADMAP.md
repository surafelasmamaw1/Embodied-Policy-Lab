# Robotics Scholarship Journey Roadmap

This directory tracks my personal robotics & embodied AI learning journey, code experiments, and architectural notes built on top of LeRobot.

## Study Phases

1. **Foundations & Kinematics**
   - Control loop timing (`precise_sleep`, `rate_limit_sleep`)
   - Joint-space interpolation & 3D rotations (`scholarship/labs/kinematics_lab.py`)
2. **Data & Hardware Abstraction**
   - `Robot` interface (`connect`, `get_observation`, `send_action`, `disconnect`)
   - `LeRobotDataset` Parquet + video storage format
3. **Imitation Learning Policies**
   - Action Chunking with Transformers (ACT)
   - Diffusion Policy & Vision-Language-Action (VLA) models
   - Trajectory evaluation metrics (`scholarship/labs/trajectory_metrics.py`)
4. **Reinforcement Learning & Real-World Deployment**
   - HIL-SERL & online policy refinement
   - Sim-to-real transfer and safety guardrails

## Quick Links

- [Imitation Learning Policy Notes](./notes/imitation_learning_policies.md)
- [Dataset & Control Loop Architecture Notes](./notes/dataset_and_control_architecture.md)
- [Experiment Log](./EXPERIMENTS.md)
