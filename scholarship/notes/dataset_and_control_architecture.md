# Dataset & Control Loop Architecture Notes

## 1. Unified Robot Control Loop
Every hardware platform in `src/lerobot/robots/` follows a clean lifecycle:
1. `robot.connect()` — initializes serial/bus/camera connections (guarded by `@check_if_already_connected`).
2. `obs = robot.get_observation()` — captures joint states and camera frames (guarded by `@check_if_not_connected`).
3. `action = policy.select_action(obs)` — produces target joint or end-effector commands.
4. `robot.send_action(action)` — dispatches commands to actuators.
5. `rate_limit_sleep(loop_start, target_fps)` — maintains deterministic loop frequency (e.g., 30 Hz).
6. `robot.disconnect()` — safely releases hardware resources.

## 2. LeRobotDataset Storage Format
- **Tabular State & Actions:** Stored in Apache Parquet for fast random-access slicing and streaming.
- **Visual Observations:** Encoded as MP4 video streams or image frames, indexed by episode and timestamp.
- **Metadata:** Stored as JSON files describing feature schemas, FPS, and episode boundaries (`src/lerobot/datasets/`).
