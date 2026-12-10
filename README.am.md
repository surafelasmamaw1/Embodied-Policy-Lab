# Embodied Policy Lab (በአማርኛ)

[English README](./README.md) · [የሮቦቲክስ መዝገበ ቃላት](./scholarship/notes/amharic_robotics_glossary.md)

ይህ ማከማቻ (repository) በ **PyTorch** እና በ **LeRobot** መሠረት ላይ የተገነባ የሮቦቲክስ ቁጥጥር፣ የማስመሰል ትምህርት (Imitation Learning) እና የሁለት-ቋንቋ (አማርኛ–እንግሊዝኛ) የሮቦት ትዕዛዝ ማቀነባበሪያ የምርምር ፕሮጀክት ነው።

## ዋና ዋና ክፍሎች

- **የአማርኛ የሮቦቲክስ ትዕዛዝ ትንተና (`src/lerobot/utils/amharic_nlp.py`):** የግዕዝ/አማርኛ ፊደላትን መለየት፣ የግዕዝ ቁጥሮችን (`፩`–`፼`) ወደ ኢንቲጀር መቀየር፣ እና የተዋሃዱ የአማርኛ ትዕዛዞችን (`parse_amharic_action_plan`) ወደ ተዋቀረ የሮቦት እርምጃ ዝርዝር መተርጎም።
- **የሁለት-ቋንቋ መልዕክት ፍተሻ (`src/lerobot/utils/language.py`):** የVLA መልዕክቶችን በአማርኛ (`am`)፣ በእንግሊዝኛ (`en`) ወይም በተቀላቀለ (`mixed`) መለየት።
- **የPushT ጥናት (`study/`):** የACT (`chunk_size=10` ከ `50` ጋር) እና Diffusion Policy ንጽጽር በ `PushT-v0` ላይ፣ `ExperimentRegistry`፣ እና የሁለት-ቋንቋ የትዕዛዝ መለኪያ (`study/bilingual_eval.py`)።
- **ደህንነት፣ ቁጥጥር እና ኪነማቲክስ (`src/lerobot/utils/` እና `scholarship/labs/`):** `PIDController`፣ `KalmanFilter1D`፣ `ActionSafetyLimiter`፣ `VelocityAccelerationLimiter`፣ `ActionWatchdog`፣ `ControlLoopBudgetMonitor`፣ `Quaternion`/SLERP፣ 3-link FK/Jacobian፣ የ2-link FK/IK፣ እና DTW።

## ፈተናዎችን (Tests) ለማስኬድ

```bash
python scripts/run_unit_tests.py
```

