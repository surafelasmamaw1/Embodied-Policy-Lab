# Embodied Policy Lab (በአማርኛ)

[English README](./README.md) · [የሮቦቲክስ መዝገበ ቃላት](./scholarship/notes/amharic_robotics_glossary.md)

ይህ ማከማቻ (repository) በ **PyTorch** እና በ **LeRobot** መሠረት ላይ የተገነባ የሮቦቲክስ ቁጥጥር፣ የማስመሰል ትምህርት (Imitation Learning) እና የሁለት-ቋንቋ (አማርኛ–እንግሊዝኛ) የሮቦት ትዕዛዝ ማቀነባበሪያ የምርምር ፕሮጀክት ነው።

## ዋና ዋና ክፍሎች

- **የአማርኛ የሮቦቲክስ ትዕዛዝ ትንተና (`src/lerobot/utils/amharic_nlp.py`):** የግዕዝ/አማርኛ ፊደላትን መለየት፣ የግዕዝ ቁጥሮችን (`፩`–`፼`) ወደ ኢንቲጀር መቀየር፣ እና የአማርኛ የሮቦት ትዕዛዞችን (`አንሳ`, `ግፋ`, `አስቀምጥ`, `አቁም`) ወደ መደበኛ የእንግሊዝኛ ትዕዛዝ መተርጎም።
- **የሁለት-ቋንቋ መልዕክት ፍተሻ (`src/lerobot/utils/language.py`):** የVLA መልዕክቶችን በአማርኛ (`am`)፣ በእንግሊዝኛ (`en`) ወይም በተቀላቀለ (`mixed`) መለየት።
- **የPushT ጥናት (`study/`):** የACT (`chunk_size=10` ከ `50` ጋር) እና Diffusion Policy ንጽጽር በ `PushT-v0` ላይ፣ እንዲሁም የሁለት-ቋንቋ የትዕዛዝ መለኪያ (`study/bilingual_eval.py`)።
- **ደህንነትና ኪነማቲክስ (`src/lerobot/utils/` እና `scholarship/labs/`):** የመገጣጠሚያ ገደብ (`ActionSafetyLimiter`)፣ የጊዜ ቆጣሪ (`ActionWatchdog`)፣ EMA/Median ማጣሪያዎች፣ እና የ2-link FK/IK።

## ፈተናዎችን (Tests) ለማስኬድ

```bash
python tests/utils/test_amharic_nlp.py
python study/bilingual_eval.py
```
