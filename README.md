# Speech Transcription & Analysis Pipeline
**Internship Assignment | Hindi Speech | March 2026**

---

## Project Structure

```
speech_pipeline/
├── src/
│   ├── pipeline.py        # Part 1 — Transcription pipeline
│   ├── annotator.py       # Part 2 — CLI annotation tool
│   ├── simulate_data.py   # Demo data generator (run before analysis)
│   └── trend_analysis.py  # Part 3 — Charts & trend report
├── data/
│   ├── audio/             # Place your .wav / .mp3 clips here
│   ├── transcriptions/    # Auto-generated clip_XX.json files
│   ├── annotations/       # annotations.json + annotations.csv
│   └── plots/             # word_count_trend.png, new_words_per_week.png
├── requirements.txt
└── writeup.docx           # Part 4 write-up
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2a. With real audio clips — transcribe them
python src/pipeline.py --audio-dir data/audio --backend whisper --model small --language hi

# 2b. Without real audio — generate demo data
python src/simulate_data.py

# 3. Run annotation review (CLI)
python src/annotator.py --reviewer YourName

# 4. Generate trend charts
python src/trend_analysis.py
```

---

## Swapping Models (Part 1 requirement)

Open `src/pipeline.py` and change **only** these 2 lines:

```python
# Whisper (default)
MODEL_BACKEND = "whisper"
MODEL_NAME    = "small"

# Switch to IndicWav2Vec2
MODEL_BACKEND = "wav2vec2"
MODEL_NAME    = "ai4bharat/indicwav2vec_v1_hindi"
```

That's it. No other code changes needed.

---

## Screen Recording Checklist

1. Show project folder structure in terminal
2. Run `simulate_data.py` — show 20 JSON files created
3. Run `annotator.py` — show review loop (accept 2, correct 1)
4. Show `annotations.json` and `annotations.csv` output
5. Run `trend_analysis.py` — show terminal report + 3 plots
6. Open `writeup.docx`

---

## Output Files

| File | Description |
|------|-------------|
| `data/transcriptions/clip_XX.json` | Raw transcription per clip |
| `data/annotations/annotations.json` | Model + corrected text + confidence flag |
| `data/annotations/annotations.csv` | Same data in CSV format |
| `data/plots/word_count_trend.png` | Word count across 4 weeks |
| `data/plots/new_words_per_week.png` | New vocabulary per week |
| `data/plots/individual_trends.png` | Per-child combined chart |
| `writeup.docx` | 2-page write-up |
