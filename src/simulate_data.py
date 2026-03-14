"""
simulate_data.py
================
Generates realistic Hindi transcription + annotation data for 20 clips
(5 children x 4 weeks) so the pipeline can be demonstrated without real audio.
Run this BEFORE trend_analysis.py when demoing.
"""

import json, csv, random
from pathlib import Path
from datetime import datetime, timedelta

TRANSCRIPTION_DIR = Path("data/transcriptions")
ANNOTATION_DIR    = Path("data/annotations")
TRANSCRIPTION_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)

CHILDREN = ["Aarav", "Priya", "Rohan", "Meera", "Arjun"]

# Week-by-week Hindi sentences per child — vocabulary grows realistically
CHILD_SCRIPTS = {
    "Aarav": [
        "मुझे खाना खाना है आज घर पर",                          # week 1
        "मम्मी मुझे बाहर जाना है खेलने के लिए",                # week 2
        "स्कूल में आज बहुत मजा आया मेरे दोस्त भी थे",          # week 3
        "मैंने आज किताब पढ़ी और चित्र भी बनाया बहुत अच्छा था", # week 4
    ],
    "Priya": [
        "पानी दो मुझे प्यास लगी है",
        "मम्मी पापा मैं बाजार जाऊँगी कल",
        "मेरी गुड़िया कहाँ गई मुझे नहीं मिल रही",
        "आज हमने बगीचे में फूल लगाए बहुत सुंदर लग रहा है",
    ],
    "Rohan": [
        "दूध नहीं पीना मुझे",
        "क्रिकेट खेलना है मुझे अभी",
        "होमवर्क हो गया मेरा अब खेलने जाऊँगा",
        "कल परीक्षा है मैं पढ़ रहा हूँ रात को",
    ],
    "Meera": [
        "नाचना है मुझे संगीत चालू करो",
        "मेरी सहेली आज आएगी घर पर",
        "रंग-बिरंगी पतंग उड़ाई आसमान में",
        "मैंने आज नई कविता सीखी स्कूल में बहुत अच्छी है",
    ],
    "Arjun": [
        "भूख लगी है कुछ खाने को दो",
        "मम्मी कहानी सुनाओ रात को सोने से पहले",
        "आज बारिश हुई और मैं भीग गया मजा आया",
        "मेरा जन्मदिन आने वाला है केक मिलेगा क्या",
    ],
}

# Simulate small model errors for realism
def add_noise(text: str) -> str:
    """Randomly drop a word or swap a character to simulate ASR error."""
    words = text.split()
    if len(words) > 4 and random.random() < 0.35:
        idx = random.randint(0, len(words)-1)
        words.pop(idx)  # dropped word
    return " ".join(words)


def tokenize(text: str) -> list:
    import re
    tokens = re.findall(r"[\w\u0900-\u097F]+", text, re.UNICODE)
    return [t.lower() for t in tokens if t]


records = []
annotations = []
clip_counter = 1
base_date = datetime(2026, 1, 6)   # Week 1 start

for week_idx in range(4):
    week_date = base_date + timedelta(weeks=week_idx)
    for child in CHILDREN:
        script    = CHILD_SCRIPTS[child][week_idx]
        model_out = add_noise(script)           # noisy model output
        words     = tokenize(model_out)
        unique    = sorted(set(words))

        clip_id  = f"clip_{clip_counter:02d}"
        filename = f"{clip_id}_{child}_week{week_idx+1}.wav"

        # Transcription record
        t = {
            "clip_id":       clip_id,
            "filename":      filename,
            "raw_text":      model_out,
            "word_count":    len(words),
            "unique_words":  unique,
            "model_backend": "whisper",
            "model_name":    "small",
            "language":      "hi",
            # Extra metadata for analysis
            "child":         child,
            "week":          week_idx + 1,
            "recorded_at":   week_date.isoformat(),
        }
        records.append(t)
        out = TRANSCRIPTION_DIR / f"{clip_id}.json"
        out.write_text(json.dumps(t, ensure_ascii=False, indent=2), encoding="utf-8")

        # Annotation record
        corrected        = script                        # reviewer fixes model output
        confidence_match = (corrected == model_out)
        ann = {
            "clip_id":          clip_id,
            "filename":         filename,
            "model_output":     model_out,
            "corrected_text":   corrected,
            "confidence_match": confidence_match,
            "reviewer":         "Ramesh",
            "reviewed_at":      (week_date + timedelta(days=2)).isoformat(),
            "child":            child,
            "week":             week_idx + 1,
        }
        annotations.append(ann)
        clip_counter += 1

# Save annotations
ann_path = ANNOTATION_DIR / "annotations.json"
ann_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")

fields = ["clip_id","filename","model_output","corrected_text",
          "confidence_match","reviewer","reviewed_at","child","week"]
with open(ANNOTATION_DIR / "annotations.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader(); w.writerows(annotations)

print(f"Simulated {len(records)} transcriptions and {len(annotations)} annotations.")
print(f"Files saved in data/transcriptions/ and data/annotations/")