"""
Part 2 — Annotation Layer (CLI)
================================
Reviewer can: listen to clip, see model transcription, confirm or correct it.
Stores both model output + correction with a confidence_match flag.
"""

import json, csv, subprocess, sys
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import List

TRANSCRIPTION_DIR = Path("data/transcriptions")
ANNOTATION_DIR    = Path("data/annotations")
AUDIO_DIR         = Path("data/audio")
ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

ANNOTATION_JSON = ANNOTATION_DIR / "annotations.json"
ANNOTATION_CSV  = ANNOTATION_DIR / "annotations.csv"


@dataclass
class Annotation:
    clip_id:          str
    filename:         str
    model_output:     str
    corrected_text:   str
    confidence_match: bool   # True = reviewer accepted model output unchanged
    reviewer:         str
    reviewed_at:      str


def load_existing() -> List[dict]:
    if ANNOTATION_JSON.exists():
        return json.loads(ANNOTATION_JSON.read_text(encoding="utf-8"))
    return []


def save_all(records: List[dict]):
    ANNOTATION_JSON.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["clip_id","filename","model_output","corrected_text",
              "confidence_match","reviewer","reviewed_at"]
    with open(ANNOTATION_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(records)
    print(f"\n  Saved -> {ANNOTATION_JSON}  |  {ANNOTATION_CSV}")


def try_play(filename: str):
    """Best-effort audio playback."""
    path = AUDIO_DIR / filename
    if not path.exists():
        print(f"  [audio] Not found: {path}"); return
    for player in ["afplay", "aplay", "mpg123"]:
        if subprocess.run(["which", player], capture_output=True).returncode == 0:
            subprocess.run([player, str(path)])
            return
    print("  [audio] No player found (install afplay/aplay/mpg123)")


def load_transcriptions():
    files = sorted(TRANSCRIPTION_DIR.glob("clip_*.json"))
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def review_session(reviewer: str = "reviewer"):
    transcriptions = load_transcriptions()
    if not transcriptions:
        print("No transcriptions found. Run pipeline.py first."); return

    existing    = load_existing()
    done_ids    = {r["clip_id"] for r in existing}
    pending     = [t for t in transcriptions if t["clip_id"] not in done_ids]
    annotations = list(existing)

    print(f"\n{'='*60}")
    print(f"  Speech Annotation Tool")
    print(f"  Reviewer: {reviewer}")
    print(f"  Total clips: {len(transcriptions)}  |  Pending: {len(pending)}")
    print(f"{'='*60}\n")

    for t in pending:
        print(f"\n--- {t['clip_id']} ({t['filename']}) ---")
        print(f"Model output: {t['raw_text']}")
        print(f"Word count  : {t['word_count']}  |  Unique words: {t['word_count']}")

        action = input("\n[P]lay audio / [A]ccept / [C]orrect / [S]kip > ").strip().lower()

        if action == "p":
            try_play(t["filename"])
            action = input("[A]ccept / [C]orrect / [S]kip > ").strip().lower()

        if action == "s":
            print("  Skipped.")
            continue

        if action == "c":
            corrected = input("  Enter corrected text: ").strip()
        else:
            corrected = t["raw_text"]   # accepted as-is

        match = (corrected == t["raw_text"])
        ann = Annotation(
            clip_id          = t["clip_id"],
            filename         = t["filename"],
            model_output     = t["raw_text"],
            corrected_text   = corrected,
            confidence_match = match,
            reviewer         = reviewer,
            reviewed_at      = datetime.now().isoformat(),
        )
        annotations.append(asdict(ann))
        save_all(annotations)
        status = "MATCH" if match else "CORRECTED"
        print(f"  [{status}] saved.")

    print(f"\nSession complete. Total annotated: {len(annotations)}/{len(transcriptions)}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Annotation CLI Tool")
    p.add_argument("--reviewer", default="reviewer", help="Your name")
    args = p.parse_args()
    review_session(reviewer=args.reviewer)