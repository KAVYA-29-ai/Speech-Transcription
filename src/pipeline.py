"""
Part 1 — Transcription Pipeline
================================
Supports Whisper and IndicWav2Vec2 backends.
To swap models → change MODEL_BACKEND and MODEL_NAME below. That's it.
"""

import os, json, re, argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List

# ─── CONFIGURATION (only these 3 lines change when swapping models) ───────────
MODEL_BACKEND = "whisper"           # "whisper"  |  "wav2vec2"
MODEL_NAME    = "small"             # whisper: tiny/base/small/medium/large
                                    # wav2vec2: "ai4bharat/indicwav2vec_v1_hindi"
LANGUAGE      = "hi"                # ISO 639-1  (hi = Hindi)
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR          = Path("data/audio")
TRANSCRIPTION_DIR = Path("data/transcriptions")
TRANSCRIPTION_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class Transcription:
    clip_id:       str
    filename:      str
    raw_text:      str
    word_count:    int
    unique_words:  List[str]
    model_backend: str
    model_name:    str
    language:      str


class WhisperBackend:
    def __init__(self, model_name: str, language: str):
        import whisper
        print(f"[Whisper] Loading model '{model_name}' ...")
        self.model    = whisper.load_model(model_name)
        self.language = language

    def transcribe(self, audio_path: str) -> str:
        result = self.model.transcribe(audio_path, language=self.language)
        return result["text"].strip()


class Wav2Vec2Backend:
    def __init__(self, model_name: str, language: str):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        print(f"[Wav2Vec2] Loading model '{model_name}' ...")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model     = Wav2Vec2ForCTC.from_pretrained(model_name)

    def transcribe(self, audio_path: str) -> str:
        import torch, librosa
        speech, _ = librosa.load(audio_path, sr=16_000)
        inputs    = self.processor(speech, sampling_rate=16_000,
                                   return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        ids = torch.argmax(logits, dim=-1)
        return self.processor.batch_decode(ids)[0].strip()


def load_backend(backend: str, model_name: str, language: str):
    """Factory — swap model by changing MODEL_BACKEND at top of file."""
    if backend == "whisper":
        return WhisperBackend(model_name, language)
    if backend == "wav2vec2":
        return Wav2Vec2Backend(model_name, language)
    raise ValueError(f"Unknown backend '{backend}'")


def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[\w\u0900-\u097F]+", text, re.UNICODE)
    return [t.lower() for t in tokens if t]

def analyse(text: str):
    words = tokenize(text)
    return len(words), sorted(set(words))


def run_pipeline(audio_dir: Path, backend_name: str, model_name: str, language: str):
    backend     = load_backend(backend_name, model_name, language)
    audio_files = sorted(f for f in audio_dir.iterdir()
                         if f.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a"))
    if not audio_files:
        print(f"No audio files found in {audio_dir}"); return []

    results = []
    for i, path in enumerate(audio_files, 1):
        clip_id      = f"clip_{i:02d}"
        print(f"[{i:02d}/{len(audio_files)}] {path.name}")
        raw          = backend.transcribe(str(path))
        wc, uw       = analyse(raw)
        t = Transcription(clip_id=clip_id, filename=path.name, raw_text=raw,
                          word_count=wc, unique_words=uw,
                          model_backend=backend_name, model_name=model_name,
                          language=language)
        results.append(t)
        out = TRANSCRIPTION_DIR / f"{clip_id}.json"
        out.write_text(json.dumps(asdict(t), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"   -> {wc} words | {len(uw)} unique | saved: {out}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Speech Transcription Pipeline")
    p.add_argument("--audio-dir", default=str(DATA_DIR))
    p.add_argument("--backend",   default=MODEL_BACKEND)
    p.add_argument("--model",     default=MODEL_NAME)
    p.add_argument("--language",  default=LANGUAGE)
    args = p.parse_args()
    results = run_pipeline(Path(args.audio_dir), args.backend, args.model, args.language)
    print(f"\nDone - {len(results)} clips transcribed.")