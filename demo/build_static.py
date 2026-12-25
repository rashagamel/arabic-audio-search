"""Build the static demo in docs/ (served by GitHub Pages) from the saved transcript."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.run_benchmark import evaluate_search  # noqa: E402
from src.pipeline import MIN_SCORE, ArabicAudioPipeline, load_transcript  # noqa: E402
from src.search.semantic_search import STOPWORDS  # noqa: E402

SAMPLES = ROOT / "data_samples"
DOCS = ROOT / "docs"


def peaks(path, bins=600):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "8000",
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    chunks = np.array_split(np.abs(np.frombuffer(raw, dtype=np.int16).astype(float)), bins)
    values = np.array([np.sqrt(np.mean(c ** 2)) for c in chunks])
    return [round(float(v), 3) for v in np.clip(values / np.percentile(values, 98), 0, 1)]


def main():
    result, engine = ArabicAudioPipeline().analyze(
        load_transcript(SAMPLES / "masc_transcript.json"), "masc_sample.wav")
    data = {
        "duration": result.duration, "minScore": MIN_SCORE, "stopwords": sorted(STOPWORDS),
        "segments": [{"start": s["start"], "text": s["text"]} for s in result.segments],
        "chunks": [{"start": c.start_time, "end": c.end_time, "text": c.text} for c in engine.chunks],
        "keywords": result.keywords, "summary": result.summary, "peaks": peaks(DOCS / "sample.mp3"),
        "bench": evaluate_search(SAMPLES / "masc_transcript.json", SAMPLES / "masc_queries.json"),
        "examples": ["عروض مغرية تخفي خسائر", "من هم الفنانون المولودون في هذا اليوم؟",
                     "صديق يساعد على حل الأزمة"],
    }
    body = (ROOT / "demo" / "template.html").read_text(encoding="utf-8").replace(
        "__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    head = ('<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n'
            '<style>body{margin:0}</style>\n')
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(head + body, encoding="utf-8")
    if len(sys.argv) > 1:  # optional body-only copy, for hosts that add their own page skeleton
        Path(sys.argv[1]).write_text(body, encoding="utf-8")


if __name__ == "__main__":
    main()
