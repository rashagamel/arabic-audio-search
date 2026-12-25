"""
Reproducible evaluation on local files.

  python evaluation/run_benchmark.py --search               # bundled labelled queries
  python evaluation/run_benchmark.py --search --neural      # hybrid search (downloads a model)
  python evaluation/run_benchmark.py --wer manifest.jsonl   # lines: {"audio": ..., "reference": ...}
  python evaluation/run_benchmark.py --rouge pairs.jsonl    # lines: {"text": ..., "summary": ...}
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.metrics import compute_rouge, compute_search_metrics, compute_wer  # noqa: E402
from src.pipeline import load_transcript  # noqa: E402
from src.search.semantic_search import ArabicEmbedder, SemanticSearchEngine  # noqa: E402


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_search(transcript, queries, neural=False):
    engine = SemanticSearchEngine(ArabicEmbedder() if neural else None)
    engine.index_transcript(load_transcript(transcript), audio_file=str(transcript))
    retrieved, relevant = [], []
    for q in json.loads(Path(queries).read_text(encoding="utf-8")):
        # relevant passage = overlaps the labelled time span by at least 3 seconds
        rel = [c.chunk_id for c in engine.chunks
               if min(c.end_time, q["end"]) - max(c.start_time, q["start"]) >= 3]
        relevant.append(rel)
        retrieved.append([h.chunk.chunk_id for h in engine.search(q["query"], top_k=5)])
    return {"mode": engine.get_stats()["mode"], "passages": len(engine.chunks),
            **compute_search_metrics(retrieved, relevant).to_dict()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--search", action="store_true")
    p.add_argument("--neural", action="store_true")
    p.add_argument("--wer", metavar="MANIFEST")
    p.add_argument("--rouge", metavar="PAIRS")
    p.add_argument("--asr-model", default="large-v3-turbo")
    p.add_argument("--output", default=str(ROOT / "outputs" / "benchmark.json"))
    a = p.parse_args()
    if not (a.search or a.wer or a.rouge):
        p.error("choose at least one of --search, --wer, --rouge")

    results = {}
    if a.search:
        results["search"] = evaluate_search(ROOT / "data_samples" / "masc_transcript.json",
                                            ROOT / "data_samples" / "masc_queries.json", a.neural)
    if a.wer:
        from src.asr.whisper_asr import WhisperASR
        rows, asr = read_jsonl(a.wer), WhisperASR(a.asr_model, language="ar")
        hyps = [asr.transcribe(r["audio"]).full_text for r in rows]
        results["asr"] = {"model": a.asr_model,
                          **compute_wer([r["reference"] for r in rows], hyps).to_dict()}
    if a.rouge:
        from src.summarization.summarizer import ArabicSummarizer
        rows, s = read_jsonl(a.rouge), ArabicSummarizer()
        hyps = [s.summarize(r["text"]).summary for r in rows]
        results["summarization"] = compute_rouge([r["summary"] for r in rows], hyps).to_dict()

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
