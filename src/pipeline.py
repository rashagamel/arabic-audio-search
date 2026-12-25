"""End-to-end pipeline: audio or URL → transcript → summary → keywords → search."""
import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.asr.whisper_asr import ASRResult, TranscriptSegment, WhisperASR, format_time  # noqa: E402
from src.optional.keyword_spotter import KeywordSpotter  # noqa: E402
from src.search.semantic_search import ArabicEmbedder, SemanticSearchEngine  # noqa: E402
from src.summarization.summarizer import ArabicSummarizer  # noqa: E402
from src.utils.audio_utils import download_youtube_audio, is_youtube_url, validate_audio_file  # noqa: E402

logger = logging.getLogger(__name__)

# Below this score a lexical match is treated as "not found"
MIN_SCORE = 0.08


@dataclass
class PipelineResult:
    audio_source: str
    audio_file: str
    transcript: str = ""
    timestamped_transcript: str = ""
    segments: List[Dict] = field(default_factory=list)
    language: str = "ar"
    duration: float = 0.0
    summary: str = ""
    summary_method: str = ""
    keywords: List[Dict] = field(default_factory=list)
    query: Optional[str] = None
    search_results: List[Dict] = field(default_factory=list)
    asr_time: float = 0.0
    total_time: float = 0.0

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def save_transcript(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            f"TRANSCRIPT\n{self.timestamped_transcript or self.transcript}\n\nSUMMARY\n{self.summary}\n",
            encoding="utf-8")


def load_transcript(path) -> ASRResult:
    """Rebuild an ASR result from a saved JSON file (no model needed)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    segments = [TranscriptSegment(s["start"], s["end"], s["text"], s.get("language", "ar"))
                for s in d["segments"]]
    text = " ".join(s.text for s in segments)
    return ASRResult(text, segments, d.get("language", "ar"), {}, d.get("duration", 0.0),
                     d.get("asr_time", 0.0), "saved", len(text.split()))


class ArabicAudioPipeline:
    def __init__(self, asr_model="large-v3-turbo", language=None, output_dir="outputs", device=None,
                 neural_search=False, abstractive=False, multilingual=False, asr=None):
        self.asr = asr or WhisperASR(asr_model, device=device, language=language,
                                     multilingual=multilingual)
        self.summarizer = ArabicSummarizer(abstractive=abstractive, device=device)
        self.embedder = ArabicEmbedder(device=device) if neural_search else None
        self.spotter = KeywordSpotter()
        self.output_dir = Path(output_dir)
        self.engine = None  # search index of the last processed recording

    def analyze(self, asr_result: ASRResult, source: str):
        """Everything after speech-to-text. Returns (result, search engine)."""
        t0 = time.time()
        summary = self.summarizer.summarize(asr_result.full_text)
        segments = [s.to_dict() for s in asr_result.segments]
        engine = SemanticSearchEngine(self.embedder)
        engine.index_transcript(asr_result, audio_file=source)
        result = PipelineResult(
            audio_source=source, audio_file=source, transcript=asr_result.full_text,
            timestamped_transcript=asr_result.get_text_with_timestamps(), segments=segments,
            language=asr_result.language, duration=asr_result.duration,
            summary=summary.summary, summary_method=summary.method,
            keywords=[m.to_dict() for m in self.spotter.spot(segments, methods=["exact"])],
            asr_time=asr_result.inference_time,
            total_time=round(asr_result.inference_time + time.time() - t0, 2))
        return result, engine

    @staticmethod
    def search(engine, query, top_k=5) -> List[Dict]:
        return [{"rank": h.rank, "score": h.score, "time": format_time(h.chunk.start_time),
                 "start": h.chunk.start_time, "end": h.chunk.end_time, "text": h.chunk.text}
                for h in engine.search(query, top_k=top_k, min_score=MIN_SCORE)]

    def process(self, audio_source, query=None, save=True, top_k=5) -> PipelineResult:
        source = str(audio_source).strip()
        if is_youtube_url(source):
            path, meta = download_youtube_audio(source)
            prompt = meta.get("title")
            stem = "".join(c if c.isalnum() else "_" for c in meta.get("title", "video"))[:60]
        else:
            ok, message = validate_audio_file(source)
            if not ok:
                raise ValueError(message)
            path, prompt, stem = source, None, Path(source).stem

        result, engine = self.analyze(self.asr.transcribe(path, initial_prompt=prompt), source)
        self.engine = engine
        if query:
            result.query = query
            result.search_results = self.search(engine, query, top_k)
        if save:
            result.save(self.output_dir / f"{stem}.json")
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--audio", help="audio file or video URL")
    group.add_argument("--transcript", help="saved transcript JSON (skips speech-to-text)")
    p.add_argument("--query")
    p.add_argument("--asr-model", default="large-v3-turbo")
    p.add_argument("--language")
    p.add_argument("--multilingual", action="store_true", help="detect language per segment")
    p.add_argument("--neural-search", action="store_true")
    p.add_argument("--abstractive", action="store_true")
    p.add_argument("--output-dir", default="outputs")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    pipe = ArabicAudioPipeline(a.asr_model, a.language, a.output_dir, neural_search=a.neural_search,
                               abstractive=a.abstractive, multilingual=a.multilingual)
    if a.audio:
        r = pipe.process(a.audio, query=a.query)
    else:
        r, engine = pipe.analyze(load_transcript(a.transcript), a.transcript)
        if a.query:
            r.search_results = pipe.search(engine, a.query)

    print(f"\nSUMMARY ({r.summary_method})\n{r.summary}")
    for h in r.search_results:
        print(f"\n#{h['rank']} [{h['time']}] score={h['score']}\n{h['text']}")
    if a.query and not r.search_results:
        print("\nNo matching passage found.")


if __name__ == "__main__":
    main()
