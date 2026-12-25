"""Speech-to-text with faster-whisper."""
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def format_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    language: str = "ar"
    confidence: float = 1.0
    words: List[Dict] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> Dict:
        return {"start": round(self.start, 2), "end": round(self.end, 2),
                "duration": round(self.duration, 2), "text": self.text,
                "language": self.language, "confidence": round(self.confidence, 4)}


@dataclass
class ASRResult:
    full_text: str
    segments: List[TranscriptSegment]
    language: str
    language_probs: Dict[str, float]
    duration: float
    inference_time: float
    model_name: str
    word_count: int = 0

    @property
    def has_mixed_language(self) -> bool:
        return len({s.language for s in self.segments}) > 1

    def get_text_with_timestamps(self) -> str:
        return "\n".join(f"[{format_time(s.start)} → {format_time(s.end)}] {s.text}"
                         for s in self.segments)


class WhisperASR:
    def __init__(self, model_size: str = "large-v3-turbo", device: Optional[str] = None,
                 language: Optional[str] = None, beam_size: int = 5, vad_filter: bool = True,
                 compute_type: str = "auto", download_root: Optional[str] = None,
                 multilingual: bool = False):
        self.model_size = model_size
        self.device = device or "auto"
        self.language = language
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.compute_type = compute_type
        # None -> the Hugging Face default cache (override with HF_HOME)
        self.download_root = download_root or os.environ.get("WHISPER_CACHE")
        # True -> re-detect the language per segment (Arabic/English code-switching)
        self.multilingual = multilingual
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            logger.info("Loading faster-whisper %s", self.model_size)
            self._model = WhisperModel(self.model_size, device=self.device,
                                       compute_type=self.compute_type,
                                       download_root=self.download_root)

    def transcribe(self, audio_path: str, initial_prompt: Optional[str] = None) -> ASRResult:
        self._load()
        t0 = time.time()
        stream, info = self._model.transcribe(
            str(audio_path), language=self.language, task="transcribe",
            beam_size=self.beam_size, vad_filter=self.vad_filter,
            initial_prompt=initial_prompt, multilingual=self.multilingual,
            condition_on_previous_text=False,  # limits repetition loops on long audio
        )
        segments = [TranscriptSegment(s.start, s.end, s.text.strip(), info.language,
                                      min(1.0, 2.718281828 ** s.avg_logprob))
                    for s in stream if s.text.strip()]
        text = " ".join(s.text for s in segments)
        return ASRResult(text, segments, info.language,
                         {info.language: info.language_probability}, info.duration,
                         round(time.time() - t0, 2), f"faster-whisper-{self.model_size}",
                         len(text.split()))
