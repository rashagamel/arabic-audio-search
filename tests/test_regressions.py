"""Guards for bugs found in the previous version."""
import pytest

from evaluation.metrics import compute_rouge, compute_wer
from src.asr.whisper_asr import ASRResult, TranscriptSegment
from src.optional.keyword_spotter import KeywordSpotter
from src.pipeline import ArabicAudioPipeline
from src.search.semantic_search import SemanticSearchEngine
from src.summarization.summarizer import ArabicSummarizer


def asr_result(*texts):
    segments = [TranscriptSegment(i * 5.0, i * 5.0 + 5, t) for i, t in enumerate(texts)]
    return ASRResult(" ".join(texts), segments, "ar", {}, len(texts) * 5.0, 0.0, "fake")


def test_metrics_depend_on_input():
    assert compute_wer(["a b c d"], ["a b c d"]).wer == 0
    assert compute_wer(["a b c d"], ["a x c"]).wer == pytest.approx(0.5)
    assert compute_rouge(["a b c"], ["a b c d e f"]).rouge1_f < 1


def test_keyword_is_not_matched_inside_another_word():
    spotter = KeywordSpotter(keywords=["حل"])
    assert not spotter.spot([{"text": "كانت رحلة محلية", "start": 0, "end": 1}])
    assert spotter.spot([{"text": "وجدنا الحل", "start": 0, "end": 1}])


def test_summary_of_unpunctuated_speech_is_shorter():
    text = " ".join(f"كلمة{i}" for i in range(500))
    result = ArabicSummarizer(abstractive=False).summarize(text)
    assert result.output_words < 200


def test_search_finds_the_right_time():
    engine = SemanticSearchEngine()
    engine.index_transcript(asr_result("الجو جميل اليوم.", "موعد الامتحان يوم الخميس.",
                                       "اشترينا سيارة جديدة."), "x.wav", window=1, overlap=0)
    hit = engine.search("متى الامتحان؟")[0]
    assert hit.chunk.start_time == 5.0


class FakeASR:
    def transcribe(self, path, initial_prompt=None):
        return asr_result("أهلا بكم في الاجتماع.", "الميزانية مهمة.")


def test_process_runs_end_to_end(tmp_path):
    wav = tmp_path / "a.wav"
    import numpy as np
    import soundfile as sf
    sf.write(wav, np.zeros(16000, dtype="float32"), 16000)
    pipe = ArabicAudioPipeline(output_dir=tmp_path, asr=FakeASR())
    result = pipe.process(wav, query="الميزانية")
    assert result.search_results and result.keywords
    assert (tmp_path / "a.json").exists()
