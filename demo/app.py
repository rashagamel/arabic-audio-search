"""Gradio app: audio / URL / saved transcript → transcript, summary, keywords, search."""
import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import ArabicAudioPipeline, load_transcript  # noqa: E402

logger = logging.getLogger(__name__)
SAMPLE = ROOT / "data_samples" / "masc_transcript.json"
HEADERS = ["#", "Time", "Score", "Passage"]

_pipelines = {}


def get_pipeline(asr_model, language, multilingual, neural):
    """Cache by settings so models are not reloaded on every click."""
    key = (asr_model, language, multilingual, neural)
    if key not in _pipelines:
        _pipelines[key] = ArabicAudioPipeline(
            asr_model, None if language == "auto" else language, str(ROOT / "outputs"),
            neural_search=neural, multilingual=multilingual)
    return _pipelines[key]


def _view(result, engine):
    keywords = [[k["keyword"], round(k["start_time"], 1), k["match_type"]] for k in result.keywords]
    info = (f"{result.duration / 60:.1f} min · language: {result.language} · "
            f"{len(result.segments)} segments")
    return result.timestamped_transcript, result.summary, keywords, info, engine


def process(audio, url, asr_model, language, multilingual, neural):
    source = (url or "").strip() or audio
    if not source:
        return "", "", [], "Upload a file or paste a URL first.", None
    try:
        pipe = get_pipeline(asr_model, language, multilingual, neural)
        result = pipe.process(source)
        return _view(result, pipe.engine)
    except Exception as e:
        logger.exception("Processing failed")
        return "", "", [], f"Error: {e}", None


def load_sample():
    pipe = ArabicAudioPipeline(output_dir=str(ROOT / "outputs"))
    return _view(*pipe.analyze(load_transcript(SAMPLE), "masc_sample.wav"))


def search(engine, query, top_k):
    if engine is None:
        return [["", "", "", "Process audio or load the sample first."]]
    hits = ArabicAudioPipeline.search(engine, query or "", int(top_k))
    if not hits:
        return [["", "", "", "No matching passage found."]]
    return [[h["rank"], h["time"], h["score"], h["text"]] for h in hits]


def build_ui():
    import gradio as gr

    with gr.Blocks(title="Arabic Audio Search") as demo:
        gr.Markdown("# 🎙️ Arabic Audio Understanding & Search\n"
                    "Speech → transcript → summary → keywords → timestamped search")
        engine = gr.State(None)
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(type="filepath", label="Audio file")
                url = gr.Textbox(label="or YouTube URL")
                with gr.Row():
                    model = gr.Dropdown(["large-v3-turbo", "large-v3", "medium", "small"],
                                        value="large-v3-turbo", label="Whisper model")
                    language = gr.Dropdown(["auto", "ar", "en"], value="auto", label="Language")
                multilingual = gr.Checkbox(label="Arabic/English code-switching")
                neural = gr.Checkbox(label="Neural search (downloads an embedding model)")
                run = gr.Button("Transcribe", variant="primary")
                sample = gr.Button("Load sample transcript (no model needed)")
            with gr.Column():
                info = gr.Markdown()
                summary = gr.Textbox(label="Summary", lines=6, rtl=True)
                keywords = gr.Dataframe(headers=["Keyword", "Second", "Match"], label="Keywords")
        transcript = gr.Textbox(label="Transcript", lines=12, max_lines=20, rtl=True)
        with gr.Row():
            query = gr.Textbox(label="Search inside the recording", rtl=True, scale=4)
            top_k = gr.Slider(1, 10, value=5, step=1, label="Results")
        hits = gr.Dataframe(headers=HEADERS, wrap=True, label="Matches")

        outputs = [transcript, summary, keywords, info, engine]
        run.click(process, [audio, url, model, language, multilingual, neural], outputs)
        sample.click(load_sample, None, outputs)
        query.submit(search, [engine, query, top_k], hits)
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_ui().launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
