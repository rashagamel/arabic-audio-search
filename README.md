# 🎙️ Arabic Audio Understanding & Search

[![tests](https://github.com/rashagamel/arabic-audio-search/actions/workflows/tests.yml/badge.svg)](https://github.com/rashagamel/arabic-audio-search/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)

Find the exact moment something is said in an Arabic recording.

**[▶ Try the live demo](https://rashagamel.github.io/arabic-audio-search/)**

[![Demo screenshot](docs/screenshot.png)](https://rashagamel.github.io/arabic-audio-search/)

## What it does

```mermaid
flowchart LR
    A[Audio file or video URL] --> B[Speech to text<br/>faster-whisper]
    B --> C[Timestamped transcript]
    C --> D[Extractive summary]
    C --> E[Keyword spotting]
    C --> F[Passage search<br/>TF-IDF, optional embeddings]
    F --> G[Answer with a timestamp]
```

- **Transcription** with faster-whisper, with optional per-segment language detection for Arabic/English code-switching
- **Arabic normalization** of diacritics, alef forms, taa marbuta and digits, shared by search, keywords and metrics
- **Search** over character n-grams, so words with different prefixes and suffixes still match. Multilingual embeddings with FAISS are optional
- **Summary** that works on speech with little or no punctuation, with optional abstractive mT5 XL-Sum
- **Evaluation** with WER, CER, ROUGE, Precision@K, Recall@K, MRR and NDCG
- **Three interfaces**: web app (Gradio), command line and a static browser demo

## Quick start

You need Python 3.9 or newer and [FFmpeg](https://ffmpeg.org/download.html).

```bash
git clone https://github.com/rashagamel/arabic-audio-search.git
cd arabic-audio-search
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python demo/app.py              # open http://localhost:7860
```

In the app, **Load sample transcript** works without downloading any model. Transcribing your own audio downloads a Whisper model on first use.

## Command line

```bash
# Search the bundled sample (no model download)
python -m src.pipeline --transcript data_samples/masc_transcript.json --query "عروض مغرية"

# Transcribe and search your own file
python -m src.pipeline --audio lecture.mp3 --query "ما موضوع المحاضرة؟"
```

| Option | Effect |
|--------|--------|
| `--asr-model medium` | Smaller, faster Whisper model (default `large-v3-turbo`) |
| `--language ar` | Skip language detection |
| `--multilingual` | Detect the language of each segment |
| `--neural-search` | Add sentence embeddings to search |
| `--abstractive` | Summarize with mT5 |

The last two need `pip install -r requirements-neural.txt`.

## Results

Lexical search on an 8-minute Arabic broadcast with 18 hand-labelled questions:

| Precision@1 | Hit@3 | MRR |
|:-----------:|:-----:|:---:|
| 0.94 | 1.00 | 0.96 |

```bash
python evaluation/run_benchmark.py --search
```

These figures are optimistic: they come from one recording, and the questions often reuse its wording. To measure transcription or summaries, supply your own references:

```bash
python evaluation/run_benchmark.py --wer manifest.jsonl    # {"audio": ..., "reference": ...}
python evaluation/run_benchmark.py --rouge pairs.jsonl     # {"text": ..., "summary": ...}
```

## Project structure

```
├── src/
│   ├── asr/              # Whisper and Wav2Vec2 speech to text
│   ├── search/           # passage search
│   ├── summarization/    # extractive and mT5 summaries
│   ├── optional/         # keywords, diarization, emotion detection
│   ├── utils/            # Arabic normalization, audio handling
│   └── pipeline.py       # end-to-end pipeline and command line
├── evaluation/           # metrics and benchmark runner
├── demo/                 # Gradio app and static demo builder
├── data_samples/         # sample transcript and labelled questions
├── tests/                # pytest suite
└── docs/                 # static demo served by GitHub Pages
```

## Development

```bash
pip install -r requirements-test.txt
pytest
python demo/build_static.py     # rebuild docs/index.html
```

## Limitations

- Lexical search matches wording rather than meaning, and can return weak matches for unrelated questions
- The extractive summary selects passages and does not rewrite them
- Speaker diarization and emotion detection are experimental and not connected to the app

## Author

**Rasha Gamel** · [GitHub](https://github.com/rashagamel)
