# LLM Studio

A single-file, local app for training, chatting with, and merging small language models.
It runs in your browser, keeps everything in one folder, and is built to work on CPU-only
machines such as a Chromebook (Linux / Crostini).

```
llm-studio/
├── app.py            the whole application (UI + training + chat)
├── requirements.txt
├── README.md
└── workspace/        created on first run
    ├── datasets/     files you drag in
    ├── models/       one folder per trained model (LoRA adapter + meta.json)
    └── hf-cache/     downloaded base models, reused offline
```

## What it does

- **Drag & drop training data** — `.txt`, `.md`, `.jsonl`, `.json`, `.csv`, or paste text directly.
- **Models list** — every trained model with its base, steps, size and creation date.
- **Chat per model** — pick any trained model and talk to it, streaming on CPU.
- **Settings per model** — train, retrain (continue training), merge two models, bake to a
  standalone model, rename, or delete.
- **One application** — `python app.py` opens the UI; all state is read from and written to
  `workspace/`, so you can move or back up that folder.

## Start it (Chromebook / Linux)

Enable **Settings → About ChromeOS → Linux development environment**, open the Terminal, then:

```bash
cd ~/llm-studio
./run.sh
```

`run.sh` does the rest on its own:

1. creates its own Python environment in `.venv/` (first run only),
2. downloads the needed libraries (first run only, ~1 GB, needs internet),
3. adds an **LLM Studio** icon to your apps menu,
4. starts the app and opens it in Chrome.

After the first run you can just click **LLM Studio** in the ChromeOS launcher — no terminal
needed. Keep the terminal window open while the app is running; closing it stops the app.
The address is <http://127.0.0.1:7860> (the app moves to the next free port if that one is busy).

Everything — datasets, trained models, downloaded base models, and the Python environment —
stays inside this folder. Copy the folder to another machine and it still works.

### Hardware guidance

| Base model | Size on disk | RAM while chatting | Notes |
|---|---|---|---|
| SmolLM2 135M Instruct | ~270 MB | ~1.5 GB | Default; best for 4 GB Chromebooks |
| Qwen2.5 0.5B Instruct | ~1 GB | ~3 GB | Better answers, needs 4 GB+ free |
| TinyLlama 1.1B Chat | ~2.2 GB | ~5 GB | Best quality, only for 8 GB machines |

Only a LoRA adapter (a few MB) is trained, so a run takes minutes instead of hours.
Training still uses RAM roughly equal to the base model, plus a little.

## First run

1. **Data** tab → drop a few text files. Each paragraph becomes one training sample.
2. **Settings** tab → *Train a new model* → keep the 135M base, 1 epoch, 0 max steps
   (0 means "run all epochs"). Press **Train new model**.
3. The activity log shows loss and ETA. The model list refreshes when it finishes.
4. **Chat** tab → pick the model → send a message.

The first training run downloads the base model once (~270 MB) into `workspace/hf-cache`.
After that the app works offline.

## Supported training file formats

| Format | What is used |
|---|---|
| `.txt`, `.md` | Each blank-line-separated paragraph (split at 1200 chars) |
| `.jsonl` | `{"text": ...}` or `{"instruction": ..., "output": ..., "input": ...}` |
| `.json` | A single object or a list of the same shapes |
| `.csv` | A `text` column, or `instruction`/`output` columns |

## Merging models

Two LoRA adapters trained on the **same base model** can be blended:

- **Blend adapters** — interpolates the adapter weights with the slider
  (0 = only A, 0.5 = equal, 1 = only B). Result is a new small adapter.
- **Bake into standalone** — folds a blended adapter into the base weights and saves a
  complete model folder. Larger on disk, but no base model download needed to chat.

Adapters trained on different base models cannot be merged; the app tells you so.

## Command line

```bash
python app.py --workspace /path/to/folder   # use a different data/model folder
python app.py --port 7861 --no-browser      # custom port, no auto-open
python app.py --selftest                    # offline end-to-end test, no downloads
python app.py --share                       # temporary public Gradio link
```

## Notes and limits

- LoRA training on CPU is slow by design on very small machines; 100–300 steps is a
  useful first run. More steps and more text give better results.
- A 135M model fine-tuned on a handful of files will imitate the style and facts it saw,
  but it will not become a general-purpose chatbot.
- The app is single-user and serves only on `127.0.0.1` by default.
- Requires Python 3.10+ (tested with 3.13), `torch` (CPU build), `transformers`, `peft`,
  `safetensors`, `accelerate`, `gradio`.
