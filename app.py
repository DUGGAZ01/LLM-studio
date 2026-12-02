#!/usr/bin/env python3
"""LLM Studio - a one-file, CPU-first local LLM trainer and chat app.

Everything lives next to this file in ./workspace :

    workspace/datasets/   training text you drop in (.txt .md .jsonl .json .csv)
    workspace/models/     one folder per model you train (LoRA adapter + meta.json)
    workspace/hf-cache/   downloaded base models, reused offline afterwards

Run it:      python app.py            (opens http://127.0.0.1:7860)
Self-test:   python app.py --selftest (no download, no UI; checks the whole pipeline)

Typical Chromebook flow:
    1. run the app, open the browser tab
    2. drag a few text files onto the Data tab
    3. Settings -> Train a new model (smallest base model is selected by default)
    4. Chat tab -> pick the model -> talk to it
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import hashlib
import html
import json
import math
import os
import random
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

try:
    import gradio as gr
except Exception as _exc:  # pragma: no cover - handled in main()
    gr = None
    GRADIO_IMPORT_ERROR = _exc
else:
    GRADIO_IMPORT_ERROR = None


# --------------------------------------------------------------------------- #
# Small base-model catalogue (all run on CPU)
# --------------------------------------------------------------------------- #

BASE_MODELS: dict[str, str] = {
    "SmolLM2 135M Instruct  -  smallest, best for 4 GB Chromebooks": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "Qwen2.5 0.5B Instruct  -  noticeably better answers, needs ~3 GB RAM": "Qwen/Qwen2.5-0.5B-Instruct",
    "TinyLlama 1.1B Chat  -  best quality here, needs ~5 GB RAM": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}
SHORT_BASE = {v: k.split("  -  ")[0] for k, v in BASE_MODELS.items()}

ACCEPTED_SUFFIXES = {".txt", ".md", ".markdown", ".jsonl", ".ndjson", ".json", ".csv"}

APP_DIR = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("LLM_STUDIO_HOME") or (APP_DIR / "workspace")).expanduser().resolve()
DATA_DIR = WORKSPACE / "datasets"
MODELS_DIR = WORKSPACE / "models"
CACHE_DIR = WORKSPACE / "hf-cache"

MODEL_CACHE_LIMIT = 2


def set_workspace(root: str | os.PathLike) -> None:
    global WORKSPACE, DATA_DIR, MODELS_DIR, CACHE_DIR
    WORKSPACE = Path(root).expanduser().resolve()
    DATA_DIR = WORKSPACE / "datasets"
    MODELS_DIR = WORKSPACE / "models"
    CACHE_DIR = WORKSPACE / "hf-cache"
    ensure_workspace()


def ensure_workspace() -> None:
    for folder in (WORKSPACE, DATA_DIR, MODELS_DIR, CACHE_DIR):
        folder.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Tiny helpers
# --------------------------------------------------------------------------- #

def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024 or unit == "GB":
            return f"{num_bytes:.0f} {unit}" if unit == "B" else f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} GB"


def dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def port_available(host: str, port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, port))
        return True
    except OSError:
        return False


def choose_port(host: str, port: int, tries: int = 20) -> int:
    """Return the wanted port, or the next free one if something already uses it."""
    for candidate in range(port, port + tries):
        if port_available(host, candidate):
            return candidate
    return port


def total_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:48] or "model"


def unique_model_id(name: str) -> str:
    base = slugify(name)
    candidate = base
    counter = 2
    while (MODELS_DIR / candidate).exists():
        candidate = f"{base}-{counter}"
        counter += 1
    return candidate


# --------------------------------------------------------------------------- #
# Model registry (workspace/models/<id>/meta.json)
# --------------------------------------------------------------------------- #

def load_meta(model_id: str) -> dict:
    path = MODELS_DIR / model_id / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"Model '{model_id}' does not exist.")
    return json.loads(path.read_text(encoding="utf-8"))


def find_model(model_id: Optional[str]) -> Optional[dict]:
    if not model_id:
        return None
    try:
        return load_meta(model_id)
    except Exception:
        return None


def save_meta(meta: dict) -> None:
    folder = MODELS_DIR / meta["id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def list_models() -> list[dict]:
    ensure_workspace()
    models: list[dict] = []
    for folder in sorted(MODELS_DIR.iterdir()):
        meta_path = folder / "meta.json"
        if not folder.is_dir() or not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        meta.setdefault("id", folder.name)
        meta.setdefault("name", folder.name)
        meta.setdefault("kind", "adapter")
        models.append(meta)
    models.sort(key=lambda m: str(m.get("created", "")), reverse=True)
    return models


def model_choices() -> list[tuple[str, str]]:
    out = []
    for meta in list_models():
        kind = "standalone" if meta.get("kind") == "merged" else "LoRA"
        out.append((f"{meta['name']}  [{kind}]", meta["id"]))
    return out


# --------------------------------------------------------------------------- #
# Training data ingestion
# --------------------------------------------------------------------------- #

def _text_from_record(obj: Any) -> Optional[str]:
    if isinstance(obj, str):
        return obj.strip() or None
    if not isinstance(obj, dict):
        return None
    for key in ("text", "content", "body", "document", "story"):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    instruction = obj.get("instruction") or obj.get("prompt") or obj.get("question")
    output = obj.get("output") or obj.get("response") or obj.get("answer")
    extra = obj.get("input") or obj.get("context")
    if isinstance(instruction, str) and isinstance(output, str) and instruction.strip() and output.strip():
        text = f"### Instruction:\n{instruction.strip()}\n"
        if isinstance(extra, str) and extra.strip():
            text += f"\n### Input:\n{extra.strip()}\n"
        text += f"\n### Response:\n{output.strip()}"
        return text
    return None


def split_paragraphs(raw: str, max_chars: int = 1200) -> list[str]:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []
    chunks: list[str] = []
    for part in re.split(r"\n\s*\n", raw):
        part = part.strip()
        if not part:
            continue
        if len(part) <= max_chars:
            chunks.append(part)
        else:
            for start in range(0, len(part), max_chars):
                piece = part[start:start + max_chars].strip()
                if piece:
                    chunks.append(piece)
    return chunks


def records_from_file(path: Path) -> list[str]:
    """Return a list of plain-text training samples from one file."""
    path = Path(path)
    suffix = path.suffix.lower()
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    if suffix in {".txt", ".md", ".markdown"}:
        return split_paragraphs(raw)
    if suffix in {".jsonl", ".ndjson"}:
        out: list[str] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            text = _text_from_record(obj)
            if text:
                out.append(text)
        return out
    if suffix == ".json":
        try:
            payload = json.loads(raw)
        except Exception:
            return []
        items = payload if isinstance(payload, list) else [payload]
        out = []
        for item in items:
            text = _text_from_record(item)
            if text:
                out.append(text)
        return out
    if suffix == ".csv":
        out = []
        try:
            reader = csv.DictReader(raw.splitlines())
            for row in reader:
                text = _text_from_record({k: v for k, v in row.items() if k})
                if text:
                    out.append(text)
        except Exception:
            return []
        return out
    return []


def dataset_files() -> list[str]:
    ensure_workspace()
    return sorted(p.name for p in DATA_DIR.iterdir() if p.is_file() and p.suffix.lower() in ACCEPTED_SUFFIXES)


def load_texts(files: Iterable[str]) -> list[str]:
    texts: list[str] = []
    for name in files:
        path = Path(name)
        if not path.is_absolute():
            path = DATA_DIR / name
        if not path.exists():
            continue
        texts.extend(records_from_file(path))
    return [t for t in texts if len(t.strip()) >= 8]


def _as_path(item: Any) -> Optional[Path]:
    if item is None:
        return None
    if isinstance(item, (str, os.PathLike)):
        return Path(item)
    for attr in ("path", "name"):
        value = getattr(item, attr, None)
        if isinstance(value, str):
            return Path(value)
    return None


def ingest_uploaded_files(items: Iterable[Any]) -> tuple[list[str], list[str]]:
    """Copy dropped files into workspace/datasets with content-hashed names."""
    added: list[str] = []
    skipped: list[str] = []
    for item in items or []:
        source = _as_path(item)
        if source is None or not source.is_file():
            continue
        if source.suffix.lower() not in ACCEPTED_SUFFIXES:
            skipped.append(f"{source.name} (unsupported type)")
            continue
        data = source.read_bytes()
        digest = hashlib.sha1(data).hexdigest()[:8]
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", source.stem)[:60] or "data"
        target = DATA_DIR / f"{stem}-{digest}{source.suffix.lower()}"
        if target.exists():
            skipped.append(f"{source.name} (already added)")
            continue
        target.write_bytes(data)
        added.append(target.name)
    return added, skipped


def save_pasted_text(text: str, name: str) -> Optional[str]:
    text = (text or "").strip()
    if not text:
        return None
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", name or "pasted").strip("-")[:60] or "pasted"
    target = DATA_DIR / f"{stem}-{digest}.txt"
    target.write_text(text, encoding="utf-8")
    return target.name


# --------------------------------------------------------------------------- #
# Background job state (read by the UI timer)
# --------------------------------------------------------------------------- #

STATE_LOCK = threading.Lock()
STATE: dict[str, Any] = {
    "running": False,
    "title": "",
    "lines": [],
    "progress": 0.0,
    "ok": None,
    "error": "",
    "started": 0.0,
}
JOB_THREAD: Optional[threading.Thread] = None


def _log(message: str, progress: Optional[float] = None) -> None:
    stamp = time.strftime("%H:%M:%S")
    with STATE_LOCK:
        STATE["lines"].append(f"[{stamp}] {message}")
        if len(STATE["lines"]) > 400:
            del STATE["lines"][:-400]
        if progress is not None:
            STATE["progress"] = max(0.0, min(1.0, float(progress)))


def snapshot() -> dict:
    with STATE_LOCK:
        return {
            "running": STATE["running"],
            "title": STATE["title"],
            "lines": list(STATE["lines"]),
            "progress": STATE["progress"],
            "ok": STATE["ok"],
            "error": STATE["error"],
        }


def start_job(title: str, work: Callable[[], None]) -> bool:
    global JOB_THREAD
    with STATE_LOCK:
        if STATE["running"]:
            return False
        STATE.update(running=True, title=title, lines=[], progress=0.0, ok=None, error="", started=time.time())

    def runner() -> None:
        try:
            work()
            with STATE_LOCK:
                STATE.update(running=False, ok=True, progress=1.0)
            _log("Finished.")
        except Exception:
            trace = traceback.format_exc()
            _log("ERROR: " + trace.strip().splitlines()[-1])
            _log(trace)
            with STATE_LOCK:
                STATE.update(running=False, ok=False, error=trace.strip().splitlines()[-1], progress=0.0)

    JOB_THREAD = threading.Thread(target=runner, daemon=True, name="llm-studio-job")
    JOB_THREAD.start()
    return True


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def build_blocks(texts: list[str], tokenizer: Any, seq_len: int) -> list[list[int]]:
    ids: list[int] = []
    eos = tokenizer.eos_token_id
    for text in texts:
        ids.extend(tokenizer(text, add_special_tokens=False).input_ids)
        if eos is not None:
            ids.append(eos)
    blocks = [ids[i:i + seq_len] for i in range(0, max(1, len(ids)), seq_len)]
    return [b for b in blocks if len(b) >= 8]


def _batch_tensors(blocks: list[list[int]], tokenizer: Any) -> tuple[Any, Any, Any]:
    import torch

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0
    width = max(len(b) for b in blocks)
    input_ids = torch.full((len(blocks), width), int(pad_id), dtype=torch.long)
    attention = torch.zeros((len(blocks), width), dtype=torch.long)
    labels = torch.full((len(blocks), width), -100, dtype=torch.long)
    for row, block in enumerate(blocks):
        length = len(block)
        tensor = torch.tensor(block, dtype=torch.long)
        input_ids[row, :length] = tensor
        attention[row, :length] = 1
        labels[row, :length] = tensor
    return input_ids, attention, labels


def train_adapter(
    base_ref: str,
    files: list[str],
    model_name: str,
    epochs: int = 1,
    max_steps: int = 0,
    lr: float = 5e-4,
    seq_len: int = 256,
    batch_size: int = 1,
    lora_r: int = 8,
    lora_alpha: int = 16,
    resume_id: Optional[str] = None,
    seed: int = 42,
    on_log: Callable[[str, Optional[float]], None] = lambda msg, progress=None: print(msg),
) -> dict:
    """Train (or continue training) a LoRA adapter and save it under workspace/models."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ensure_workspace()
    torch.manual_seed(seed)
    try:
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    except Exception:
        pass
    device = "cuda" if torch.cuda.is_available() else "cpu"

    texts = load_texts(files)
    if not texts:
        raise ValueError("No usable training text was found in the selected files.")
    on_log(f"Read {len(texts)} samples ({sum(len(t) for t in texts):,} characters) from {len(files)} file(s).", 0.02)

    on_log(f"Loading tokenizer and base model: {base_ref}", 0.05)
    tokenizer = AutoTokenizer.from_pretrained(base_ref, cache_dir=str(CACHE_DIR))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_ref,
        cache_dir=str(CACHE_DIR),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.config.use_cache = False

    previous: dict = {}
    if resume_id:
        from peft import PeftModel

        previous = load_meta(resume_id)
        model = PeftModel.from_pretrained(model, str(MODELS_DIR / resume_id), is_trainable=True)
        on_log(f"Continuing from '{previous.get('name', resume_id)}' ({previous.get('steps', 0)} steps done).", 0.1)
    else:
        from peft import LoraConfig, get_peft_model

        config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj"],
        )
        model = get_peft_model(model, config)
    model.train()

    blocks = build_blocks(texts, tokenizer, seq_len)
    if not blocks:
        raise ValueError("Training text is too short; add a little more text (at least a few sentences).")
    on_log(f"Tokenised into {len(blocks)} sequence blocks of up to {seq_len} tokens.", 0.12)

    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    on_log(f"Trainable parameters: {trainable:,} (the base model stays frozen).")

    optimizer = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(seed)
    steps_per_epoch = max(1, math.ceil(len(blocks) / max(1, batch_size)))
    target_steps = int(max_steps) if int(max_steps) > 0 else steps_per_epoch * max(1, int(epochs))

    step = 0
    passes = 0
    history: list[dict] = []
    last_loss = None
    started = time.time()
    # When an explicit step budget is set, keep cycling through the data until it is
    # reached; otherwise run the requested number of epochs.
    while step < target_steps:
        if int(max_steps) <= 0 and passes >= max(1, int(epochs)):
            break
        passes += 1
        order = list(range(len(blocks)))
        rng.shuffle(order)
        for index in range(0, len(order), max(1, batch_size)):
            batch_blocks = [blocks[j] for j in order[index:index + max(1, batch_size)]]
            input_ids, attention, labels = _batch_tensors(batch_blocks, tokenizer)
            outputs = model(
                input_ids=input_ids.to(device),
                attention_mask=attention.to(device),
                labels=labels.to(device),
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            step += 1
            value = float(loss.detach().cpu())
            last_loss = value if math.isfinite(value) else last_loss
            history.append({"step": step, "loss": round(value, 5), "ts": now_iso()})
            elapsed = time.time() - started
            eta = (elapsed / step) * max(0, target_steps - step)
            on_log(
                f"pass {passes}  step {step}/{target_steps}  "
                f"loss {value:.4f}  elapsed {elapsed:.0f}s  eta {eta:.0f}s",
                step / target_steps,
            )
            if step >= target_steps:
                break

    model_id = resume_id or unique_model_id(model_name)
    out_dir = MODELS_DIR / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    on_log(f"Saving adapter to {out_dir}", 0.95)
    model.save_pretrained(out_dir)
    try:
        tokenizer.save_pretrained(out_dir)
    except Exception:
        pass

    prior_steps = int(previous.get("steps", 0))
    prior_history = previous.get("history", []) if isinstance(previous.get("history"), list) else []
    meta = {
        "id": model_id,
        "name": model_name or previous.get("name", model_id),
        "kind": "adapter",
        "base_model": base_ref,
        "base_label": SHORT_BASE.get(base_ref, previous.get("base_label", base_ref)),
        "created": previous.get("created", now_iso()),
        "updated": now_iso(),
        "steps": prior_steps + step,
        "last_run_steps": step,
        "epochs": int(epochs),
        "passes": passes,
        "lr": float(lr),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "lora_r": int(previous.get("lora_r", lora_r)) if resume_id else int(lora_r),
        "lora_alpha": int(previous.get("lora_alpha", lora_alpha)) if resume_id else int(lora_alpha),
        "samples": int(previous.get("samples", 0)) + len(texts),
        "chars": int(previous.get("chars", 0)) + sum(len(t) for t in texts),
        "datasets": sorted(set(list(previous.get("datasets", [])) + list(files))),
        "loss": last_loss,
        "history": (prior_history + history)[-800:],
        "parents": previous.get("parents"),
    }
    save_meta(meta)
    on_log(f"Saved '{meta['name']}' -> {model_id}", 1.0)
    return meta


# --------------------------------------------------------------------------- #
# Merge / bake / delete / rename
# --------------------------------------------------------------------------- #

def blend_adapters(
    id_a: str,
    id_b: str,
    mix: float,
    new_name: str,
    on_log: Callable[[str, Optional[float]], None] = lambda msg, progress=None: print(msg),
) -> dict:
    """Linearly blend two LoRA adapters that share the same base model."""
    from safetensors.torch import load_file, save_file

    meta_a = load_meta(id_a)
    meta_b = load_meta(id_b)
    if meta_a.get("kind") != "adapter" or meta_b.get("kind") != "adapter":
        raise ValueError("Only LoRA adapter models can be blended. Bake a standalone model first.")
    if meta_a.get("base_model") != meta_b.get("base_model"):
        raise ValueError(
            "Those two models were trained on different base models "
            f"({meta_a.get('base_model')} vs {meta_b.get('base_model')}), so they cannot be merged."
        )

    dir_a, dir_b = MODELS_DIR / id_a, MODELS_DIR / id_b
    path_a, path_b = dir_a / "adapter_model.safetensors", dir_b / "adapter_model.safetensors"
    if not path_a.exists() or not path_b.exists():
        raise ValueError("Both models need an adapter_model.safetensors file.")

    mix = max(0.0, min(1.0, float(mix)))
    on_log(f"Loading adapters (blend {1 - mix:.2f} / {mix:.2f})...", 0.15)
    weights_a = load_file(str(path_a))
    weights_b = load_file(str(path_b))

    if set(weights_a) != set(weights_b):
        raise ValueError("The two adapters have different layer names and cannot be blended.")

    blended = {}
    for key in sorted(weights_a):
        tensor_a, tensor_b = weights_a[key], weights_b[key]
        if tuple(tensor_a.shape) != tuple(tensor_b.shape):
            raise ValueError(f"Layer '{key}' has different shapes; the adapters are incompatible.")
        blended[key] = (tensor_a.float() * (1.0 - mix) + tensor_b.float() * mix).to(tensor_a.dtype)

    config_a = json.loads((dir_a / "adapter_config.json").read_text(encoding="utf-8"))
    config_b = json.loads((dir_b / "adapter_config.json").read_text(encoding="utf-8"))
    config_a["lora_alpha"] = round(
        (1.0 - mix) * float(config_a.get("lora_alpha", 16))
        + mix * float(config_b.get("lora_alpha", 16)),
        4,
    )

    new_id = unique_model_id(new_name or f"{meta_a['name']} merged {meta_b['name']}")
    out_dir = MODELS_DIR / new_id
    out_dir.mkdir(parents=True, exist_ok=True)
    on_log(f"Writing blended adapter to {out_dir}", 0.75)
    save_file(blended, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    (out_dir / "adapter_config.json").write_text(json.dumps(config_a, indent=2), encoding="utf-8")

    for tokenizer_file in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"):
        source = dir_a / tokenizer_file
        if source.exists():
            shutil.copy2(source, out_dir / tokenizer_file)

    meta = {
        "id": new_id,
        "name": new_name or f"{meta_a['name']} + {meta_b['name']}",
        "kind": "adapter",
        "base_model": meta_a["base_model"],
        "base_label": meta_a.get("base_label", SHORT_BASE.get(meta_a["base_model"], meta_a["base_model"])),
        "created": now_iso(),
        "updated": now_iso(),
        "steps": int(meta_a.get("steps", 0)) + int(meta_b.get("steps", 0)),
        "samples": int(meta_a.get("samples", 0)) + int(meta_b.get("samples", 0)),
        "chars": int(meta_a.get("chars", 0)) + int(meta_b.get("chars", 0)),
        "lora_r": config_a.get("r"),
        "lora_alpha": config_a.get("lora_alpha"),
        "parents": [id_a, id_b],
        "mix": mix,
        "datasets": sorted(set(list(meta_a.get("datasets", [])) + list(meta_b.get("datasets", [])))),
        "loss": None,
        "history": [],
    }
    save_meta(meta)
    on_log(f"Merged into '{meta['name']}' -> {new_id}", 1.0)
    return meta


def bake_model(model_id: str, on_log: Callable[[str, Optional[float]], None] = lambda msg, progress=None: print(msg)) -> dict:
    """Fold an adapter into its base model and save a standalone model folder."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta = load_meta(model_id)
    if meta.get("kind") == "merged":
        raise ValueError("That model is already standalone.")
    base_ref = meta["base_model"]
    folder = MODELS_DIR / model_id

    # Half precision keeps the bake inside the RAM budget of a small Chromebook.
    dtype = torch.float16 if 0 < total_ram_gb() < 6 else torch.float32
    on_log(f"Loading base model {base_ref} ({str(dtype).replace('torch.', '')})...", 0.1)
    tokenizer = AutoTokenizer.from_pretrained(str(folder))
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_ref, cache_dir=str(CACHE_DIR), torch_dtype=dtype, low_cpu_mem_usage=True
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            base_ref, cache_dir=str(CACHE_DIR), torch_dtype=dtype
        )
    on_log("Folding the adapter into the weights...", 0.45)
    model = PeftModel.from_pretrained(model, str(folder))
    merged = model.merge_and_unload()
    merged.eval()

    new_id = unique_model_id(f"{meta['name']} standalone")
    out_dir = MODELS_DIR / new_id
    out_dir.mkdir(parents=True, exist_ok=True)
    on_log(f"Saving standalone model to {out_dir} (this can take a minute)...", 0.7)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

    new_meta = {
        "id": new_id,
        "name": f"{meta['name']} (standalone)",
        "kind": "merged",
        "base_model": base_ref,
        "base_label": meta.get("base_label", base_ref),
        "created": now_iso(),
        "updated": now_iso(),
        "steps": meta.get("steps", 0),
        "samples": meta.get("samples", 0),
        "chars": meta.get("chars", 0),
        "datasets": meta.get("datasets", []),
        "parents": [model_id],
        "baked_from": model_id,
        "loss": meta.get("loss"),
        "history": [],
    }
    save_meta(new_meta)
    on_log(f"Standalone model saved -> {new_id}", 1.0)
    return new_meta


def delete_model(model_id: str) -> None:
    meta = find_model(model_id)
    if meta is None:
        raise FileNotFoundError(f"Model '{model_id}' does not exist.")
    shutil.rmtree(MODELS_DIR / model_id)
    forget_cached_model(model_id)


def rename_model(model_id: str, new_name: str) -> dict:
    new_name = (new_name or "").strip()
    if not new_name:
        raise ValueError("The new name cannot be empty.")
    meta = load_meta(model_id)
    meta["name"] = new_name
    meta["updated"] = now_iso()
    save_meta(meta)
    return meta


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #

_CHAT_CACHE: "OrderedDict[str, tuple[Any, Any, dict]]" = OrderedDict()
_CHAT_LOCK = threading.Lock()
GENERATION_LOCK = threading.Lock()


def forget_cached_model(model_id: Optional[str] = None) -> None:
    with _CHAT_LOCK:
        if model_id is None:
            _CHAT_CACHE.clear()
        else:
            _CHAT_CACHE.pop(model_id, None)
    gc.collect()


def _cache_limit() -> int:
    return 1 if total_ram_gb() and total_ram_gb() < 8 else MODEL_CACHE_LIMIT


def load_chat_model(model_id: str) -> tuple[Any, Any, dict]:
    with _CHAT_LOCK:
        if model_id in _CHAT_CACHE:
            _CHAT_CACHE.move_to_end(model_id)
            return _CHAT_CACHE[model_id]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta = load_meta(model_id)
    folder = MODELS_DIR / model_id
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(str(folder))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if meta.get("kind") == "merged":
        model = AutoModelForCausalLM.from_pretrained(
            str(folder), torch_dtype=dtype, low_cpu_mem_usage=True
        )
    else:
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(
            meta["base_model"], cache_dir=str(CACHE_DIR), torch_dtype=dtype, low_cpu_mem_usage=True
        )
        model = PeftModel.from_pretrained(base, str(folder))
    model.to(device)
    model.eval()
    model.config.pad_token_id = tokenizer.pad_token_id

    bundle = (model, tokenizer, meta)
    with _CHAT_LOCK:
        _CHAT_CACHE[model_id] = bundle
        while len(_CHAT_CACHE) > _cache_limit():
            _CHAT_CACHE.popitem(last=False)
    gc.collect()
    return bundle


def format_prompt(tokenizer: Any, messages: list[dict]) -> str:
    template = getattr(tokenizer, "chat_template", None)
    if template:
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    parts = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        parts.append(f"<|{role}|>\n{content}\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)


def generate_stream(
    model: Any,
    tokenizer: Any,
    messages: list[dict],
    temperature: float = 0.7,
    max_new_tokens: int = 160,
    top_p: float = 0.95,
    repetition_penalty: float = 1.15,
) -> Iterable[str]:
    import torch
    from transformers import TextIteratorStreamer

    prompt = format_prompt(tokenizer, messages)
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    device = next(model.parameters()).device
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    errors: dict[str, str] = {}

    kwargs: dict[str, Any] = {
        "input_ids": encoded["input_ids"].to(device),
        "attention_mask": encoded["attention_mask"].to(device),
        "max_new_tokens": int(max_new_tokens),
        "streamer": streamer,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        "repetition_penalty": float(repetition_penalty),
    }
    if float(temperature) <= 0.01:
        kwargs["do_sample"] = False
    else:
        kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))

    def worker() -> None:
        try:
            with torch.no_grad():
                model.generate(**kwargs)
        except Exception as exc:
            errors["message"] = str(exc)
        finally:
            try:
                streamer.end()
            except Exception:
                pass

    thread = threading.Thread(target=worker, daemon=True, name="llm-studio-generate")
    thread.start()
    for chunk in streamer:
        yield chunk
    thread.join(timeout=1.0)
    if errors:
        raise RuntimeError(errors["message"])


# --------------------------------------------------------------------------- #
# HTML / markdown fragments for the UI
# --------------------------------------------------------------------------- #

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
.status-card {
    border-left: 6px solid #64748b;
    background: #f1f5f9;
    padding: 10px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-family: ui-monospace, SFMono-Regular, monospace;
}
.status-card .head { display: flex; justify-content: space-between; font-weight: 700; }
.status-card .bar { height: 8px; background: #cbd5e1; border-radius: 99px; overflow: hidden; margin-top: 8px; }
.status-card .bar > div { height: 100%; transition: width .25s ease; }
.status-card .note { margin-top: 6px; color: #b91c1c; word-break: break-word; }
footer { display: none !important; }
"""


def status_html() -> str:
    state = snapshot()
    percent = int(round(100 * state["progress"]))
    if state["running"]:
        colour, label = "#f59e0b", f"Working: {state['title']}"
    elif state["ok"] is True:
        colour, label = "#16a34a", "Ready"
    elif state["ok"] is False:
        colour, label = "#dc2626", "Something went wrong"
    else:
        colour, label = "#64748b", "Idle"
    note = html.escape(state["error"] or "")
    return f"""
    <div class="status-card" style="border-left-color:{colour}">
      <div class="head"><span>{html.escape(label)}</span><span>{percent}%</span></div>
      <div class="bar"><div style="width:{percent}%;background:{colour}"></div></div>
      <div class="note">{note}</div>
    </div>
    """


def log_text(max_lines: int = 80) -> str:
    return "\n".join(snapshot()["lines"][-max_lines:])


def model_detail_md(model_id: Optional[str]) -> str:
    meta = find_model(model_id)
    if not meta:
        return "_No model selected yet. Train one in **Settings -> Train a new model**._"
    size = human_size(dir_size_bytes(MODELS_DIR / meta["id"]))
    kind = "Standalone model" if meta.get("kind") == "merged" else "LoRA adapter (needs its base model)"
    loss = meta.get("loss")
    lines = [
        f"### {meta.get('name', meta['id'])}",
        f"**Type:** {kind}  ",
        f"**Base:** `{meta.get('base_model', '?')}`  ",
        f"**Steps:** {meta.get('steps', 0)} &nbsp;·&nbsp; **Samples:** {meta.get('samples', 0)} "
        f"&nbsp;·&nbsp; **Chars:** {int(meta.get('chars', 0)):,}  ",
        f"**Created:** {str(meta.get('created', '')).replace('T', ' ')[:16]} "
        f"&nbsp;·&nbsp; **Disk:** {size}  ",
    ]
    if loss is not None:
        lines.append(f"**Last loss:** {loss}  ")
    datasets = meta.get("datasets") or []
    if datasets:
        lines.append(f"**Files:** {', '.join(datasets[:8])}{' …' if len(datasets) > 8 else ''}  ")
    if meta.get("parents"):
        lines.append(f"**Merged from:** {', '.join(meta['parents'])}  ")
    return "\n".join(lines)


def chat_info_md(model_id: Optional[str]) -> str:
    meta = find_model(model_id)
    if not meta:
        return "Select a trained model to start chatting."
    base = meta.get("base_label") or meta.get("base_model", "?")
    return f"Chatting with **{meta.get('name')}** · trained for {meta.get('steps', 0)} steps on `{base}`"


def data_table_value() -> Any:
    rows = []
    for name in dataset_files():
        path = DATA_DIR / name
        try:
            stat = path.stat()
            samples = len(records_from_file(path))
            rows.append([name, human_size(stat.st_size), f"{samples}", dt.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")])
        except Exception:
            rows.append([name, "?", "?", "?"])
    return rows


def models_table_value() -> Any:
    rows = []
    for meta in list_models():
        base = meta.get("base_label") or SHORT_BASE.get(meta.get("base_model", ""), meta.get("base_model", "?"))
        rows.append([
            meta.get("name", meta["id"]),
            str(base)[:44],
            "Standalone" if meta.get("kind") == "merged" else "LoRA",
            f"{meta.get('steps', 0)}",
            human_size(dir_size_bytes(MODELS_DIR / meta["id"])),
            str(meta.get("created", "")).replace("T", " ")[:16],
        ])
    return rows


DATA_HEADERS = ["File", "Size", "Samples", "Added"]
MODEL_HEADERS = ["Model", "Base", "Type", "Steps", "Disk", "Created"]


# --------------------------------------------------------------------------- #
# UI handlers
# --------------------------------------------------------------------------- #

def handle_upload(items: Any, selected: Any) -> tuple:
    added, skipped = ingest_uploaded_files(items or [])
    names = dataset_files()
    chosen = [n for n in (selected or []) if n in names]
    if added:
        status = f"✅ Added **{len(added)}** file(s): " + ", ".join(f"`{a}`" for a in added[:6])
        chosen = sorted(set(chosen + added))
    else:
        status = "ℹ️ Nothing new was added." if not skipped else "ℹ️ " + "; ".join(skipped[:6])
    if skipped and added:
        status += f"\n\nSkipped: {'; '.join(skipped[:4])}"
    return (
        status,
        gr.File(value=None),
        data_table_value(),
        gr.Dropdown(choices=names, value=names[0] if names else None),
        gr.Dropdown(choices=names, value=chosen, multiselect=True),
    )


def handle_paste(text: str, name: str, selected: Any) -> tuple:
    saved = save_pasted_text(text, name)
    names = dataset_files()
    chosen = [n for n in (selected or []) if n in names]
    if not saved:
        return "⚠️ Paste some text first.", data_table_value(), gr.Dropdown(choices=names, value=names[0] if names else None), gr.Dropdown(choices=names, value=chosen, multiselect=True), text
    chosen = sorted(set(chosen + [saved]))
    return (
        f"✅ Saved pasted text as `{saved}`.",
        data_table_value(),
        gr.Dropdown(choices=names, value=saved),
        gr.Dropdown(choices=names, value=chosen, multiselect=True),
        "",
    )


def preview_dataset(name: Optional[str]) -> str:
    if not name:
        return "Pick a file above to preview it."
    path = DATA_DIR / name
    if not path.exists():
        return "That file no longer exists."
    samples = records_from_file(path)
    body = "\n\n---\n\n".join(samples[:3])[:6000]
    head = f"**{name}** · {len(samples)} sample(s) · {human_size(path.stat().st_size)}\n\n"
    return head + (body or "_No text could be read from this file._")


def delete_dataset(name: Optional[str]) -> tuple:
    if not name:
        return "Select a file to delete.", data_table_value(), gr.Dropdown(choices=dataset_files()), ""
    path = DATA_DIR / name
    if path.exists():
        path.unlink()
        message = f"🗑️ Deleted `{name}`."
    else:
        message = "That file no longer exists."
    names = dataset_files()
    return message, data_table_value(), gr.Dropdown(choices=names, value=names[0] if names else None), ""


def models_refresh(current: Optional[str]) -> tuple:
    choices = model_choices()
    ids = [value for _, value in choices]
    value = current if current in ids else (ids[0] if ids else None)
    return (
        gr.Dropdown(choices=choices, value=value),
        gr.Dropdown(choices=choices, value=value),
        gr.Dropdown(choices=choices, value=value),
        models_table_value(),
        model_detail_md(value),
        chat_info_md(value),
    )


def open_chat(model_id: Optional[str]) -> tuple:
    return gr.Tabs(selected="chat"), gr.Dropdown(value=model_id), chat_info_md(model_id)


def open_settings(model_id: Optional[str]) -> tuple:
    return gr.Tabs(selected="settings"), gr.Dropdown(value=model_id), model_detail_md(model_id)


def _resolve_base(label: str, custom: str) -> str:
    if label and label.startswith("Custom"):
        ref = (custom or "").strip()
        if not ref:
            raise ValueError("Enter a Hugging Face model id (for example `HuggingFaceTB/SmolLM2-135M-Instruct`).")
        return ref
    return BASE_MODELS.get(label, next(iter(BASE_MODELS.values())))


def train_handler(
    name: str,
    base_label: str,
    custom_base: str,
    files: Any,
    epochs: float,
    steps: float,
    lr: float,
    seq_len: Any,
    batch_size: Any,
    lora_r: Any,
) -> tuple:
    if snapshot()["running"]:
        return "⚠️ Another training or bake job is already running.", status_html(), log_text()

    chosen = list(files or []) or dataset_files()
    if not chosen:
        return "⚠️ Add some training files on the Data tab first.", status_html(), log_text()
    try:
        base_ref = _resolve_base(base_label, custom_base)
    except ValueError as exc:
        return f"⚠️ {exc}", status_html(), log_text()

    display = (name or "").strip() or f"my-model-{len(list_models()) + 1}"
    run_name = display

    def work() -> None:
        train_adapter(
            base_ref=base_ref,
            files=chosen,
            model_name=run_name,
            epochs=int(epochs),
            max_steps=int(steps),
            lr=float(lr),
            seq_len=int(seq_len),
            batch_size=int(batch_size),
            lora_r=int(lora_r),
            on_log=_log,
        )

    if not start_job(f"Training {display}", work):
        return "⚠️ Another job is already running.", status_html(), log_text()
    return (
        f"🚀 Training **{display}** started. Progress appears below; the model list refreshes when it finishes.",
        status_html(),
        log_text(),
    )


def retrain_handler(
    model_id: Optional[str],
    files: Any,
    epochs: float,
    steps: float,
    lr: float,
    seq_len: Any,
    batch_size: Any,
) -> tuple:
    if snapshot()["running"]:
        return "⚠️ Another training or bake job is already running.", status_html(), log_text()
    meta = find_model(model_id)
    if not meta:
        return "⚠️ Select a model to retrain first.", status_html(), log_text()
    if meta.get("kind") == "merged":
        return "⚠️ Standalone models cannot be retrained. Retrain the original adapter instead.", status_html(), log_text()

    chosen = list(files or []) or dataset_files()
    if not chosen:
        return "⚠️ Add some training files on the Data tab first.", status_html(), log_text()

    def work() -> None:
        train_adapter(
            base_ref=meta["base_model"],
            files=chosen,
            model_name=meta["name"],
            epochs=int(epochs),
            max_steps=int(steps),
            lr=float(lr),
            seq_len=int(seq_len),
            batch_size=int(batch_size),
            resume_id=meta["id"],
            on_log=_log,
        )

    if not start_job(f"Retraining {meta['name']}", work):
        return "⚠️ Another job is already running.", status_html(), log_text()
    return (
        f"🚀 Retraining **{meta['name']}** with {len(chosen)} file(s). "
        "The adapter is updated in place, so its chat history in this app is kept.",
        status_html(),
        log_text(),
    )


def merge_handler(id_a: Optional[str], id_b: Optional[str], new_name: str, mix: float) -> tuple:
    if snapshot()["running"]:
        return "⚠️ Wait for the current job to finish before merging.", status_html(), log_text(), models_table_value()
    if not id_a or not id_b:
        return "⚠️ Pick two models to merge.", status_html(), log_text(), models_table_value()
    if id_a == id_b:
        return "⚠️ Pick two different models (blending a model with itself does nothing).", status_html(), log_text(), models_table_value()
    try:
        meta = blend_adapters(id_a, id_b, float(mix), new_name, on_log=_log)
    except Exception as exc:
        _log(f"Merge failed: {exc}")
        return f"⚠️ {exc}", status_html(), log_text(), models_table_value()
    return (
        f"✅ Merged into **{meta['name']}** (`{meta['id']}`). It appears in the model lists within a couple of seconds.",
        status_html(),
        log_text(),
        models_table_value(),
    )


def bake_handler(model_id: Optional[str]) -> tuple:
    if snapshot()["running"]:
        return "⚠️ Another job is already running.", status_html(), log_text()
    meta = find_model(model_id)
    if not meta:
        return "⚠️ Select a model first.", status_html(), log_text()
    if meta.get("kind") == "merged":
        return "⚠️ That model is already standalone.", status_html(), log_text()

    model_name = meta["name"]

    def work() -> None:
        bake_model(model_id, on_log=_log)

    if not start_job(f"Baking {model_name}", work):
        return "⚠️ Another job is already running.", status_html(), log_text()
    return (
        f"🔥 Baking **{model_name}** into a standalone copy. This writes a full model to disk "
        "and can take a few minutes on a Chromebook.",
        status_html(),
        log_text(),
    )


def delete_handler(model_id: Optional[str], confirmed: bool) -> tuple:
    if snapshot()["running"]:
        return "⚠️ Wait for the current job to finish.", status_html(), log_text(), models_table_value()
    meta = find_model(model_id)
    if not meta:
        return "⚠️ Select a model first.", status_html(), log_text(), models_table_value()
    if not confirmed:
        return "Tick the confirmation box before deleting.", status_html(), log_text(), models_table_value()
    try:
        delete_model(meta["id"])
    except Exception as exc:
        return f"⚠️ {exc}", status_html(), log_text(), models_table_value()
    return f"🗑️ Deleted **{meta['name']}**.", status_html(), log_text(), models_table_value()


def rename_handler(model_id: Optional[str], new_name: str) -> tuple:
    meta = find_model(model_id)
    if not meta:
        return "⚠️ Select a model first.", status_html(), models_table_value()
    try:
        updated = rename_model(meta["id"], new_name)
    except Exception as exc:
        return f"⚠️ {exc}", status_html(), models_table_value()
    return f"✅ Renamed to **{updated['name']}**.", status_html(), models_table_value()


def tick(settings_value: Optional[str], chat_value: Optional[str]) -> tuple:
    """Timer callback: refresh live status and (only when the list changed) the dropdowns."""
    global LAST_MODEL_CHOICES
    choices = model_choices()
    if choices != LAST_MODEL_CHOICES:
        LAST_MODEL_CHOICES = choices
        ids = [value for _, value in choices]
        settings_choice = settings_value if settings_value in ids else (ids[0] if ids else None)
        chat_choice = chat_value if chat_value in ids else (ids[0] if ids else None)
        settings_update = gr.Dropdown(choices=choices, value=settings_choice)
        chat_update = gr.Dropdown(choices=choices, value=chat_choice)
        detail = model_detail_md(settings_choice)
        info = chat_info_md(chat_choice)
    else:
        settings_update = gr.skip() if hasattr(gr, "skip") else gr.update()
        chat_update = gr.skip() if hasattr(gr, "skip") else gr.update()
        detail = model_detail_md(settings_value)
        info = chat_info_md(chat_value)
    return status_html(), log_text(), models_table_value(), settings_update, chat_update, detail, info


LAST_MODEL_CHOICES: Optional[list[tuple[str, str]]] = None


def chat_respond(
    message: str,
    history: Any,
    model_id: Optional[str],
    system_prompt: str,
    temperature: float,
    max_tokens: float,
) -> Iterable[tuple]:
    history = [dict(item) for item in (history or [])]
    text = (message or "").strip()
    if not text:
        yield "", history, chat_info_md(model_id)
        return

    history.append({"role": "user", "content": text})
    yield "", history, chat_info_md(model_id)

    if not model_id:
        history.append({"role": "assistant", "content": "⚠️ Pick a model in the dropdown above, or train one first."})
        yield "", history, chat_info_md(model_id)
        return

    if not GENERATION_LOCK.acquire(blocking=False):
        history.append({"role": "assistant", "content": "⏳ I'm still writing the previous answer — one moment."})
        yield "", history, chat_info_md(model_id)
        return

    try:
        placeholder = "…" if model_id in _CHAT_CACHE else "_Loading model (first message only)…_"
        history.append({"role": "assistant", "content": placeholder})
        yield "", history, chat_info_md(model_id)

        try:
            model, tokenizer, _meta = load_chat_model(model_id)
        except Exception as exc:
            history[-1] = {"role": "assistant", "content": f"⚠️ Could not load that model: {exc}"}
            yield "", history, chat_info_md(model_id)
            return

        messages: list[dict] = []
        if (system_prompt or "").strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.extend(
            {"role": item.get("role", "user"), "content": item.get("content", "")}
            for item in history[:-1][-12:]
            if item.get("content")
        )

        answer = ""
        try:
            for chunk in generate_stream(
                model,
                tokenizer,
                messages,
                temperature=float(temperature),
                max_new_tokens=int(max_tokens),
            ):
                answer += chunk
                history[-1] = {"role": "assistant", "content": answer or "…"}
                yield "", history, chat_info_md(model_id)
        except Exception as exc:
            history[-1] = {"role": "assistant", "content": (answer + f"\n\n⚠️ Generation error: {exc}").strip()}
            yield "", history, chat_info_md(model_id)
    finally:
        GENERATION_LOCK.release()


# --------------------------------------------------------------------------- #
# UI layout
# --------------------------------------------------------------------------- #

def build_ui() -> Any:
    if gr is None:
        raise RuntimeError(f"gradio is not installed: {GRADIO_IMPORT_ERROR}")
    ensure_workspace()
    choices = model_choices()
    first = choices[0][1] if choices else None
    ds_choices = dataset_files()

    header = f"""
# 🧠 LLM Studio
Train, chat with, and merge small language models — entirely on this machine.
**Workspace:** `{WORKSPACE}` &nbsp;·&nbsp; **RAM:** {total_ram_gb():.1f} GB
"""

    with gr.Blocks(theme=gr.themes.Soft(), css=CSS, title="LLM Studio") as demo:
        gr.Markdown(header)

        with gr.Tabs() as tabs:
            # ---------------- Data tab ----------------
            with gr.Tab("1 · Data", id="data"):
                gr.Markdown(
                    "### Training data\n"
                    "Drag and drop files here (or click to browse). Accepted: "
                    "`.txt` `.md` `.jsonl` `.json` `.csv`.\n\n"
                    "Each paragraph / JSON record / CSV row becomes one training sample. "
                    "Files are copied into `workspace/datasets` and listed below."
                )
                with gr.Row():
                    upload = gr.File(
                        file_count="multiple",
                        file_types=sorted(ACCEPTED_SUFFIXES),
                        label="Drag & drop training files",
                        height=150,
                        scale=3,
                    )
                    with gr.Column(scale=2):
                        data_status = gr.Markdown("_Nothing added yet._")
                        gr.Markdown(
                            "JSONL rows can be `{\"text\": ...}` or "
                            "`{\"instruction\": ..., \"output\": ...}`."
                        )

                with gr.Accordion("Or paste text directly", open=False):
                    paste_text = gr.Textbox(lines=6, label="Text to learn from", placeholder="Paste notes, a story, Q&A, …")
                    with gr.Row():
                        paste_name = gr.Textbox(value="pasted-notes", label="Save as", scale=3)
                        paste_btn = gr.Button("Save text", scale=1)

                data_table = gr.Dataframe(
                    headers=DATA_HEADERS,
                    value=data_table_value(),
                    interactive=False,
                    wrap=True,
                    label="Training files in workspace/datasets",
                )
                with gr.Row():
                    data_pick = gr.Dropdown(choices=ds_choices, value=ds_choices[0] if ds_choices else None, label="Preview file", scale=4)
                    preview_btn = gr.Button("Preview", scale=1)
                    data_delete = gr.Button("Delete file", variant="stop", scale=1)
                preview_box = gr.Textbox(lines=12, label="Preview", interactive=False)

            # ---------------- Models tab ----------------
            with gr.Tab("2 · Models", id="models"):
                gr.Markdown(
                    "### Your models\nEvery model you train gets its own folder in `workspace/models`. "
                    "Pick one to chat with it or open its settings."
                )
                models_table = gr.Dataframe(
                    headers=MODEL_HEADERS,
                    value=models_table_value(),
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    models_pick = gr.Dropdown(choices=choices, value=first, label="Selected model", scale=4)
                    models_chat_btn = gr.Button("💬 Chat with this model", variant="primary", scale=2)
                    models_settings_btn = gr.Button("⚙️ Settings", scale=1)
                    models_refresh_btn = gr.Button("Refresh", scale=1)
                models_detail = gr.Markdown(model_detail_md(first))

            # ---------------- Chat tab ----------------
            with gr.Tab("3 · Chat", id="chat"):
                with gr.Row():
                    chat_pick = gr.Dropdown(choices=choices, value=first, label="Model", scale=5)
                    chat_reload_btn = gr.Button("Unload / reload", scale=1)
                chat_info = gr.Markdown(chat_info_md(first))
                chatbot = gr.Chatbot(
                    type="messages",
                    height=430,
                    label="Conversation",
                    show_copy_button=True,
                )
                with gr.Row():
                    chat_input = gr.Textbox(
                        placeholder="Type a message and press Enter…",
                        show_label=False,
                        container=False,
                        scale=8,
                        autofocus=True,
                    )
                    chat_send = gr.Button("Send", variant="primary", scale=1)
                with gr.Accordion("Generation settings", open=False):
                    system_prompt = gr.Textbox(
                        value="You are a helpful, concise assistant.",
                        label="System prompt",
                        lines=2,
                    )
                    with gr.Row():
                        temperature = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperature")
                        max_tokens = gr.Slider(16, 512, value=160, step=16, label="Max new tokens")
                chat_clear = gr.Button("Clear conversation")

            # ---------------- Settings tab ----------------
            with gr.Tab("4 · Settings", id="settings"):
                gr.Markdown("### Model settings\nDelete, retrain, merge, rename, or bake a model.")
                with gr.Row():
                    settings_pick = gr.Dropdown(choices=choices, value=first, label="Model", scale=5)
                    settings_refresh_btn = gr.Button("Refresh lists", scale=1)
                settings_detail = gr.Markdown(model_detail_md(first))

                with gr.Accordion("🟢 Train a new model", open=True):
                    with gr.Row():
                        train_name = gr.Textbox(value="my-model", label="Model name", scale=2)
                        train_base = gr.Dropdown(
                            choices=list(BASE_MODELS.keys()) + ["Custom Hugging Face model…"],
                            value=next(iter(BASE_MODELS.keys())),
                            label="Base model",
                            scale=3,
                        )
                    train_custom_base = gr.Textbox(
                        label="Custom base model id (only for 'Custom…')",
                        placeholder="HuggingFaceTB/SmolLM2-135M-Instruct",
                    )
                    train_files = gr.Dropdown(
                        choices=ds_choices,
                        value=ds_choices,
                        multiselect=True,
                        label="Files to train on (empty selection = all files)",
                    )
                    with gr.Row():
                        train_epochs = gr.Slider(1, 10, value=1, step=1, label="Epochs")
                        train_steps = gr.Slider(0, 600, value=0, step=10, label="Max steps (0 = full epochs)")
                    with gr.Row():
                        train_lr = gr.Number(value=5e-4, label="Learning rate")
                        train_seq = gr.Dropdown([128, 256, 384, 512], value=256, label="Sequence length")
                        train_batch = gr.Dropdown([1, 2, 4], value=1, label="Batch size")
                        train_rank = gr.Dropdown([4, 8, 16], value=8, label="LoRA rank")
                    with gr.Row():
                        train_btn = gr.Button("🚀 Train new model", variant="primary")
                        retrain_btn = gr.Button("🔁 Retrain selected model")
                    gr.Markdown(
                        "_Tip: on a Chromebook start with the 135M base, 1 epoch, and 0 max steps. "
                        "The first run downloads the base model once (~270 MB) into `workspace/hf-cache`._"
                    )

                with gr.Accordion("🔀 Merge two models", open=False):
                    gr.Markdown(
                        "Blends two LoRA adapters that share the same base model into a new adapter. "
                        "The slider controls the mix: 0.0 = only A, 0.5 = equal, 1.0 = only B.\n\n"
                        "Baking creates a standalone copy with the merge permanently folded into the weights "
                        "(larger on disk, but no base model needed at chat time)."
                    )
                    with gr.Row():
                        merge_a = gr.Dropdown(choices=choices, value=first, label="Model A")
                        merge_b = gr.Dropdown(
                            choices=choices,
                            value=choices[1][1] if len(choices) > 1 else first,
                            label="Model B",
                        )
                    with gr.Row():
                        merge_name = gr.Textbox(value="merged-model", label="New model name", scale=2)
                        merge_mix = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Blend", scale=3)
                    with gr.Row():
                        merge_btn = gr.Button("🔀 Blend adapters", variant="primary")
                        bake_btn = gr.Button("🔥 Bake selected model into a standalone copy")

                with gr.Accordion("✏️ Rename / 🗑️ delete", open=False):
                    rename_name = gr.Textbox(label="New display name")
                    rename_btn = gr.Button("Rename selected model")
                    gr.Markdown("---")
                    delete_confirm = gr.Checkbox(label="I understand this permanently deletes the model folder")
                    delete_btn = gr.Button("Delete selected model", variant="stop")

                settings_message = gr.Markdown("_Ready._")
                status_box = gr.HTML(status_html())
                activity_log = gr.Textbox(
                    lines=12,
                    label="Activity log",
                    interactive=False,
                    autoscroll=True,
                )

            # ---------------- Help tab ----------------
            with gr.Tab("5 · Help", id="help"):
                gr.Markdown(
                    f"""
### How this works

* **Storage** — everything lives in `{WORKSPACE}`:
  * `datasets/` — your dropped training files
  * `models/<id>/` — a LoRA adapter plus `meta.json` (name, base model, steps, loss history)
  * `hf-cache/` — base models downloaded once and reused offline
* **Training** — only a small LoRA adapter is trained; the base model stays frozen, so a
  run takes minutes rather than hours on CPU.
* **Retrain** — continues training the selected adapter on the files you choose.
* **Merge** — linearly blends two adapters trained on the same base model (weighted by the slider).
  *Bake* additionally folds the adapter into the base weights and saves a standalone model.
* **Chat** — loads the adapter on top of its base model and streams tokens on CPU.

### Chromebook tips

* Use the **SmolLM2 135M** base — it needs roughly 1.5 GB of RAM while chatting.
* Close other Linux apps and heavy browser tabs while training.
* If the browser does not open by itself, visit <http://127.0.0.1:7860>.
* Start with 1 epoch and `0` max steps; the log tells you the ETA.
* `Qwen2.5 0.5B` is a big step up in answer quality if you have 4 GB+ of free RAM.
"""
                )

        # ------------------------------------------------------------------ #
        # Wiring
        # ------------------------------------------------------------------ #
        upload.upload(
            handle_upload,
            inputs=[upload, train_files],
            outputs=[data_status, upload, data_table, data_pick, train_files],
        )
        paste_btn.click(
            handle_paste,
            inputs=[paste_text, paste_name, train_files],
            outputs=[data_status, data_table, data_pick, train_files, paste_text],
        )
        preview_btn.click(preview_dataset, inputs=[data_pick], outputs=[preview_box])
        data_pick.change(preview_dataset, inputs=[data_pick], outputs=[preview_box])
        data_delete.click(
            delete_dataset,
            inputs=[data_pick],
            outputs=[data_status, data_table, data_pick, preview_box],
        )

        models_refresh_btn.click(
            models_refresh,
            inputs=[models_pick],
            outputs=[models_pick, settings_pick, chat_pick, models_table, settings_detail, chat_info],
        )
        models_chat_btn.click(
            open_chat,
            inputs=[models_pick],
            outputs=[tabs, chat_pick, chat_info],
        )
        models_settings_btn.click(
            open_settings,
            inputs=[models_pick],
            outputs=[tabs, settings_pick, settings_detail],
        )
        models_pick.change(model_detail_md, inputs=[models_pick], outputs=[models_detail])

        chat_pick.change(chat_info_md, inputs=[chat_pick], outputs=[chat_info])
        chat_send.click(
            chat_respond,
            inputs=[chat_input, chatbot, chat_pick, system_prompt, temperature, max_tokens],
            outputs=[chat_input, chatbot, chat_info],
        )
        chat_input.submit(
            chat_respond,
            inputs=[chat_input, chatbot, chat_pick, system_prompt, temperature, max_tokens],
            outputs=[chat_input, chatbot, chat_info],
        )
        chat_clear.click(
            lambda model_id: ([], chat_info_md(model_id)),
            inputs=[chat_pick],
            outputs=[chatbot, chat_info],
        )
        chat_reload_btn.click(
            lambda model_id: (forget_cached_model(model_id) or f"🔄 Unloaded **{model_id}**; it will reload on the next message.")
            if model_id
            else "No model selected.",
            inputs=[chat_pick],
            outputs=[chat_info],
        )

        settings_pick.change(model_detail_md, inputs=[settings_pick], outputs=[settings_detail])
        settings_refresh_btn.click(
            models_refresh,
            inputs=[settings_pick],
            outputs=[models_pick, settings_pick, chat_pick, models_table, settings_detail, chat_info],
        )

        train_btn.click(
            train_handler,
            inputs=[train_name, train_base, train_custom_base, train_files, train_epochs, train_steps, train_lr, train_seq, train_batch, train_rank],
            outputs=[settings_message, status_box, activity_log],
        )
        retrain_btn.click(
            retrain_handler,
            inputs=[settings_pick, train_files, train_epochs, train_steps, train_lr, train_seq, train_batch],
            outputs=[settings_message, status_box, activity_log],
        )
        merge_btn.click(
            merge_handler,
            inputs=[merge_a, merge_b, merge_name, merge_mix],
            outputs=[settings_message, status_box, activity_log, models_table],
        )
        bake_btn.click(
            bake_handler,
            inputs=[settings_pick],
            outputs=[settings_message, status_box, activity_log],
        )
        delete_btn.click(
            delete_handler,
            inputs=[settings_pick, delete_confirm],
            outputs=[settings_message, status_box, activity_log, models_table],
        )
        rename_btn.click(
            rename_handler,
            inputs=[settings_pick, rename_name],
            outputs=[settings_message, status_box, models_table],
        )

        timer = gr.Timer(1.5)
        timer.tick(
            tick,
            inputs=[settings_pick, chat_pick],
            outputs=[status_box, activity_log, models_table, settings_pick, chat_pick, settings_detail, chat_info],
        )

        demo.load(
            lambda: (status_html(), log_text(), models_table_value()),
            outputs=[status_box, activity_log, models_table],
        )

    return demo


# --------------------------------------------------------------------------- #
# Self-test (no downloads, no UI)
# --------------------------------------------------------------------------- #

def _make_tiny_base(destination: Path) -> Path:
    """Build a tiny random Llama model + word-level tokenizer for offline tests."""
    import torch
    from tokenizers import Tokenizer, models as tok_models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    words = [
        "<unk>", "<s>", "</s>", "<pad>",
        "hello", "world", "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
        "france", "capital", "paris", "is", "of", "and", "a", "in", "sun", "rises", "east",
        "water", "boils", "at", "100", "degrees", "celsius", "plants", "convert", "light",
        "into", "energy", "photosynthesis", "uses", "carbon", "dioxide", "releases", "oxygen",
        "machine", "learning", "models", "learn", "from", "data", "text", "chat", "assistant",
        "user", "answer", "question", "trained", "locally", "on", "a", "chromebook",
    ]
    vocab = {word: index for index, word in enumerate(dict.fromkeys(words))}
    backend = Tokenizer(tok_models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
    )
    destination.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(destination)

    config = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    model.save_pretrained(destination)
    return destination


def run_selftest() -> bool:
    tmp = Path(tempfile.mkdtemp(prefix="llm-studio-selftest-"))
    successes: list[bool] = []

    def check(label: str, condition: bool, extra: str = "") -> None:
        successes.append(bool(condition))
        print(("PASS  " if condition else "FAIL  ") + label + (f"  ({extra})" if extra else ""))

    try:
        set_workspace(tmp)
        base_dir = _make_tiny_base(WORKSPACE / "tiny-base")
        check("tiny base model created", (base_dir / "config.json").exists())

        sample_txt = tmp / "sample.txt"
        sample_txt.write_text(
            "Hello world. The quick brown fox jumps over the lazy dog.\n\n"
            "The capital of France is Paris. Water boils at 100 degrees celsius.\n\n"
            "Plants convert light into energy through photosynthesis.\n",
            encoding="utf-8",
        )
        sample_jsonl = tmp / "sample.jsonl"
        sample_jsonl.write_text(
            '{"instruction": "What is the capital of France?", "output": "Paris."}\n'
            '{"text": "Machine learning models learn from data."}\n',
            encoding="utf-8",
        )
        sample_csv = tmp / "sample.csv"
        sample_csv.write_text('text\n"Local models run on a chromebook."\n', encoding="utf-8")

        added, _skipped = ingest_uploaded_files([sample_txt, sample_jsonl, sample_csv])
        check("upload ingestion copied 3 files", len(added) == 3, ", ".join(added))
        texts = load_texts(dataset_files())
        check("text records parsed", len(texts) >= 5, f"{len(texts)} samples")

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
        blocks = build_blocks(texts, tokenizer, 32)
        check("blocks tokenised", len(blocks) >= 1, f"{len(blocks)} blocks")

        first = train_adapter(
            base_ref=str(base_dir),
            files=dataset_files(),
            model_name="Selftest A",
            epochs=1,
            max_steps=3,
            lr=1e-2,
            seq_len=32,
            batch_size=1,
            on_log=lambda message, progress=None: print("   train:", message),
        )
        check("adapter saved", (MODELS_DIR / first["id"] / "adapter_model.safetensors").exists())

        second = train_adapter(
            base_ref=str(base_dir),
            files=dataset_files(),
            model_name="Selftest B",
            epochs=1,
            max_steps=2,
            lr=1e-2,
            seq_len=32,
            batch_size=1,
            on_log=lambda message, progress=None: print("   train:", message),
        )
        third = train_adapter(
            base_ref=str(base_dir),
            files=dataset_files(),
            model_name=first["name"],
            epochs=1,
            max_steps=2,
            lr=1e-2,
            seq_len=32,
            batch_size=1,
            resume_id=first["id"],
            on_log=lambda message, progress=None: print("   retrain:", message),
        )
        check("resumed adapter keeps history", third["steps"] == 5, f"steps={third['steps']}")

        merged = blend_adapters(first["id"], second["id"], 0.4, "Selftest Merge")
        check("blended adapter written", (MODELS_DIR / merged["id"] / "adapter_model.safetensors").exists())

        model, tok, meta = load_chat_model(merged["id"])
        answer = "".join(generate_stream(model, tok, [{"role": "user", "content": "hello world"}], max_new_tokens=5))
        check("chat generation returns text", isinstance(answer, str), f"{len(answer)} chars")

        baked = bake_model(merged["id"])
        check("bake creates standalone weights", (MODELS_DIR / baked["id"] / "config.json").exists())
        model, tok, meta = load_chat_model(baked["id"])
        check("standalone model loads", meta["kind"] == "merged")

        rename_model(second["id"], "Renamed B")
        check("rename works", load_meta(second["id"])["name"] == "Renamed B")

        delete_model(second["id"])
        check("delete removes folder", not (MODELS_DIR / second["id"]).exists())

        names = [m["id"] for m in list_models()]
        check("registry lists remaining models", merged["id"] in names and baked["id"] in names, ", ".join(names))
    except Exception:
        traceback.print_exc()
        successes.append(False)
    finally:
        forget_cached_model()
        shutil.rmtree(tmp, ignore_errors=True)

    passed = all(successes) and bool(successes)
    print("\nSELFTEST " + ("PASSED" if passed else "FAILED"))
    return passed


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="LLM Studio - local CPU LLM trainer and chat UI")
    parser.add_argument("--workspace", default=None, help="folder for datasets, models and cache")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    parser.add_argument("--no-browser", action="store_true", help="do not try to open a browser")
    parser.add_argument("--selftest", action="store_true", help="run an offline end-to-end self-test and exit")
    args = parser.parse_args(argv)

    if args.workspace:
        set_workspace(args.workspace)
    else:
        ensure_workspace()

    if args.selftest:
        return 0 if run_selftest() else 1

    if gr is None:
        print("Gradio is required to run the app. Install it with:  pip install -r requirements.txt")
        print(f"Import error: {GRADIO_IMPORT_ERROR}")
        return 1

    port = choose_port(args.host, args.port)
    if port != args.port:
        print(f"Port {args.port} is already in use, using {port} instead.")

    demo = build_ui()
    demo.queue(default_concurrency_limit=8)
    print(f"LLM Studio workspace: {WORKSPACE}")
    print(f"RAM detected: {total_ram_gb():.1f} GB - smallest base model recommended on Chromebooks.")
    shown_host = "127.0.0.1" if args.host in {"0.0.0.0", "::", ""} else args.host
    print(f"LLM Studio is running at http://{shown_host}:{port}")
    demo.launch(
        server_name=args.host,
        server_port=port,
        share=args.share,
        inbrowser=not args.no_browser and not args.share,
        show_error=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
