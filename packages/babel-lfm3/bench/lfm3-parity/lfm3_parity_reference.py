#!/usr/bin/env python3
"""Dev-only LFM3 text decoder parity tooling (not shipped). Driven by run-lfm3-parity.mjs.

Subcommands
- fixtures  (venv with transformers + the LFM3 processor, e.g. babel_experiment/.venv-lfm3; cwd = babel_experiment):
  writes tests/fixtures/lfm3-text-golden.json: audio token counts and prompt ids from the HF processor, the PyTorch
  max_new_tokens rule, and detokenizer cases (ids from the HF tokenizer, text from tokenizer.decode(skip_special_tokens)).
- features  (numpy): deterministic pseudo-random audio_features clips (float32 N x 2048 .f32 + manifest-synthetic.json).
- real-features (venv with the LFM3 HF model, cwd = babel_experiment): stock LFM3 audio encoder + projector embeddings
  (fp32, CPU) of real validation clips, plus one >1024-token concatenation for chunked prefill (manifest-real.json).
- reference (onnxruntime with MatMulNBits/GQA, e.g. lfm3-onnx/.venv-onnx with onnxruntime-gpu): the stock decoder greedy
  loop with the browser semantics (suppress -> -inf, first-max argmax, stop ids excluded, int(16 + 12 s) cap,
  logits_to_keep = 1). One full-prompt prefill per clip; `--prefill-chunk 1024` reproduces the browser's chunking.

Progress: JSON lines on stdout. Graceful stop: the --stop-file is checked between decode steps; the clip in flight is
discarded (restart boundary = one clip) and the process exits 3. Completed clips are saved atomically as
ref-<clip>.json bound to model/assets/features identity and skipped on resume.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HIDDEN = 2048
RESULT_SCHEMA = "babel-lfm3-parity-reference-v2"  # v2: ref-<clip>.json + raw step-0 logits logits0-<clip>.f32
CLIPS = [  # name, audio rows, durationSeconds (max_new_tokens = int(16 + 12 s)), seed, scale
    {"name": "a100", "rows": 100, "durationSeconds": 8.0, "seed": 101, "scale": 1.0},
    {"name": "b250", "rows": 250, "durationSeconds": 20.0, "seed": 202, "scale": 0.25},
    # > 1024 prompt tokens: exercises chunked prefill (audio rows split across chunks); short cap keeps decode bounded.
    {"name": "c1100", "rows": 1100, "durationSeconds": 6.0, "seed": 303, "scale": 0.5},
]
SMOKE_CLIPS = [{"name": "smoke20", "rows": 20, "durationSeconds": 1.0, "seed": 7, "scale": 1.0}]


def emit(event: str, **fields) -> None:
    print(json.dumps({"event": event, "at": time.time(), **fields}, ensure_ascii=False), flush=True)


def write_json_atomic(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def fixtures(args) -> int:
    from transformers import AutoProcessor, __version__ as transformers_version

    assets = json.loads(Path(args.assets).read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(args.lfm3_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    audio_token = assets["prompt"]["audioToken"]

    def prompt_ids(samples: int) -> list[int]:
        conversation = [{"role": "system", "content": assets["systemPrompt"]},
                        {"role": "user", "content": [{"type": "audio", "audio": np.zeros(samples, dtype=np.float32)}]}]
        ids = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
        return [int(i) for i in (ids[0] if isinstance(ids[0], list) else ids)]

    lengths = [1, 399, 400, 401, 559, 560, 561, 1280, 1281, 16000, 128000, 160000, 319999, 320000]
    counts = []
    for samples in lengths:
        ids = prompt_ids(samples)
        counts.append({"samples": samples, "tokens": ids.count(audio_token)})
        emit("fixture-count", samples=samples, tokens=counts[-1]["tokens"])
    prompts = [{"samples": samples, "ids": prompt_ids(samples)} for samples in (1, 8000)]
    max_new = [{"durationSeconds": d, "maxNewTokens": int(16 + 12 * d)} for d in (0.0, 0.5, 1.37, 3.15575, 7.9999, 20.0)]

    texts = [
        ("ascii", "Hello, world! 123"),
        ("russian", "Ёж нашёл ключ, но так и не открыл калитку."),
        ("markup", "{СКАЗ: да} <смех> — Ну, [неразборчиво] 25 рублей…"),
        ("emoji-newline", "Привет 👋🏽\nвторая строка\tтаб"),
        ("spaces", "  leading and trailing  "),
    ]
    validation = Path(args.validation)
    for index, line in enumerate(validation.read_text(encoding="utf-8").splitlines()[:2]):
        texts.append((f"validation-{index}", json.loads(line)["reference"]))
    special = assets["stopIds"][0]
    cases, needed = [], set()
    for name, text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        cases.append({"name": name, "ids": ids, "text": tokenizer.decode(ids, skip_special_tokens=True)})
        needed.update(ids)
    # Special tokens decode to nothing; ids beyond the vocabulary (logits padding) too.
    with_special = tokenizer.encode("Да.", add_special_tokens=False) + [special]
    cases.append({"name": "special-skipped", "ids": with_special, "text": tokenizer.decode(with_special, skip_special_tokens=True)})
    needed.update(with_special)
    emoji = tokenizer.encode("👋", add_special_tokens=False)
    vocab = Path(args.assets).with_name(assets["vocab"]["file"]).read_bytes()
    count = int.from_bytes(vocab[:4], "little")
    offsets = np.frombuffer(vocab, dtype="<u4", count=count + 1, offset=4)
    blob = vocab[4 * (count + 2):]

    def piece(token: int) -> bytes:
        return blob[offsets[token]:offsets[token + 1]] if token < count else b""

    if len(emoji) > 1:  # a lone leading byte token: invalid UTF-8, replaced like errors="replace"
        cases.append({"name": "truncated-utf8", "ids": emoji[:1], "text": piece(emoji[0]).decode("utf-8", errors="replace")})
        needed.update(emoji)
    for case in cases:  # the vocab.bin decode must agree with the HF tokenizer on every case
        if b"".join(piece(t) for t in case["ids"]).decode("utf-8", errors="replace") != case["text"]:
            raise AssertionError(f"vocab.bin decode differs from HF on {case['name']}")
    out = {
        "schema": "babel-lfm3-text-golden-v1",
        "source": {"generator": "scripts/lfm3-parity/lfm3_parity_reference.py fixtures", "transformers": transformers_version,
                   "processor": str(args.lfm3_path), "assetsSha256": hashlib.sha256(Path(args.assets).read_bytes()).hexdigest()},
        "audioTokenCounts": counts, "prompts": prompts, "maxNewTokens": max_new,
        "detokenizer": {"pieces": {str(t): base64.b64encode(piece(t)).decode("ascii") for t in sorted(needed)}, "cases": cases},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(Path(args.out), out)
    emit("fixtures-done", out=str(args.out), counts=len(counts), cases=len(cases))
    return 0


def features(args) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    for clip in SMOKE_CLIPS if args.smoke else CLIPS:
        values = (np.random.default_rng(clip["seed"]).standard_normal((clip["rows"], HIDDEN)) * clip["scale"]).astype("<f4")
        path = out / f"{clip['name']}.f32"
        path.write_bytes(values.tobytes())
        clips.append({**clip, "file": path.name, "sha256": sha256_file(path)})
        emit("features-clip", clip=clip["name"], rows=clip["rows"])
    write_json_atomic(out / "manifest-synthetic.json", {"schema": "babel-lfm3-parity-features-v1", "hidden": HIDDEN, "clips": clips})
    emit("features-done", clips=len(clips))
    return 0


def real_features(args) -> int:
    """Real speech embeddings exactly as the stock model splices them (get_audio_features), so greedy margins are those
    of in-distribution inputs rather than of noise."""
    import soundfile as sf
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    assets = json.loads(Path(args.assets).read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in Path(args.validation).read_text(encoding="utf-8").splitlines() if line]
    pick = lambda low, high: next(row for row in rows if low <= row["duration"] < high)  # noqa: E731
    singles = [("real3", pick(2.5, 4.0)), ("real10", pick(9.0, 11.0)), ("real19", pick(18.0, 20.0))]
    if args.smoke:
        singles = singles[:1]
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.lfm3_path, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(args.lfm3_path, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True).eval()
    inner = model.model
    inner.audio_encoder.float()
    inner.audio_projector.float()
    emit("real-model", ms=round((time.time() - t0) * 1000))

    def embed(row) -> np.ndarray:
        audio, rate = sf.read(row["path"], dtype="float32", always_2d=True)
        if rate != 16000:
            raise ValueError(f"{row['path']}: expected 16 kHz, got {rate}")
        conversation = [{"role": "system", "content": assets["systemPrompt"]},
                        {"role": "user", "content": [{"type": "audio", "audio": audio.mean(axis=1)}]}]
        inputs = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        with torch.inference_mode():
            values = inner.get_audio_features(inputs["input_features"].float(), inputs["feature_attention_mask"])
        count = int((inputs["input_ids"] == assets["prompt"]["audioToken"]).sum())
        if tuple(values.shape) != (count, HIDDEN):
            raise AssertionError(f"{row['clipId']}: embeddings {tuple(values.shape)} for {count} placeholders")
        return values.float().numpy().astype("<f4")

    def save(name: str, values: np.ndarray, duration: float, source: list[dict]) -> dict:
        path = out / f"{name}.f32"
        path.write_bytes(values.tobytes())
        emit("features-clip", clip=name, rows=int(values.shape[0]))
        return {"name": name, "rows": int(values.shape[0]), "durationSeconds": duration, "file": path.name,
                "sha256": sha256_file(path), "source": source}

    clips = []
    for name, row in singles:
        clips.append(save(name, embed(row), row["duration"], [{"clipId": row["clipId"], "duration": row["duration"]}]))
    if not args.smoke:
        # Consecutive validation clips, embedded one by one and concatenated (a long recording's worth of speech):
        # > 1024 prompt tokens, so the browser prefill runs in two chunks. The 10 s cap bounds decoding (136 tokens).
        parts, sources, total = [], [], 0
        for row in rows:
            if total >= 1050:
                break
            values = embed(row)
            parts.append(values)
            sources.append({"clipId": row["clipId"], "duration": row["duration"]})
            total += values.shape[0]
        clips.append(save("reallong", np.concatenate(parts), 10.0, sources))
    write_json_atomic(out / "manifest-real.json", {"schema": "babel-lfm3-parity-features-v1", "hidden": HIDDEN, "clips": clips})
    emit("features-done", clips=len(clips))
    return 0


def model_identity(model: Path, cache: Path) -> dict:
    """sha256 of graph + external data, cached by size/mtime (the data file is 1.4 GB)."""
    files = [model, model.with_name(model.name + "_data")]
    state = [[f.name, f.stat().st_size, f.stat().st_mtime_ns] for f in files]
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("state") == state:
            return saved["identity"]
    identity = {f.name: sha256_file(f) for f in files}
    write_json_atomic(cache, {"state": state, "identity": identity})
    return identity


def reference(args) -> int:
    import onnxruntime as ort

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stop_file = Path(args.stop_file) if args.stop_file else None
    assets_path = Path(args.assets)
    assets = json.loads(assets_path.read_text(encoding="utf-8"))
    manifest_path = Path(args.features_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = Path(args.model)
    emit("reference-identity", step="hashing model")
    identity = {"model": model_identity(model, out / "model-identity.json"),
                "assetsSha256": sha256_file(assets_path), "ort": ort.__version__, "provider": args.provider,
                "prefillChunk": args.prefill_chunk}
    pending = []
    for clip in manifest["clips"]:
        target = out / f"ref-{clip['name']}.json"
        if target.exists():
            saved = json.loads(target.read_text(encoding="utf-8"))
            if (saved.get("schema") == RESULT_SCHEMA and saved.get("identity") == identity
                    and saved.get("featuresSha256") == clip["sha256"] and (out / f"logits0-{clip['name']}.f32").exists()):
                emit("clip-skip", clip=clip["name"], reason="completed with identical inputs")
                continue
        pending.append(clip)
    if not pending:
        emit("reference-done", clips=len(manifest["clips"]), computed=0)
        return 0

    if args.provider == "cuda" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()  # CUDA/cuDNN DLLs from the venv's nvidia/torch packages (Windows)
    providers = (["CPUExecutionProvider"] if args.provider == "cpu" else
                 [("CUDAExecutionProvider", {"device_id": 0, "gpu_mem_limit": int(args.gpu_mem_gib * (1 << 30))}), "CPUExecutionProvider"])
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.time()
    session = ort.InferenceSession(str(model), options, providers=providers)
    emit("session", ms=round((time.time() - t0) * 1000), providers=session.get_providers())
    if args.provider == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA execution provider unavailable")
    inputs = [i.name for i in session.get_inputs()]
    caches = [n for n in inputs if n.startswith("past_")]
    fetches = ["logits", *(n.replace("past_key_values.", "present.").replace("past_conv.", "present_conv.") for n in caches)]
    prefix, audio_token, suffix = assets["prompt"]["prefix"], assets["prompt"]["audioToken"], assets["prompt"]["suffix"]
    suppress, stop_ids = assets["suppressIds"], set(assets["stopIds"])
    no_codes = np.zeros((0, 12), dtype=np.int64)
    keep = np.array([1], dtype=np.int64)

    for index, clip in enumerate(pending):
        rows = clip["rows"]
        audio = np.fromfile(Path(args.features_dir) / clip["file"], dtype="<f4").reshape(rows, HIDDEN)
        ids = prefix + [audio_token] * rows + suffix
        max_new = int(assets["maxNewTokens"]["base"] + assets["maxNewTokens"]["perSecond"] * clip["durationSeconds"])
        feeds = {n: np.zeros((1, HIDDEN, 7), np.float16) if n.startswith("past_conv") else np.zeros((1, 4, 0, 128), np.float16) for n in caches}
        emit("clip-start", clip=clip["name"], index=index, total=len(pending), promptTokens=len(ids), maxNewTokens=max_new)

        def run(tokens: list[int], position: int, rows_audio: np.ndarray) -> np.ndarray:
            result = session.run(fetches, {
                **feeds, "input_ids": np.array([tokens], np.int64),
                "attention_mask": np.ones((1, position + len(tokens)), np.int64),
                "position_ids": np.arange(position, position + len(tokens), dtype=np.int64)[None],
                "audio_features": rows_audio.astype(np.float32), "audio_out_codes": no_codes, "logits_to_keep": keep})
            for name, value in zip(caches, result[1:]):  # fetches list the present outputs in cache order
                feeds[name] = value
            return result[0].reshape(-1).astype(np.float32)

        p0 = time.time()
        chunk = args.prefill_chunk or len(ids)
        consumed = 0
        for start in range(0, len(ids), chunk):
            part = ids[start:start + chunk]
            n_audio = part.count(audio_token)
            logits = run(part, start, audio[consumed:consumed + n_audio])
            consumed += n_audio
        prefill_ms = (time.time() - p0) * 1000
        generated, gaps, stop_id, d0 = [], [], None, time.time()
        stopped = False
        while True:
            if not generated:  # raw step-0 logits (before suppression) for the logit-level comparison
                logits.astype("<f4").tofile(out / f"logits0-{clip['name']}.f32")
            logits[[s for s in suppress if s < logits.shape[0]]] = -np.inf
            token = int(np.argmax(logits))
            top2 = np.partition(logits, -2)[-2:]
            gaps.append(float(top2.max() - top2.min()))
            if token in stop_ids:
                stop_id = token
                break
            generated.append(token)
            emit("token", clip=clip["name"], index=len(generated) - 1, id=token, maxNewTokens=max_new)
            if len(generated) >= max_new:
                break
            if stop_file is not None and stop_file.exists():
                stopped = True
                break
            logits = run([token], len(ids) + len(generated) - 1, np.zeros((0, HIDDEN), np.float32))
        if stopped:
            emit("stopped", clip=clip["name"], discardedTokens=len(generated))
            return 3
        decode_ms = (time.time() - d0) * 1000
        result = {"schema": RESULT_SCHEMA, "clip": clip["name"], "featuresSha256": clip["sha256"],
                  "identity": identity, "ids": generated, "stoppedBy": "stop" if stop_id is not None else "length",
                  "stopId": stop_id, "maxNewTokens": max_new, "promptTokens": len(ids), "top2Gaps": gaps,
                  "timings": {"prefillMs": round(prefill_ms, 1), "decodeMs": round(decode_ms, 1)}}
        write_json_atomic(out / f"ref-{clip['name']}.json", result)
        emit("clip-done", clip=clip["name"], tokens=len(generated), stoppedBy=result["stoppedBy"], prefillMs=round(prefill_ms), decodeMs=round(decode_ms))
        if stop_file is not None and stop_file.exists() and index + 1 < len(pending):
            emit("stopped", clip=None, discardedTokens=0)
            return 3
    emit("reference-done", clips=len(manifest["clips"]), computed=len(pending))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fixtures")
    f.add_argument("--assets", required=True)
    f.add_argument("--lfm3-path", default="models/lfm3-audio-2b")
    f.add_argument("--validation", default="data/lfm3-x3-v1/validation.jsonl")
    f.add_argument("--out", required=True)
    g = sub.add_parser("features")
    g.add_argument("--out-dir", required=True)
    g.add_argument("--smoke", action="store_true")
    h = sub.add_parser("real-features")
    h.add_argument("--assets", required=True)
    h.add_argument("--lfm3-path", default="models/lfm3-audio-2b")
    h.add_argument("--validation", default="data/lfm3-x3-v1/validation.jsonl")
    h.add_argument("--out-dir", required=True)
    h.add_argument("--smoke", action="store_true")
    r = sub.add_parser("reference")
    r.add_argument("--assets", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--features-dir", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--stop-file")
    r.add_argument("--provider", choices=["cuda", "cpu"], default="cuda")
    r.add_argument("--gpu-mem-gib", type=float, default=6.0)
    r.add_argument("--prefill-chunk", type=int, default=0, help="0 = whole prompt in one run")
    args = parser.parse_args()
    return {"fixtures": fixtures, "features": features, "real-features": real_features, "reference": reference}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
