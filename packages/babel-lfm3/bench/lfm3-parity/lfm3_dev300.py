#!/usr/bin/env python3
"""Dev-only experiment-7 browser dev300 evaluation support (not shipped). Driven by run-lfm3-dev300.mjs; runs in the
babel_experiment .venv-onnx (onnxruntime-gpu) and reuses babel_experiment/scripts/lfm3_onnx_parity.py exactly
(clip selection, numpy GigaAM frontend, CUDA connector session settings, scoring).

  prep   per dev300 clip: the numpy log-mel as the connector's fp16 input [64, F] (features/<i>.f16) and the CUDA ORT
         connector's audio_embeddings f32 [N, 2048] (embeddings/<i>.f32): the browser connector's reference and the
         input of the python-embeddings variant. Appends manifest.jsonl per clip (resume = skip recorded clips);
         the --stop-file is checked between clips (restart boundary = one clip, < 1 s).
  score  WER of a browser variant's hypotheses.jsonl (corpus `lexical`, asr_eval normalization, as lfm3_onnx_parity),
         delta vs PyTorch batch-1, exact match vs PyTorch and vs CUDA ONNX of the same precision, embedding error and
         timing aggregates -> <variant>/summary.json.
  logits  raw step-0 logits of a decoder graph on native ORT (CUDA or CPU) for chosen clips (precision diagnostics).
  regraph copy of a MatMulNBits decoder graph with another accuracy_level (same external data files).
Progress: JSON lines on stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HIDDEN = 2048


def emit(event: str, **fields) -> None:
    print(json.dumps({"event": event, "at": time.time(), **fields}, ensure_ascii=False), flush=True)


def write_json_atomic(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def prep(args) -> int:
    import onnxruntime as ort
    from export_lfm3_onnx import lfm3_audio_tokens
    from lfm3_onnx_parity import ENCODER_GRAPH, Frontend, append_jsonl, clip_rows, read_jsonl
    from representation_stitch import load_mono

    out = Path(args.out_dir)
    for sub in ("features", "embeddings"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows = clip_rows("dev300", args.limit)
    references = read_jsonl(Path(args.main) / "reference" / "hypotheses.jsonl")
    assets = json.loads(Path(args.assets).read_text(encoding="utf-8"))
    prefix, audio_token, suffix = assets["prompt"]["prefix"], assets["prompt"]["audioToken"], assets["prompt"]["suffix"]
    manifest = out / "manifest.jsonl"
    done = read_jsonl(manifest)
    frontend = Frontend(Path(args.main) / "encoder" / "asr-frontend.json")
    golden = frontend.golden_error()
    if golden > 1e-3:
        raise RuntimeError(f"numpy frontend differs from the Torch goldens by {golden}")
    ort.preload_dlls()
    # Same connector session as lfm3_onnx_parity.py (CUDA, 1 GiB arena cap).
    session = ort.InferenceSession(str(Path(args.main) / "encoder" / ENCODER_GRAPH), providers=[
        ("CUDAExecutionProvider", {"gpu_mem_limit": str(int(1.0 * 2**30)), "arena_extend_strategy": "kSameAsRequested"}),
        "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA execution provider unavailable")
    emit("prep-start", clips=len(rows), done=sum(row["clipId"] in done for row in rows), frontendGoldenMaxAbsDiff=golden)
    for index, row in enumerate(rows):
        if row["clipId"] in done:
            continue
        if args.stop_file and Path(args.stop_file).exists():
            emit("stopped", completed=len(done))
            return 3
        wave = load_mono(row["path"])
        features = frontend(wave).astype(np.float16)  # [64, F], exactly the connector input of the CUDA parity run
        count = lfm3_audio_tokens(len(wave))
        started = time.perf_counter()
        embeddings, _, lengths = session.run(["audio_embeddings", "encoder_features", "encoded_lengths"], {
            "features": features[None], "feature_lengths": np.array([features.shape[1]], np.int64),
            "audio_token_count": np.array([count], np.int64)})
        elapsed = time.perf_counter() - started
        if embeddings.shape != (count, HIDDEN):
            raise RuntimeError(f"{row['clipId']}: connector {embeddings.shape}, expected ({count}, {HIDDEN})")
        name = f"{index:03d}"
        (out / "features" / f"{name}.f16").write_bytes(features.astype("<f2").tobytes())
        (out / "embeddings" / f"{name}.f32").write_bytes(embeddings.astype("<f4").tobytes())
        record = {"clipId": row["clipId"], "index": index, "name": name, "duration": row["duration"], "samples": len(wave),
                  "melFrames": int(features.shape[1]), "audioTokens": count, "encodedLengths": int(lengths[0]),
                  "promptMatch": references[row["clipId"]]["promptIds"] == prefix + [audio_token] * count + suffix,
                  "cudaConnectorMs": round(elapsed * 1000, 2)}
        append_jsonl(manifest, record)
        done[row["clipId"]] = record
        emit("unit", stage="prep", done=len(done), total=len(rows), clip=row["clipId"])
    mismatched = [r["clipId"] for r in done.values() if not r["promptMatch"]]
    if mismatched:
        raise RuntimeError(f"{len(mismatched)} clips: browser prompt layout differs from the PyTorch reference prompt")
    emit("prep-done", clips=len(rows))
    return 0


def score(args) -> int:
    from lfm3_onnx_parity import clip_rows, read_jsonl, summarize

    variant = Path(args.variant_dir)
    rows = clip_rows("dev300", args.limit)
    browser = read_jsonl(variant / "hypotheses.jsonl")
    rows = [row for row in rows if row["clipId"] in browser]
    reference = read_jsonl(Path(args.main) / "reference" / "hypotheses.jsonl")
    cuda = read_jsonl(Path(args.main) / f"parity-{args.precision}" / "hypotheses.jsonl")
    hyp = {name: {row["clipId"]: source[row["clipId"]]["hypothesis"] for row in rows}
           for name, source in (("browser", browser), ("pytorch", reference), ("cuda", cuda))}
    totals = {name: summarize(rows, values) for name, values in hyp.items()}
    records = [browser[row["clipId"]] for row in rows]
    embeddings = [r["embedding"] for r in records if r.get("embedding")]
    timings = [r["timings"] for r in records]
    seconds = lambda key: [t[key] for t in timings if t.get(key) is not None]  # noqa: E731
    summary = {
        "variant": variant.name, "precision": args.precision, "clips": len(rows),
        "werPercent": totals["browser"]["werPercent"], "pytorchWerPercent": totals["pytorch"]["werPercent"],
        "cudaOnnxWerPercent": totals["cuda"]["werPercent"],
        "werDeltaVsPytorchPoints": totals["browser"]["werPercent"] - totals["pytorch"]["werPercent"],
        "werDeltaVsCudaOnnxPoints": totals["browser"]["werPercent"] - totals["cuda"]["werPercent"],
        "exactMatchVsPytorch": sum(hyp["browser"][c] == hyp["pytorch"][c] for c in hyp["browser"]) / len(rows),
        "exactMatchVsCudaOnnx": sum(hyp["browser"][c] == hyp["cuda"][c] for c in hyp["browser"]) / len(rows),
        "cudaOnnxExactMatchVsPytorch": sum(hyp["cuda"][c] == hyp["pytorch"][c] for c in hyp["browser"]) / len(rows),
        "totals": totals,
        "embedding": {"clips": len(embeddings), "maxAbs": max((e["maxAbs"] for e in embeddings), default=None),
                      "meanOfMaxAbs": statistics.mean(e["maxAbs"] for e in embeddings) if embeddings else None,
                      "minRowCosine": min((e["minRowCosine"] for e in embeddings), default=None),
                      "rowsMismatched": sum(not e["rowsMatch"] for e in embeddings)},
        "timing": {
            "connectorMs": {"mean": statistics.mean(seconds("connectorMs")), "median": statistics.median(seconds("connectorMs")),
                            "p90": sorted(seconds("connectorMs"))[int(0.9 * (len(seconds("connectorMs")) - 1))]} if seconds("connectorMs") else None,
            "prefillMs": {"mean": statistics.mean(seconds("prefillMs")), "median": statistics.median(seconds("prefillMs"))},
            "decodeTokensPerSecond": sum(seconds("decodeRuns")) / (sum(seconds("decodeMs")) / 1000),
            "totalMsPerClip": {"mean": statistics.mean(seconds("totalMs")), "median": statistics.median(seconds("totalMs")),
                               "p90": sorted(seconds("totalMs"))[int(0.9 * (len(seconds("totalMs")) - 1))]},
            "audioSeconds": sum(row["duration"] for row in rows),
            "realTimeFactor": sum(seconds("totalMs")) / 1000 / sum(row["duration"] for row in rows)},
        "differences": [{"clipId": c, "pytorch": hyp["pytorch"][c], "cuda": hyp["cuda"][c], "browser": hyp["browser"][c]}
                        for c in hyp["browser"] if hyp["browser"][c] != hyp["cuda"][c]][:25],
    }
    write_json_atomic(variant / "summary.json", summary)
    emit("score-done", **{k: summary[k] for k in ("variant", "clips", "werPercent", "werDeltaVsPytorchPoints",
                                                   "exactMatchVsPytorch", "exactMatchVsCudaOnnx")})
    return 0


def logits(args) -> int:
    """Raw step-0 decoder logits (full-prompt prefill, logits_to_keep = 1) from the CUDA connector embeddings, on native
    ORT: the same inputs the python-embeddings browser variant decodes. One file per clip: logits0-<name>.f32."""
    import onnxruntime as ort

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data_dir)
    manifest = {r["name"]: r for r in map(json.loads, (data / "manifest.jsonl").read_text(encoding="utf-8").splitlines()) if r}
    assets = json.loads(Path(args.assets).read_text(encoding="utf-8"))
    prefix, audio_token, suffix = assets["prompt"]["prefix"], assets["prompt"]["audioToken"], assets["prompt"]["suffix"]
    if args.provider == "cuda":
        ort.preload_dlls()
        providers = [("CUDAExecutionProvider", {"gpu_mem_limit": str(int(args.gpu_cap_gib * 2**30)),
                                                "arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    started = time.perf_counter()
    session = ort.InferenceSession(args.graph, providers=providers)
    emit("logits-session", provider=session.get_providers()[0], ms=round((time.perf_counter() - started) * 1000))
    if args.provider == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA execution provider unavailable")
    caches = [i.name for i in session.get_inputs() if i.name.startswith("past_")]
    for name in args.clips:
        clip = manifest[name]
        ids = prefix + [audio_token] * clip["audioTokens"] + suffix
        embeddings = np.fromfile(data / "embeddings" / f"{name}.f32", dtype="<f4").reshape(clip["audioTokens"], HIDDEN)
        feeds = {c: np.zeros((1, HIDDEN, 7), np.float16) if c.startswith("past_conv") else np.zeros((1, 4, 0, 128), np.float16) for c in caches}
        (values,) = session.run(["logits"], {**feeds, "input_ids": np.array([ids], np.int64),
                                             "attention_mask": np.ones((1, len(ids)), np.int64),
                                             "position_ids": np.arange(len(ids), dtype=np.int64)[None],
                                             "audio_features": embeddings, "audio_out_codes": np.zeros((0, 12), np.int64),
                                             "logits_to_keep": np.array([1], np.int64)})
        values.reshape(-1).astype("<f4").tofile(out / f"logits0-{name}.f32")
        emit("unit", stage="logits", clip=name, provider=args.provider)
    return 0


def regraph(args) -> int:
    """Copy of a MatMulNBits decoder graph with a different accuracy_level (graph only; the external data file names
    stay, so the copy loads the original data). accuracy_level 4 lets an EP quantize activations to int8."""
    import onnx

    model = onnx.load(args.graph, load_external_data=False)
    changed = 0
    for node in model.graph.node:
        if node.op_type == "MatMulNBits":
            for attribute in node.attribute:
                if attribute.name == "accuracy_level":
                    attribute.i = args.accuracy_level
                    changed += 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.out)
    # Native ORT resolves external data beside the graph: hard links (same volume, no copy) to the original files.
    locations = {entry.value for tensor in model.graph.initializer for entry in tensor.external_data if entry.key == "location"}
    for location in sorted(locations):
        target = Path(args.out).parent / location
        if not target.exists():
            os.link(Path(args.graph).parent / location, target)
    emit("regraph-done", out=args.out, nodes=changed, accuracyLevel=args.accuracy_level, linkedData=sorted(locations))
    return 0



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--main", required=True)
    p.add_argument("--assets", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--stop-file")
    s = sub.add_parser("score")
    s.add_argument("--variant-dir", required=True)
    s.add_argument("--main", required=True)
    s.add_argument("--precision", required=True)
    s.add_argument("--limit", type=int)
    g = sub.add_parser("logits")
    g.add_argument("--graph", required=True)
    g.add_argument("--data-dir", required=True)
    g.add_argument("--assets", required=True)
    g.add_argument("--out-dir", required=True)
    g.add_argument("--clips", nargs="+", required=True)
    g.add_argument("--provider", choices=["cuda", "cpu"], default="cuda")
    g.add_argument("--gpu-cap-gib", type=float, default=5.0)
    r = sub.add_parser("regraph")
    r.add_argument("--graph", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--accuracy-level", type=int, required=True)
    args = parser.parse_args()
    if args.command in {"prep", "score"}:
        checkout = os.environ.get("BABEL_EXPERIMENT")
        if not checkout or not (Path(checkout) / "scripts" / "lfm3_onnx_parity.py").is_file():
            parser.error("set BABEL_EXPERIMENT to the local corpus checkout")
        babel = Path(checkout).resolve()
        sys.path[:0] = [str(babel / "scripts"), str(babel / "scripts" / "distill_1gb")]
        os.chdir(babel)  # Corpus audio paths are relative to the checkout.
    return {"prep": prep, "score": score, "logits": logits, "regraph": regraph}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
