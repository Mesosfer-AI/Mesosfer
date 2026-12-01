#!/usr/bin/env python3
"""Convert a Rust `mesosfer_train` checkpoint (`weights.bin` MSFW0001 + `meta.txt`)
into Mesosfer PyTorch checkpoint format (`model_<step>.pt` + `meta_<step>.json`).

Usage:
    python tools/rust_trainer/convert_to_pt.py \
        --rust-ckpt /path/to/step_046080 \
        --out-dir /path/to/base_checkpoints/d12_chinchilla_3b \
        --depth 12 --aspect-ratio 64 --head-dim 128 --n-kv-head 2 \
        --ve-layers 2 --window-pattern SSL --vocab-size 98304 --max-seq-len 8192

    python tools/rust_trainer/convert_to_pt.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mesosfer.model.gpt import GPT, GPTConfig, has_ve

PAD_VOCAB_TO = 64


def parse_meta_txt(meta_path: Path) -> dict[str, str]:
    meta: dict[str, str] = {}
    if not meta_path.is_file():
        return meta
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    return meta


def resolve_dims(
    depth: int,
    aspect_ratio: int,
    head_dim: int,
    n_kv_head_arg: int,
    vocab_real: int,
) -> tuple[int, int, int, int]:
    base_dim = depth * aspect_ratio
    n_embd = ((base_dim + head_dim - 1) // head_dim) * head_dim
    n_head = n_embd // head_dim
    if n_kv_head_arg == -1:
        n_kv_head = (n_head // 4) if (n_head >= 8 and n_head % 4 == 0) else n_head
    elif n_kv_head_arg == 0:
        n_kv_head = n_head
    else:
        n_kv_head = n_kv_head_arg
    assert n_head % n_kv_head == 0, f"n_head ({n_head}) must be divisible by n_kv_head ({n_kv_head})"
    vocab_pad = ((vocab_real + PAD_VOCAB_TO - 1) // PAD_VOCAB_TO) * PAD_VOCAB_TO
    return n_embd, n_head, n_kv_head, vocab_pad


def build_muon_shape_groups(
    n_layer: int,
    n_embd: int,
    n_head: int,
    n_kv_head: int,
    head_dim: int,
    ve_layers: int,
) -> list[tuple[tuple[int, int], list[str]]]:
    """Replicate exact `BTreeMap<(rows, cols), Vec<(layer, MatKind)>>` order in `model.rs`."""
    c = n_embd
    hq = n_head
    hkv = n_kv_head
    kv = hkv * head_dim
    by_shape: dict[tuple[int, int], list[str]] = defaultdict(list)
    for i in range(n_layer):
        by_shape[(hq * head_dim, c)].append(f"transformer.h.{i}.attn.c_q.weight")
        by_shape[(kv, c)].append(f"transformer.h.{i}.attn.c_k.weight")
        by_shape[(kv, c)].append(f"transformer.h.{i}.attn.c_v.weight")
        by_shape[(c, hq * head_dim)].append(f"transformer.h.{i}.attn.c_proj.weight")
        if has_ve(i, n_layer, ve_layers):
            by_shape[(hkv, 12)].append(f"transformer.h.{i}.attn.ve_gate.weight")
        by_shape[(4 * c, c)].append(f"transformer.h.{i}.mlp.c_fc.weight")
        by_shape[(c, 4 * c)].append(f"transformer.h.{i}.mlp.c_proj.weight")
    return sorted(by_shape.items(), key=lambda kv_item: kv_item[0])


def read_f32_tensor(f, expected_len: int, label: str) -> torch.Tensor:
    hdr = f.read(8)
    assert len(hdr) == 8, f"Unexpected EOF reading length for {label}"
    (n_elems,) = struct.unpack("<Q", hdr)
    assert n_elems == expected_len, f"{label}: expected {expected_len} floats, got {n_elems}"
    raw = f.read(n_elems * 4)
    assert len(raw) == n_elems * 4, f"Unexpected EOF reading {n_elems * 4} bytes for {label}"
    return torch.frombuffer(bytearray(raw), dtype=torch.float32)


def convert_rust_checkpoint(
    rust_ckpt_dir: Path,
    out_dir: Path,
    depth: int,
    aspect_ratio: int,
    head_dim: int,
    n_kv_head_arg: int,
    ve_layers: int,
    window_pattern: str,
    vocab_size: int,
    max_seq_len: int,
    emb_dtype: torch.dtype = torch.bfloat16,
    step_override: int | None = None,
    total_batch_size: int = 65536,
    device_batch_size: int = 2,
) -> tuple[Path, Path]:
    weights_path = rust_ckpt_dir / "weights.bin"
    assert weights_path.is_file(), f"Missing weights.bin in {rust_ckpt_dir}"
    meta_txt = parse_meta_txt(rust_ckpt_dir / "meta.txt")

    if "depth" in meta_txt:
        assert int(meta_txt["depth"]) == depth, f"meta.txt depth={meta_txt['depth']} != {depth}"
    if "vocab_real" in meta_txt:
        assert int(meta_txt["vocab_real"]) == vocab_size, (
            f"meta.txt vocab_real={meta_txt['vocab_real']} != {vocab_size}"
        )

    step = step_override if step_override is not None else int(meta_txt.get("step", "0"))
    raw_bpb = float(meta_txt["min_val_bpb"]) if "min_val_bpb" in meta_txt else None
    val_bpb = raw_bpb if (raw_bpb is not None and math.isfinite(raw_bpb)) else None

    n_embd, n_head, n_kv_head, vocab_pad = resolve_dims(
        depth, aspect_ratio, head_dim, n_kv_head_arg, vocab_size
    )
    kv_dim = n_kv_head * head_dim
    ve_indices = [i for i in range(depth) if has_ve(i, depth, ve_layers)]
    muon_groups = build_muon_shape_groups(depth, n_embd, n_head, n_kv_head, head_dim, ve_layers)

    state_dict: dict[str, torch.Tensor] = {}
    with weights_path.open("rb") as f:
        magic = f.read(8)
        assert magic == b"MSFW0001", f"Invalid weights.bin magic: {magic!r}"
        n_adam, n_muon = struct.unpack("<II", f.read(8))
        expected_adam = 5 + len(ve_indices)
        assert n_adam == expected_adam, f"Expected {expected_adam} AdamW groups, got {n_adam}"
        assert n_muon == len(muon_groups), f"Expected {len(muon_groups)} Muon groups, got {n_muon}"

        # AdamW groups in exact `model.rs:523-603` order
        state_dict["lm_head.weight"] = read_f32_tensor(f, vocab_pad * n_embd, "lm_head").view(
            vocab_pad, n_embd
        )
        state_dict["transformer.wte.weight"] = (
            read_f32_tensor(f, vocab_pad * n_embd, "wte").view(vocab_pad, n_embd).to(emb_dtype)
        )
        for layer_i in ve_indices:
            state_dict[f"value_embeds.{layer_i}.weight"] = (
                read_f32_tensor(f, vocab_pad * kv_dim, f"ve_{layer_i}")
                .view(vocab_pad, kv_dim)
                .to(emb_dtype)
            )
        state_dict["resid_lambdas"] = read_f32_tensor(f, depth, "resid_lambdas").view(depth)
        state_dict["x0_lambdas"] = read_f32_tensor(f, depth, "x0_lambdas").view(depth)
        smear = read_f32_tensor(f, 26, "smear_backout")
        state_dict["smear_gate.weight"] = smear[:24].clone().view(1, 24)
        state_dict["smear_lambda"] = smear[24:25].clone().view(1)
        state_dict["backout_lambda"] = smear[25:26].clone().view(1)

        # Muon groups in exact `BTreeMap<(rows, cols), ...>` order
        for (rows, cols), keys in muon_groups:
            k = len(keys)
            stacked = read_f32_tensor(f, k * rows * cols, f"muon_{rows}x{cols}").view(k, rows, cols)
            for slot, key in enumerate(keys):
                state_dict[key] = stacked[slot].clone()

        trailing = f.read(1)
        assert trailing == b"", f"Found trailing unread bytes in {weights_path}"

    # Verify exact key & shape match against `GPT(GPTConfig)` on meta device
    cfg = GPTConfig(
        sequence_len=max_seq_len,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=n_head,
        n_kv_head=n_kv_head,
        n_embd=n_embd,
        window_pattern=window_pattern.upper(),
        ve_layers=ve_layers,
        grad_checkpoint=False,
    )
    with torch.device("meta"):
        ref_sd = GPT(cfg).state_dict()
    missing = set(ref_sd.keys()) - set(state_dict.keys())
    unexpected = set(state_dict.keys()) - set(ref_sd.keys())
    assert not missing and not unexpected, f"Key mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
    for k, ref_t in ref_sd.items():
        assert tuple(state_dict[k].shape) == tuple(ref_t.shape), (
            f"Shape mismatch for {k}: got {tuple(state_dict[k].shape)}, expected {tuple(ref_t.shape)}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"model_{step:06d}.pt"
    meta_path = out_dir / f"meta_{step:06d}.json"

    batch_lr_scale = (total_batch_size / 524288.0) ** 0.5
    meta_json = {
        "step": step,
        "val_bpb": val_bpb,
        "max_seq_len": max_seq_len,
        "device_batch_size": device_batch_size,
        "total_batch_size": total_batch_size,
        "model_config": {
            "sequence_len": max_seq_len,
            "vocab_size": vocab_size,
            "n_layer": depth,
            "n_head": n_head,
            "n_kv_head": n_kv_head,
            "n_embd": n_embd,
            "window_pattern": window_pattern.upper(),
            "ve_layers": ve_layers,
            "grad_checkpoint": False,
        },
        "user_config": {
            "source_rust_checkpoint": str(rust_ckpt_dir),
            "embedding_lr": round(0.3 * batch_lr_scale, 6),
            "unembedding_lr": round(0.008 * batch_lr_scale, 6),
            "matrix_lr": round(0.02 * batch_lr_scale, 6),
            "total_batch_size": total_batch_size,
            "device_batch_size": device_batch_size,
            "max_seq_len": max_seq_len,
        },
    }

    tmp_model = model_path.with_suffix(".pt.tmp")
    torch.save(state_dict, tmp_model)
    os.replace(tmp_model, model_path)

    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta_json, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return model_path, meta_path


def run_self_test() -> None:
    """Synthesize a tiny MSFW0001 checkpoint with unique sentinels per tensor and verify roundtrip."""
    depth, aspect_ratio, head_dim, n_kv_head_arg = 4, 64, 128, 1
    ve_layers, vocab_size, max_seq_len, window_pattern = 1, 256, 64, "SSL"
    n_embd, n_head, n_kv_head, vocab_pad = resolve_dims(
        depth, aspect_ratio, head_dim, n_kv_head_arg, vocab_size
    )
    kv_dim = n_kv_head * head_dim
    ve_indices = [i for i in range(depth) if has_ve(i, depth, ve_layers)]
    muon_groups = build_muon_shape_groups(depth, n_embd, n_head, n_kv_head, head_dim, ve_layers)

    sentinels: dict[str, float] = {}
    val = 0.01

    def next_val(key: str) -> float:
        nonlocal val
        val += 0.002
        sentinels[key] = round(val, 6)
        return sentinels[key]

    with tempfile.TemporaryDirectory() as td:
        rust_dir = Path(td) / "step_000042"
        out_dir = Path(td) / "pt_out"
        rust_dir.mkdir(parents=True)

        with (rust_dir / "weights.bin").open("wb") as f:
            f.write(b"MSFW0001")
            f.write(struct.pack("<II", 5 + len(ve_indices), len(muon_groups)))

            def write_const(n: int, v: float) -> None:
                t = torch.full((n,), v, dtype=torch.float32)
                f.write(struct.pack("<Q", n))
                f.write(t.numpy().tobytes())

            write_const(vocab_pad * n_embd, next_val("lm_head.weight"))
            write_const(vocab_pad * n_embd, next_val("transformer.wte.weight"))
            for i in ve_indices:
                write_const(vocab_pad * kv_dim, next_val(f"value_embeds.{i}.weight"))
            write_const(depth, next_val("resid_lambdas"))
            write_const(depth, next_val("x0_lambdas"))

            sg_v = next_val("smear_gate.weight")
            sl_v = next_val("smear_lambda")
            bl_v = next_val("backout_lambda")
            smear_vec = torch.tensor([sg_v] * 24 + [sl_v, bl_v], dtype=torch.float32)
            f.write(struct.pack("<Q", 26))
            f.write(smear_vec.numpy().tobytes())

            for (rows, cols), keys in muon_groups:
                chunks = [torch.full((rows, cols), next_val(k), dtype=torch.float32) for k in keys]
                stacked = torch.stack(chunks, dim=0).contiguous()
                f.write(struct.pack("<Q", stacked.numel()))
                f.write(stacked.numpy().tobytes())

        (rust_dir / "meta.txt").write_text(
            f"step=42\nmin_val_bpb=1.234567\ndepth={depth}\nvocab_real={vocab_size}\nn_embd={n_embd}\nmax_seq_len={max_seq_len}\n",
            encoding="utf-8",
        )

        model_path, meta_path = convert_rust_checkpoint(
            rust_dir,
            out_dir,
            depth=depth,
            aspect_ratio=aspect_ratio,
            head_dim=head_dim,
            n_kv_head_arg=n_kv_head_arg,
            ve_layers=ve_layers,
            window_pattern=window_pattern,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            emb_dtype=torch.float32,
        )
        sd = torch.load(model_path, map_location="cpu")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["step"] == 42 and abs(meta["val_bpb"] - 1.234567) < 1e-6

        cfg = GPTConfig(**meta["model_config"])
        model = GPT(cfg)
        model.init_weights()
        model.load_state_dict(sd, strict=True, assign=True)
        model.eval()

        for k, expected_v in sentinels.items():
            actual_t = dict(model.named_parameters())[k]
            max_err = (actual_t.float() - expected_v).abs().max().item()
            assert max_err < 1e-6, f"Sentinel mismatch for {k}: max_err={max_err}"

        idx = torch.randint(0, vocab_size, (2, 16), dtype=torch.long)
        tgt = torch.randint(0, vocab_size, (2, 16), dtype=torch.long)
        with torch.no_grad():
            loss = model(idx, tgt)
        assert torch.isfinite(loss), f"Non-finite forward loss: {loss}"
        print(f"SELF_TEST_OK: verified {len(sentinels)} tensors, strict load, finite loss={loss.item():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Rust MSFW0001 checkpoint to PyTorch .pt")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic roundtrip self-test")
    parser.add_argument("--rust-ckpt", type=Path, help="Rust checkpoint step dir containing weights.bin")
    parser.add_argument("--out-dir", type=Path, help="Output directory for model_<step>.pt and meta_<step>.json")
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--aspect-ratio", type=int, default=64)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--n-kv-head", type=int, default=2)
    parser.add_argument("--ve-layers", type=int, default=2)
    parser.add_argument("--window-pattern", type=str, default="SSL")
    parser.add_argument("--vocab-size", type=int, default=98304)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--total-batch-size", type=int, default=65536)
    parser.add_argument("--device-batch-size", type=int, default=2)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--emb-dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.rust_ckpt or not args.out_dir:
        parser.error("--rust-ckpt and --out-dir are required unless --self-test is set")

    emb_dtype = torch.bfloat16 if args.emb_dtype == "bfloat16" else torch.float32
    model_path, meta_path = convert_rust_checkpoint(
        rust_ckpt_dir=args.rust_ckpt,
        out_dir=args.out_dir,
        depth=args.depth,
        aspect_ratio=args.aspect_ratio,
        head_dim=args.head_dim,
        n_kv_head_arg=args.n_kv_head,
        ve_layers=args.ve_layers,
        window_pattern=args.window_pattern,
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        emb_dtype=emb_dtype,
        step_override=args.step,
        total_batch_size=args.total_batch_size,
        device_batch_size=args.device_batch_size,
    )
    print(f"Converted {args.rust_ckpt} -> {model_path} ({model_path.stat().st_size / 1e6:.1f} MB) + {meta_path}")


if __name__ == "__main__":
    main()
