"""
Unit and Pattern C integration tests for Mesosfer's int32 double-buffered dataloader,
dual-case env vars, and Rust Pattern C u32/val_ split support.

python -m pytest tests/test_dataloader_pattern_c.py -v
"""

import base64
import gc
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from mesosfer.data.dataloader import (
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from mesosfer.data.fast_dataloader import PretokDataLoader, _load_rust_pretok_lib
from mesosfer.eval.loss_eval import evaluate_bpb
from mesosfer.model.gpt import GPT, GPTConfig
from mesosfer.data.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
from mesosfer.utils import common
from scripts.data.pretokenize import _pretokenize_binary_path, pretokenize_directory


def _write_synthetic_corpus(raw_dir, docs_per_shard=20):
    os.makedirs(raw_dir, exist_ok=True)
    for idx in range(2):
        texts = [
            f"Train shard {idx} doc {i}: python -m pytest security audit 0xdeadbeef{i}."
            for i in range(docs_per_shard)
        ]
        # Include empty doc to confirm length>1 parity and notebook base64 blob
        texts[0] = ""
        texts[1] = (
            '{"cells":[{"outputs":[{"output_type":"display_data","data":{"image/png": "'
            + ("iVBORw0KGgoAAAANSUhEUg" * 20)
            + '"}}]}]} import torch'
        )
        pq.write_table(pa.Table.from_arrays([pa.array(texts)], names=["text"]), os.path.join(raw_dir, f"shard_{idx:05d}.parquet"), row_group_size=10)

    val_texts = [f"Held out val doc {i}: network packet analysis 192.168.1.{i}." for i in range(docs_per_shard)]
    pq.write_table(pa.Table.from_arrays([pa.array(val_texts)], names=["text"]), os.path.join(raw_dir, "val_shard.parquet"), row_group_size=10)


def _train_tiny_tokenizer():
    corpus = [
        "Train shard 0 doc 1: python -m pytest security audit 0xdeadbeef0.",
        "Held out val doc 1: network packet analysis 192.168.1.1.",
        "import torch <stripped> def scan_ports(host): return [22, 80, 443]",
    ] * 12
    return RustBPETokenizer.train_from_iterator(iter(corpus), 256 + len(SPECIAL_TOKENS) + 48)


def test_common_dual_case_env_vars(monkeypatch, tmp_path):
    monkeypatch.delenv("MESOSFER_BASE_DIR", raising=False)
    monkeypatch.delenv("mesosfer_BASE_DIR", raising=False)
    monkeypatch.setenv("MESOSFER_BASE_DIR", str(tmp_path / "upper"))
    assert common.get_base_dir() == str(tmp_path / "upper")

    monkeypatch.delenv("MESOSFER_BASE_DIR", raising=False)
    monkeypatch.setenv("mesosfer_BASE_DIR", str(tmp_path / "legacy"))
    assert common.get_base_dir() == str(tmp_path / "legacy")


def test_python_dataloader_int32_double_buffer_and_val_bpb(tmp_path):
    raw_dir = tmp_path / "raw_shards"
    _write_synthetic_corpus(str(raw_dir))
    tok = _train_tiny_tokenizer()
    bos = tok.get_bos_token_id()

    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer=tok, B=2, T=24, split="train", tokenizer_threads=2,
        tokenizer_batch_size=8, device="cpu", buffer_size=12, data_dir=str(raw_dir),
    )
    try:
        for _ in range(3):
            x, y, state = next(loader)
            assert x.dtype == torch.int32 and y.dtype == torch.int64
            assert x.is_contiguous() and y.is_contiguous()
            assert torch.all(x[:, 0] == bos)
            assert torch.equal(y[:, :-1], x[:, 1:].long())
            assert set(state.keys()) == {"pq_idx", "rg_idx", "epoch"}
    finally:
        loader.close()
        gc.collect()

    val_loader = tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer=tok, B=2, T=24, split="val", tokenizer_threads=2,
        tokenizer_batch_size=8, device="cpu", buffer_size=12, data_dir=str(raw_dir),
    )
    cfg = GPTConfig(sequence_len=24, vocab_size=tok.get_vocab_size(), n_layer=1, n_head=2, n_kv_head=2, n_embd=32, window_pattern="L", ve_layers=0)
    model = GPT(cfg)
    model.init_weights()
    token_bytes = torch.full((tok.get_vocab_size(),), 2, dtype=torch.int32)
    token_bytes[bos] = 0
    try:
        val_bpb, val_loss = evaluate_bpb(model, val_loader, steps=1, token_bytes=token_bytes)
        assert val_bpb > 0.0 and val_loss > 0.0
    finally:
        val_loader.close()
        gc.collect()


def test_pretokenize_val_prefix_oracle_and_snapshot_resume(tmp_path):
    if not os.path.exists(_pretokenize_binary_path()):
        pytest.skip("Compiled pretokenize binary not built")
    try:
        _load_rust_pretok_lib()
    except (FileNotFoundError, RuntimeError) as e:
        pytest.skip(str(e))

    raw_dir = tmp_path / "raw_shards"
    pretok_dir = tmp_path / "pretok_shards"
    _write_synthetic_corpus(str(raw_dir))
    tok = _train_tiny_tokenizer()
    bos = tok.get_bos_token_id()

    pretokenize_directory(str(raw_dir), str(pretok_dir), tokenizer=tok, threads=2, max_shards=1, include_val=True)
    assert (pretok_dir / "val_shard.tok.bin").exists()
    assert not (pretok_dir / "tokenizer.nctk.bin").exists()

    # Check bit-exact Oracle parity on held-out val_shard.parquet (sequential shuffle_seed=-1)
    py_val = tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer=tok, B=2, T=24, split="val", tokenizer_threads=2,
        tokenizer_batch_size=8, device="cpu", buffer_size=12, data_dir=str(raw_dir),
    )
    try:
        with PretokDataLoader(str(pretok_dir), B=2, T=24, split="val", device="cpu", buffer_size=12, shuffle_seed=-1, refill_batch_size=8) as rs_val:
            for _ in range(3):
                px, py = next(py_val)
                rx, ry, _ = next(rs_val)
                assert torch.equal(px, rx) and torch.equal(py, ry)
    finally:
        py_val.close()
        gc.collect()

    with PretokDataLoader(str(pretok_dir), B=2, T=24, split="train", device="cpu", buffer_size=12, shuffle_seed=42) as loader:
        for _ in range(3):
            x, y, state = next(loader)
            assert x.dtype == torch.int32 and y.dtype == torch.int64
            assert torch.all(x[:, 0] == bos)
            assert "doc_cursor" in state and "epoch" in state
        snap_b64 = base64.b64encode(loader.save_state()).decode("ascii")
        meta = json.loads(json.dumps({**state, "pretok_snapshot_b64": snap_b64}))
        exp_x, exp_y, _ = next(loader)
        exp_x, exp_y = exp_x.clone(), exp_y.clone()

    with PretokDataLoader(str(pretok_dir), B=2, T=24, split="train", device="cpu", buffer_size=12, shuffle_seed=42) as resumed:
        resumed.load_state(base64.b64decode(meta["pretok_snapshot_b64"]))
        rx, ry, _ = next(resumed)
        assert torch.equal(rx, exp_x) and torch.equal(ry, exp_y)
