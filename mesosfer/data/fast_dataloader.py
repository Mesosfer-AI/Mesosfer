"""
Zero-bloat PyTorch GPU consumer for Pattern C (`.tok.bin + .tok.idx`).

Intentionally imports ONLY stdlib + torch (zero pyarrow, zero tiktoken, zero rustbpe).
Uses shared read-only mmap in Rust and writes directly into double-buffered pinned host
tensors (`int32` by default for ~4x lower PCIe HtoD traffic) guarded by CUDA events.
"""

import ctypes
from functools import lru_cache
import os
import sys

import torch


@lru_cache(maxsize=1)
def _load_rust_pretok_lib():
    if sys.platform == "win32":
        lib_name = "mesosfer_fastdata.dll"
    elif sys.platform == "darwin":
        lib_name = "libmesosfer_fastdata.dylib"
    else:
        lib_name = "libmesosfer_fastdata.so"

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    lib_path = os.path.join(repo_root, "tools", "fast_dataloader", "target", "release", lib_name)
    if not os.path.exists(lib_path):
        raise FileNotFoundError(
            f"Compiled Rust library not found at {lib_path}. "
            "Build it with: cargo build --release (inside tools/fast_dataloader/)"
        )

    lib = ctypes.CDLL(lib_path)
    if not hasattr(lib, "mesosfer_pretok_loader_new"):
        raise RuntimeError(
            f"Loaded {lib_path}, but symbol 'mesosfer_pretok_loader_new' is missing (stale build). "
            "Rebuild it with: cargo build --release (inside tools/fast_dataloader/)"
        )

    lib.mesosfer_pretok_loader_new.argtypes = [
        ctypes.c_char_p,   # dir_ptr
        ctypes.c_size_t,   # dir_len
        ctypes.c_int32,    # is_val
        ctypes.c_size_t,   # b
        ctypes.c_size_t,   # t
        ctypes.c_size_t,   # ddp_rank
        ctypes.c_size_t,   # ddp_world_size
        ctypes.c_uint64,   # resume_doc_cursor
        ctypes.c_uint64,   # resume_epoch
        ctypes.c_size_t,   # refill_batch_size
        ctypes.c_size_t,   # buffer_size
        ctypes.c_int64,    # shuffle_seed
    ]
    lib.mesosfer_pretok_loader_new.restype = ctypes.c_void_p

    for fn_name, ptr_type in [
        ("mesosfer_pretok_loader_next_batch_i32", ctypes.POINTER(ctypes.c_int32)),
        ("mesosfer_pretok_loader_next_batch_i64", ctypes.POINTER(ctypes.c_int64)),
    ]:
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p,
            ptr_type,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        fn.restype = ctypes.c_int32

    lib.mesosfer_pretok_loader_export_state.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.mesosfer_pretok_loader_export_state.restype = ctypes.c_int32

    lib.mesosfer_pretok_free_bytes.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    lib.mesosfer_pretok_free_bytes.restype = None

    lib.mesosfer_pretok_loader_import_state.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.mesosfer_pretok_loader_import_state.restype = ctypes.c_int32

    lib.mesosfer_pretok_loader_free.argtypes = [ctypes.c_void_p]
    lib.mesosfer_pretok_loader_free.restype = None
    return lib


class PretokDataLoader:
    """
    Zero-bloat, multi-GPU-ready PyTorch dataloader backed by Rust mmap + `.tok.bin/.tok.idx`.
    Each step writes packed `[B, T + 1]` tokens directly into pinned host memory, copies
    once over PCIe to `device`, and yields `(inputs, targets, state_dict)`.
    """

    def __init__(
        self,
        pretok_dir: str,
        B: int,
        T: int,
        split: str = "train",
        device: str = "cuda",
        ddp_rank: int = 0,
        ddp_world_size: int = 1,
        resume_doc_cursor: int = 0,
        resume_epoch: int = 1,
        refill_batch_size: int = 128,
        buffer_size: int = 5000,
        shuffle_seed: int = -1,
        dtype: torch.dtype = torch.int32,
    ):
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        if dtype not in (torch.int32, torch.int64):
            raise ValueError(f"dtype must be torch.int32 or torch.int64, got {dtype}")

        self.lib = _load_rust_pretok_lib()
        self.B = B
        self.T = T
        self.row_capacity = T + 1
        self.total_elems = B * self.row_capacity
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        self.dtype = dtype

        dir_bytes = os.path.abspath(pretok_dir).encode("utf-8")
        self._handle = self.lib.mesosfer_pretok_loader_new(
            dir_bytes,
            len(dir_bytes),
            1 if split == "val" else 0,
            B,
            T,
            ddp_rank,
            ddp_world_size,
            resume_doc_cursor,
            resume_epoch,
            refill_batch_size,
            buffer_size,
            shuffle_seed,
        )
        if not self._handle:
            raise RuntimeError(f"Failed to open PretokDataLoader at {pretok_dir}")

        c_elem_ptr = ctypes.POINTER(ctypes.c_int32 if dtype == torch.int32 else ctypes.c_int64)
        self._next_fn = (
            self.lib.mesosfer_pretok_loader_next_batch_i32
            if dtype == torch.int32
            else self.lib.mesosfer_pretok_loader_next_batch_i64
        )
        self._host_slots = [
            torch.empty((B, self.row_capacity), dtype=dtype, pin_memory=self.use_cuda)
            for _ in range(2)
        ]
        self._host_ptrs = [ctypes.cast(slot.data_ptr(), c_elem_ptr) for slot in self._host_slots]
        self._slot_events = [torch.cuda.Event(enable_timing=False) if self.use_cuda else None for _ in range(2)]
        self._slot_idx = 0
        self._gpu_row = torch.empty((B, self.row_capacity), dtype=dtype, device=self.device)
        self._gpu_inputs = torch.empty((B, T), dtype=dtype, device=self.device)
        self._gpu_targets = torch.empty((B, T), dtype=torch.int64, device=self.device)
        self._out_cursor = ctypes.c_uint64(0)
        self._out_epoch = ctypes.c_uint64(1)

    def __iter__(self):
        return self

    def __next__(self):
        if not self._handle:
            raise StopIteration

        s = self._slot_idx
        self._slot_idx ^= 1

        if self._slot_events[s] is not None:
            self._slot_events[s].synchronize()

        rc = self._next_fn(
            self._handle,
            self._host_ptrs[s],
            self.total_elems,
            ctypes.byref(self._out_cursor),
            ctypes.byref(self._out_epoch),
        )
        if rc != 0:
            raise RuntimeError(f"mesosfer_pretok_loader_next_batch failed with code {rc}")

        self._gpu_row.copy_(self._host_slots[s], non_blocking=self.use_cuda)
        if self._slot_events[s] is not None:
            self._slot_events[s].record()

        self._gpu_inputs.copy_(self._gpu_row[:, :-1])
        self._gpu_targets.copy_(self._gpu_row[:, 1:])
        return self._gpu_inputs, self._gpu_targets, {
            "doc_cursor": int(self._out_cursor.value),
            "epoch": int(self._out_epoch.value),
        }

    def save_state(self) -> bytes:
        ptr = ctypes.POINTER(ctypes.c_uint8)()
        length = ctypes.c_size_t(0)
        rc = self.lib.mesosfer_pretok_loader_export_state(
            self._handle, ctypes.byref(ptr), ctypes.byref(length)
        )
        if rc != 0:
            raise RuntimeError(f"export_state failed with code {rc}")
        try:
            return ctypes.string_at(ptr, length.value)
        finally:
            self.lib.mesosfer_pretok_free_bytes(ptr, length)

    def load_state(self, state_bytes: bytes) -> None:
        rc = self.lib.mesosfer_pretok_loader_import_state(
            self._handle, state_bytes, len(state_bytes)
        )
        if rc != 0:
            raise RuntimeError(f"import_state failed with code {rc}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.mesosfer_pretok_loader_free(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        self.close()
