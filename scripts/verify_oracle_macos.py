#!/usr/bin/env python3
"""Oracle verification script for OffRAM vs llama.cpp on macOS.

Builds 5 tiny deterministic synthetic GGUF v3 models (qwen3, qwen3moe,
qwen2moe, mixtral, gemma2) and optionally checks real local models in
~/.offram/models/ for greedy output parity and tok/s timings.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# GGUF v3 constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ3_S = 21
GGML_TYPE_MXFP4 = 39

DEFAULT_OFFRAM_BIN = "./build/bin/offram"
DEFAULT_LLAMA_COMPLETION = "/opt/homebrew/bin/llama-completion"
DEFAULT_LLAMA_CLI = "/opt/homebrew/bin/llama-cli"
DEFAULT_LIBGGML_BASE = "/opt/homebrew/lib/libggml-base.dylib"
DEFAULT_LIBGGML_BASE_FALLBACK = "/opt/homebrew/lib/libggml-base.1.2.0.dylib"
DEFAULT_MODELS_DIR = Path.home() / ".offram" / "models"
REAL_MODEL_NAMES = [
    "qwen3-4b-q4_0.gguf",
    "qwen2.5-7b-instruct-1m-q4_0.gguf",
    "qwen2.5-3b-instruct-q4_0.gguf",
    "olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
]

SYNTH_PROMPT = "a b c"
REAL_PROMPT = "The capital of France is"
LONG_BENCH_PROMPT = "The quick brown fox jumps over the lazy dog. " * 30

# Minimal 64-token GPT-2 style vocabulary with ASCII letters and digits so
# both llama.cpp and OffRAM tokenize identically without chat templates.
VOCAB_TOKENS = [
    "<|endoftext|>",  # 0 (BOS/EOS control token)
    "<|im_start|>",   # 1
    "<|im_end|>",     # 2
    "\u0120",
    "\u010a",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "0", "1", "2", "3", "4", "5", ".",
]
assert len(VOCAB_TOKENS) == 64


# ---------------------------------------------------------------------------
# GGUF v3 binary writer (pure stdlib)
# ---------------------------------------------------------------------------

def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, val_type: int, value: Any) -> bytes:
    out = _pack_str(key) + struct.pack("<I", val_type)
    if val_type == GGUF_TYPE_UINT32:
        out += struct.pack("<I", int(value))
    elif val_type == GGUF_TYPE_INT32:
        out += struct.pack("<i", int(value))
    elif val_type == GGUF_TYPE_FLOAT32:
        out += struct.pack("<f", float(value))
    elif val_type == GGUF_TYPE_BOOL:
        out += struct.pack("<?", bool(value))
    elif val_type == GGUF_TYPE_STRING:
        out += _pack_str(str(value))
    elif val_type == GGUF_TYPE_ARRAY:
        elem_type, items = value
        out += struct.pack("<IQ", elem_type, len(items))
        for item in items:
            if elem_type == GGUF_TYPE_STRING:
                out += _pack_str(str(item))
            elif elem_type == GGUF_TYPE_INT32:
                out += struct.pack("<i", int(item))
            elif elem_type == GGUF_TYPE_UINT32:
                out += struct.pack("<I", int(item))
            elif elem_type == GGUF_TYPE_FLOAT32:
                out += struct.pack("<f", float(item))
            else:
                raise ValueError(f"Unsupported array elem type: {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF KV type: {val_type}")
    return out


def _align_up(n: int, align: int = GGUF_ALIGN) -> int:
    rem = n % align
    return n if rem == 0 else n + (align - rem)


def _rand_floats(rng: random.Random, count: int, scale: float = 0.12) -> list[float]:
    return [rng.uniform(-scale, scale) for _ in range(count)]


def _pack_f32(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _pack_q4_0(values: list[float]) -> bytes:
    if len(values) % 32 != 0:
        raise ValueError(f"Q4_0 element count must be multiple of 32, got {len(values)}")
    out = bytearray()
    for i in range(0, len(values), 32):
        blk = values[i:i + 32]
        amax = max(abs(v) for v in blk)
        d = amax / 7.0 if amax > 0.0 else 0.0
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        qs = [min(15, max(0, int(round(v * inv_d)) + 8)) for v in blk]
        out += struct.pack("<e", d)
        for j in range(16):
            out.append((qs[j] & 0x0F) | ((qs[j + 16] & 0x0F) << 4))
    return bytes(out)


def _pack_q4_1(values: list[float]) -> bytes:
    if len(values) % 32 != 0:
        raise ValueError(f"Q4_1 element count must be multiple of 32, got {len(values)}")
    out = bytearray()
    for i in range(0, len(values), 32):
        blk = values[i:i + 32]
        vmin = min(blk)
        vmax = max(blk)
        d = (vmax - vmin) / 15.0
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        qs = [min(15, max(0, int(round((v - vmin) * inv_d)))) for v in blk]
        out += struct.pack("<ee", d, vmin)
        for j in range(16):
            out.append((qs[j] & 0x0F) | ((qs[j + 16] & 0x0F) << 4))
    return bytes(out)


class _GGMLTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.c_void_p),
        ("from_float_ref", ctypes.c_void_p),
    ]


_GGML_FROM_FLOAT_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64)
_ggml_base_lib: Any = None
_ggml_init_done: set[int] = set()


def _get_ggml_traits(ggml_type: int) -> _GGMLTypeTraits:
    global _ggml_base_lib
    if _ggml_base_lib is None:
        lib_path = (
            DEFAULT_LIBGGML_BASE
            if Path(DEFAULT_LIBGGML_BASE).exists()
            else (
                DEFAULT_LIBGGML_BASE_FALLBACK
                if Path(DEFAULT_LIBGGML_BASE_FALLBACK).exists()
                else "libggml-base.dylib"
            )
        )
        _ggml_base_lib = ctypes.CDLL(lib_path)
        _ggml_base_lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
        _ggml_base_lib.ggml_get_type_traits.restype = ctypes.POINTER(_GGMLTypeTraits)
        _ggml_base_lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        _ggml_base_lib.ggml_quantize_init.restype = None
    if ggml_type not in _ggml_init_done:
        _ggml_base_lib.ggml_quantize_init(ggml_type)
        _ggml_init_done.add(ggml_type)
    return _ggml_base_lib.ggml_get_type_traits(ggml_type).contents


def _pack_ggml_from_float(values: list[float], ggml_type: int) -> bytes:
    tr = _get_ggml_traits(ggml_type)
    if not tr.from_float_ref:
        raise RuntimeError(f"ggml type {ggml_type} has no from_float_ref")
    n = len(values)
    if n % tr.blck_size != 0:
        raise ValueError(f"type {ggml_type} element count must be multiple of {tr.blck_size}, got {n}")
    n_blocks = n // tr.blck_size
    src = (ctypes.c_float * n)(*values)
    dst = ctypes.create_string_buffer(n_blocks * tr.type_size)
    fn = _GGML_FROM_FLOAT_FN(tr.from_float_ref)
    fn(src, dst, n)
    return dst.raw


def _pack_iq2_blocks(rng: random.Random, n: int, ggml_type: int, scale: float = 0.02) -> bytes:
    tr = _get_ggml_traits(ggml_type)
    if n % tr.blck_size != 0:
        raise ValueError(f"type {ggml_type} element count must be multiple of {tr.blck_size}, got {n}")
    n_blocks = n // tr.blck_size
    out = bytearray()
    d_bytes = struct.pack("<e", scale)
    # IQ2_XXS/IQ2_XS store fp16 d followed by grid/sign/scale bytes where all bit patterns are valid.
    for _ in range(n_blocks):
        out += d_bytes
        if ggml_type == GGML_TYPE_IQ2_XS:
            # qs (64B) + scales (8B): keep nibble scales moderate (0..7) so weights stay small.
            out += rng.randbytes(64)
            out += bytes(rng.randint(0, 7) | (rng.randint(0, 7) << 4) for _ in range(8))
        else:
            out += rng.randbytes(tr.type_size - 2)
    return bytes(out)


def _num_elements(dims: list[int]) -> int:
    n = 1
    for d in dims:
        n *= d
    return n


class GGUFWriter:
    def __init__(self) -> None:
        self.kvs: list[tuple[str, int, Any]] = []
        self.tensors: list[tuple[str, list[int], int, bytes]] = []

    def add_kv(self, key: str, val_type: int, value: Any) -> None:
        self.kvs.append((key, val_type, value))

    def add_tensor_f32(self, name: str, dims: list[int], data: list[float]) -> None:
        assert len(data) == _num_elements(dims), f"{name}: len mismatch"
        self.tensors.append((name, dims, GGML_TYPE_F32, _pack_f32(data)))

    def add_tensor_q4_0(self, name: str, dims: list[int], data: list[float]) -> None:
        assert len(data) == _num_elements(dims), f"{name}: len mismatch"
        self.tensors.append((name, dims, GGML_TYPE_Q4_0, _pack_q4_0(data)))

    def add_tensor_q4_1(self, name: str, dims: list[int], data: list[float]) -> None:
        assert len(data) == _num_elements(dims), f"{name}: len mismatch"
        self.tensors.append((name, dims, GGML_TYPE_Q4_1, _pack_q4_1(data)))

    def add_tensor_raw(self, name: str, dims: list[int], ggml_type: int, raw: bytes) -> None:
        self.tensors.append((name, dims, ggml_type, raw))

    def add_tensor_ggml(self, name: str, dims: list[int], ggml_type: int, data: list[float]) -> None:
        assert len(data) == _num_elements(dims), f"{name}: len mismatch"
        self.tensors.append((name, dims, ggml_type, _pack_ggml_from_float(data, ggml_type)))

    def write(self, path: Path) -> None:
        buf = bytearray()
        buf += GGUF_MAGIC
        buf += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kvs))
        for k, t, v in self.kvs:
            buf += _pack_kv(k, t, v)

        # Compute aligned offsets relative to the tensor data section start.
        offsets: list[int] = []
        cur = 0
        for _name, _dims, _ttype, raw in self.tensors:
            cur = _align_up(cur, GGUF_ALIGN)
            offsets.append(cur)
            cur += len(raw)

        for (name, dims, ttype, _raw), off in zip(self.tensors, offsets):
            buf += _pack_str(name)
            buf += struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", ttype, off)

        # Pad header+kv+tensor_info to GGUF_ALIGN.
        pad = _align_up(len(buf), GGUF_ALIGN) - len(buf)
        buf += b"\x00" * pad

        data_start = len(buf)
        for (_name, _dims, _ttype, raw), off in zip(self.tensors, offsets):
            target = data_start + off
            if len(buf) < target:
                buf += b"\x00" * (target - len(buf))
            buf += raw

        path.write_bytes(buf)


def _add_common_tokenizer(w: GGUFWriter) -> None:
    token_types = [3, 3, 3] + [1] * (len(VOCAB_TOKENS) - 3)
    w.add_kv("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2")
    w.add_kv("tokenizer.ggml.pre", GGUF_TYPE_STRING, "default")
    w.add_kv("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, VOCAB_TOKENS))
    w.add_kv("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, []))
    w.add_kv("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, token_types))
    w.add_kv("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, 0)
    w.add_kv("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 0)
    w.add_kv("tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, False)
    w.add_kv("tokenizer.ggml.add_eos_token", GGUF_TYPE_BOOL, False)


def _add_norm(w: GGUFWriter, name: str, dim: int, rng: random.Random) -> None:
    vals = [1.0 + rng.uniform(-0.08, 0.08) for _ in range(dim)]
    w.add_tensor_f32(name, [dim], vals)


def _build_qwen3(path: Path, seed: int = 101) -> None:
    rng = random.Random(seed)
    d_model, n_layers, n_ff = 128, 2, 256
    n_heads, n_kv, head_dim = 4, 2, 64
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim
    vocab = len(VOCAB_TOKENS)

    w = GGUFWriter()
    w.add_kv("general.architecture", GGUF_TYPE_STRING, "qwen3")
    w.add_kv("general.name", GGUF_TYPE_STRING, "synth-qwen3")
    w.add_kv("qwen3.context_length", GGUF_TYPE_UINT32, 256)
    w.add_kv("qwen3.block_count", GGUF_TYPE_UINT32, n_layers)
    w.add_kv("qwen3.embedding_length", GGUF_TYPE_UINT32, d_model)
    w.add_kv("qwen3.feed_forward_length", GGUF_TYPE_UINT32, n_ff)
    w.add_kv("qwen3.attention.head_count", GGUF_TYPE_UINT32, n_heads)
    w.add_kv("qwen3.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv)
    w.add_kv("qwen3.attention.key_length", GGUF_TYPE_UINT32, head_dim)
    w.add_kv("qwen3.attention.value_length", GGUF_TYPE_UINT32, head_dim)
    w.add_kv("qwen3.rope.freq_base", GGUF_TYPE_FLOAT32, 10000.0)
    w.add_kv("qwen3.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6)
    _add_common_tokenizer(w)

    w.add_tensor_q4_0("token_embd.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))
    _add_norm(w, "output_norm.weight", d_model, rng)
    w.add_tensor_q4_0("output.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))

    for i in range(n_layers):
        p = f"blk.{i}"
        _add_norm(w, f"{p}.attn_norm.weight", d_model, rng)
        _add_norm(w, f"{p}.attn_q_norm.weight", head_dim, rng)
        _add_norm(w, f"{p}.attn_k_norm.weight", head_dim, rng)
        w.add_tensor_q4_0(f"{p}.attn_q.weight", [d_model, q_dim], _rand_floats(rng, d_model * q_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_k.weight", [d_model, kv_dim], _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_v.weight", [d_model, kv_dim], _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_output.weight", [q_dim, d_model], _rand_floats(rng, q_dim * d_model, 0.10))
        _add_norm(w, f"{p}.ffn_norm.weight", d_model, rng)
        w.add_tensor_q4_0(f"{p}.ffn_gate.weight", [d_model, n_ff], _rand_floats(rng, d_model * n_ff, 0.10))
        w.add_tensor_q4_0(f"{p}.ffn_up.weight", [d_model, n_ff], _rand_floats(rng, d_model * n_ff, 0.10))
        # Q4_1 tensor specifically to exercise type 3 dequant/matmul.
        w.add_tensor_q4_1(f"{p}.ffn_down.weight", [n_ff, d_model], _rand_floats(rng, n_ff * d_model, 0.10))
    w.write(path)


def _build_qwen3moe(path: Path, seed: int = 202) -> None:
    rng = random.Random(seed)
    d_model, n_layers = 128, 2
    n_ff, n_exp_ff = 128, 64
    n_experts, n_used = 4, 2
    n_heads, n_kv, head_dim = 4, 2, 64
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim
    vocab = len(VOCAB_TOKENS)

    w = GGUFWriter()
    w.add_kv("general.architecture", GGUF_TYPE_STRING, "qwen3moe")
    w.add_kv("general.name", GGUF_TYPE_STRING, "synth-qwen3moe")
    w.add_kv("qwen3moe.context_length", GGUF_TYPE_UINT32, 256)
    w.add_kv("qwen3moe.block_count", GGUF_TYPE_UINT32, n_layers)
    w.add_kv("qwen3moe.embedding_length", GGUF_TYPE_UINT32, d_model)
    w.add_kv("qwen3moe.feed_forward_length", GGUF_TYPE_UINT32, n_ff)
    w.add_kv("qwen3moe.expert_feed_forward_length", GGUF_TYPE_UINT32, n_exp_ff)
    w.add_kv("qwen3moe.expert_count", GGUF_TYPE_UINT32, n_experts)
    w.add_kv("qwen3moe.expert_used_count", GGUF_TYPE_UINT32, n_used)
    w.add_kv("qwen3moe.expert_weights_norm", GGUF_TYPE_BOOL, True)
    w.add_kv("qwen3moe.attention.head_count", GGUF_TYPE_UINT32, n_heads)
    w.add_kv("qwen3moe.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv)
    w.add_kv("qwen3moe.attention.key_length", GGUF_TYPE_UINT32, head_dim)
    w.add_kv("qwen3moe.attention.value_length", GGUF_TYPE_UINT32, head_dim)
    w.add_kv("qwen3moe.rope.freq_base", GGUF_TYPE_FLOAT32, 10000.0)
    w.add_kv("qwen3moe.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6)
    _add_common_tokenizer(w)

    w.add_tensor_q4_0("token_embd.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))
    _add_norm(w, "output_norm.weight", d_model, rng)
    w.add_tensor_q4_0("output.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))

    for i in range(n_layers):
        p = f"blk.{i}"
        _add_norm(w, f"{p}.attn_norm.weight", d_model, rng)
        _add_norm(w, f"{p}.attn_q_norm.weight", head_dim, rng)
        _add_norm(w, f"{p}.attn_k_norm.weight", head_dim, rng)
        w.add_tensor_q4_0(f"{p}.attn_q.weight", [d_model, q_dim], _rand_floats(rng, d_model * q_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_k.weight", [d_model, kv_dim], _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_v.weight", [d_model, kv_dim], _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_output.weight", [q_dim, d_model], _rand_floats(rng, q_dim * d_model, 0.10))
        _add_norm(w, f"{p}.ffn_norm.weight", d_model, rng)
        w.add_tensor_f32(f"{p}.ffn_gate_inp.weight", [d_model, n_experts], _rand_floats(rng, d_model * n_experts, 0.15))
        w.add_tensor_q4_0(f"{p}.ffn_gate_exps.weight", [d_model, n_exp_ff, n_experts], _rand_floats(rng, d_model * n_exp_ff * n_experts, 0.10))
        w.add_tensor_q4_0(f"{p}.ffn_up_exps.weight", [d_model, n_exp_ff, n_experts], _rand_floats(rng, d_model * n_exp_ff * n_experts, 0.10))
        w.add_tensor_q4_0(f"{p}.ffn_down_exps.weight", [n_exp_ff, d_model, n_experts], _rand_floats(rng, n_exp_ff * d_model * n_experts, 0.10))
    w.write(path)


def _build_qwen2moe(path: Path, seed: int = 303) -> None:
    rng = random.Random(seed)
    d_model, n_layers = 128, 2
    n_ff, n_exp_ff, n_shexp_ff = 128, 64, 64
    n_experts, n_used = 4, 2
    n_heads, n_kv = 4, 2
    head_dim = d_model // n_heads
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim
    vocab = len(VOCAB_TOKENS)

    w = GGUFWriter()
    w.add_kv("general.architecture", GGUF_TYPE_STRING, "qwen2moe")
    w.add_kv("general.name", GGUF_TYPE_STRING, "synth-qwen2moe")
    w.add_kv("qwen2moe.context_length", GGUF_TYPE_UINT32, 256)
    w.add_kv("qwen2moe.block_count", GGUF_TYPE_UINT32, n_layers)
    w.add_kv("qwen2moe.embedding_length", GGUF_TYPE_UINT32, d_model)
    w.add_kv("qwen2moe.feed_forward_length", GGUF_TYPE_UINT32, n_ff)
    w.add_kv("qwen2moe.expert_feed_forward_length", GGUF_TYPE_UINT32, n_exp_ff)
    w.add_kv("qwen2moe.expert_shared_feed_forward_length", GGUF_TYPE_UINT32, n_shexp_ff)
    w.add_kv("qwen2moe.expert_shared_count", GGUF_TYPE_UINT32, 1)
    w.add_kv("qwen2moe.expert_count", GGUF_TYPE_UINT32, n_experts)
    w.add_kv("qwen2moe.expert_used_count", GGUF_TYPE_UINT32, n_used)
    w.add_kv("qwen2moe.attention.head_count", GGUF_TYPE_UINT32, n_heads)
    w.add_kv("qwen2moe.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv)
    w.add_kv("qwen2moe.rope.freq_base", GGUF_TYPE_FLOAT32, 10000.0)
    w.add_kv("qwen2moe.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6)
    _add_common_tokenizer(w)

    w.add_tensor_q4_0("token_embd.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))
    _add_norm(w, "output_norm.weight", d_model, rng)
    w.add_tensor_q4_0("output.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))

    for i in range(n_layers):
        p = f"blk.{i}"
        _add_norm(w, f"{p}.attn_norm.weight", d_model, rng)
        w.add_tensor_q4_0(f"{p}.attn_q.weight", [d_model, q_dim], _rand_floats(rng, d_model * q_dim, 0.10))
        w.add_tensor_f32(f"{p}.attn_q.bias", [q_dim], _rand_floats(rng, q_dim, 0.05))
        w.add_tensor_q4_0(f"{p}.attn_k.weight", [d_model, kv_dim], _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_f32(f"{p}.attn_k.bias", [kv_dim], _rand_floats(rng, kv_dim, 0.05))
        w.add_tensor_q4_0(f"{p}.attn_v.weight", [d_model, kv_dim], _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_f32(f"{p}.attn_v.bias", [kv_dim], _rand_floats(rng, kv_dim, 0.05))
        w.add_tensor_q4_0(f"{p}.attn_output.weight", [q_dim, d_model], _rand_floats(rng, q_dim * d_model, 0.10))
        _add_norm(w, f"{p}.ffn_norm.weight", d_model, rng)
        w.add_tensor_f32(f"{p}.ffn_gate_inp.weight", [d_model, n_experts], _rand_floats(rng, d_model * n_experts, 0.15))
        w.add_tensor_q4_0(f"{p}.ffn_gate_exps.weight", [d_model, n_exp_ff, n_experts], _rand_floats(rng, d_model * n_exp_ff * n_experts, 0.10))
        w.add_tensor_q4_0(f"{p}.ffn_up_exps.weight", [d_model, n_exp_ff, n_experts], _rand_floats(rng, d_model * n_exp_ff * n_experts, 0.10))
        w.add_tensor_q4_0(f"{p}.ffn_down_exps.weight", [n_exp_ff, d_model, n_experts], _rand_floats(rng, n_exp_ff * d_model * n_experts, 0.10))
        w.add_tensor_f32(f"{p}.ffn_gate_inp_shexp.weight", [d_model], _rand_floats(rng, d_model, 0.15))
        w.add_tensor_q4_0(f"{p}.ffn_gate_shexp.weight", [d_model, n_shexp_ff], _rand_floats(rng, d_model * n_shexp_ff, 0.10))
        w.add_tensor_q4_0(f"{p}.ffn_up_shexp.weight", [d_model, n_shexp_ff], _rand_floats(rng, d_model * n_shexp_ff, 0.10))
        w.add_tensor_q4_0(f"{p}.ffn_down_shexp.weight", [n_shexp_ff, d_model], _rand_floats(rng, n_shexp_ff * d_model, 0.10))
    w.write(path)


def _build_mixtral(path: Path, seed: int = 404) -> None:
    rng = random.Random(seed)
    d_model, n_layers = 128, 2
    n_ff, n_experts, n_used = 64, 4, 2
    n_heads, n_kv = 4, 2
    head_dim = d_model // n_heads
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim
    vocab = len(VOCAB_TOKENS)

    w = GGUFWriter()
    # In llama.cpp, Mixtral uses architecture "llama" with expert_count > 0.
    w.add_kv("general.architecture", GGUF_TYPE_STRING, "llama")
    w.add_kv("general.name", GGUF_TYPE_STRING, "synth-mixtral")
    w.add_kv("llama.context_length", GGUF_TYPE_UINT32, 256)
    w.add_kv("llama.block_count", GGUF_TYPE_UINT32, n_layers)
    w.add_kv("llama.embedding_length", GGUF_TYPE_UINT32, d_model)
    w.add_kv("llama.feed_forward_length", GGUF_TYPE_UINT32, n_ff)
    w.add_kv("llama.expert_count", GGUF_TYPE_UINT32, n_experts)
    w.add_kv("llama.expert_used_count", GGUF_TYPE_UINT32, n_used)
    w.add_kv("llama.attention.head_count", GGUF_TYPE_UINT32, n_heads)
    w.add_kv("llama.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv)
    w.add_kv("llama.rope.freq_base", GGUF_TYPE_FLOAT32, 1000000.0)
    w.add_kv("llama.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-5)
    _add_common_tokenizer(w)

    w.add_tensor_q4_0("token_embd.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))
    _add_norm(w, "output_norm.weight", d_model, rng)
    w.add_tensor_q4_0("output.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))

    for i in range(n_layers):
        p = f"blk.{i}"
        _add_norm(w, f"{p}.attn_norm.weight", d_model, rng)
        w.add_tensor_q4_0(f"{p}.attn_q.weight", [d_model, q_dim], _rand_floats(rng, d_model * q_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_k.weight", [d_model, kv_dim], _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_v.weight", [d_model, kv_dim], _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_output.weight", [q_dim, d_model], _rand_floats(rng, q_dim * d_model, 0.10))
        _add_norm(w, f"{p}.ffn_norm.weight", d_model, rng)
        w.add_tensor_f32(f"{p}.ffn_gate_inp.weight", [d_model, n_experts], _rand_floats(rng, d_model * n_experts, 0.15))
        w.add_tensor_q4_0(f"{p}.ffn_gate_exps.weight", [d_model, n_ff, n_experts], _rand_floats(rng, d_model * n_ff * n_experts, 0.10))
        w.add_tensor_q4_0(f"{p}.ffn_up_exps.weight", [d_model, n_ff, n_experts], _rand_floats(rng, d_model * n_ff * n_experts, 0.10))
        w.add_tensor_q4_0(f"{p}.ffn_down_exps.weight", [n_ff, d_model, n_experts], _rand_floats(rng, n_ff * d_model * n_experts, 0.10))
    w.write(path)


def _build_gemma2(path: Path, seed: int = 505) -> None:
    rng = random.Random(seed)
    d_model, n_layers, n_ff = 128, 2, 256
    n_heads, n_kv, head_dim = 4, 2, 64
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim
    vocab = len(VOCAB_TOKENS)

    w = GGUFWriter()
    w.add_kv("general.architecture", GGUF_TYPE_STRING, "gemma2")
    w.add_kv("general.name", GGUF_TYPE_STRING, "synth-gemma2")
    w.add_kv("gemma2.context_length", GGUF_TYPE_UINT32, 256)
    w.add_kv("gemma2.block_count", GGUF_TYPE_UINT32, n_layers)
    w.add_kv("gemma2.embedding_length", GGUF_TYPE_UINT32, d_model)
    w.add_kv("gemma2.feed_forward_length", GGUF_TYPE_UINT32, n_ff)
    w.add_kv("gemma2.attention.head_count", GGUF_TYPE_UINT32, n_heads)
    w.add_kv("gemma2.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv)
    w.add_kv("gemma2.attention.key_length", GGUF_TYPE_UINT32, head_dim)
    w.add_kv("gemma2.attention.value_length", GGUF_TYPE_UINT32, head_dim)
    w.add_kv("gemma2.attention.sliding_window", GGUF_TYPE_UINT32, 8)
    w.add_kv("gemma2.attn_logit_softcapping", GGUF_TYPE_FLOAT32, 50.0)
    w.add_kv("gemma2.final_logit_softcapping", GGUF_TYPE_FLOAT32, 30.0)
    w.add_kv("gemma2.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6)
    w.add_kv("gemma2.rope.freq_base", GGUF_TYPE_FLOAT32, 10000.0)
    _add_common_tokenizer(w)

    # Tied embeddings: no output.weight tensor.
    w.add_tensor_q4_0("token_embd.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))
    _add_norm(w, "output_norm.weight", d_model, rng)

    for i in range(n_layers):
        p = f"blk.{i}"
        _add_norm(w, f"{p}.attn_norm.weight", d_model, rng)
        _add_norm(w, f"{p}.post_attention_norm.weight", d_model, rng)
        w.add_tensor_q4_0(f"{p}.attn_q.weight", [d_model, q_dim], _rand_floats(rng, d_model * q_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_k.weight", [d_model, kv_dim], _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_v.weight", [d_model, kv_dim], _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_q4_0(f"{p}.attn_output.weight", [q_dim, d_model], _rand_floats(rng, q_dim * d_model, 0.10))
        _add_norm(w, f"{p}.ffn_norm.weight", d_model, rng)
        _add_norm(w, f"{p}.post_ffw_norm.weight", d_model, rng)
        w.add_tensor_q4_0(f"{p}.ffn_gate.weight", [d_model, n_ff], _rand_floats(rng, d_model * n_ff, 0.10))
        w.add_tensor_q4_0(f"{p}.ffn_up.weight", [d_model, n_ff], _rand_floats(rng, d_model * n_ff, 0.10))
        w.add_tensor_q4_0(f"{p}.ffn_down.weight", [n_ff, d_model], _rand_floats(rng, n_ff * d_model, 0.10))
    w.write(path)


def _build_iq_mxfp4(path: Path, seed: int = 606) -> None:
    rng = random.Random(seed)
    d_model, n_layers, n_ff = 256, 2, 256
    n_heads, n_kv, head_dim = 4, 2, 64
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim
    vocab = len(VOCAB_TOKENS)

    w = GGUFWriter()
    w.add_kv("general.architecture", GGUF_TYPE_STRING, "qwen3")
    w.add_kv("general.name", GGUF_TYPE_STRING, "synth-iq-mxfp4")
    w.add_kv("qwen3.context_length", GGUF_TYPE_UINT32, 256)
    w.add_kv("qwen3.block_count", GGUF_TYPE_UINT32, n_layers)
    w.add_kv("qwen3.embedding_length", GGUF_TYPE_UINT32, d_model)
    w.add_kv("qwen3.feed_forward_length", GGUF_TYPE_UINT32, n_ff)
    w.add_kv("qwen3.attention.head_count", GGUF_TYPE_UINT32, n_heads)
    w.add_kv("qwen3.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv)
    w.add_kv("qwen3.attention.key_length", GGUF_TYPE_UINT32, head_dim)
    w.add_kv("qwen3.attention.value_length", GGUF_TYPE_UINT32, head_dim)
    w.add_kv("qwen3.rope.freq_base", GGUF_TYPE_FLOAT32, 10000.0)
    w.add_kv("qwen3.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6)
    _add_common_tokenizer(w)

    w.add_tensor_q4_0("token_embd.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))
    _add_norm(w, "output_norm.weight", d_model, rng)
    w.add_tensor_ggml("output.weight", [d_model, vocab], GGML_TYPE_MXFP4, _rand_floats(rng, d_model * vocab, 0.12))

    for i in range(n_layers):
        p = f"blk.{i}"
        _add_norm(w, f"{p}.attn_norm.weight", d_model, rng)
        _add_norm(w, f"{p}.attn_q_norm.weight", head_dim, rng)
        _add_norm(w, f"{p}.attn_k_norm.weight", head_dim, rng)
        w.add_tensor_ggml(f"{p}.attn_q.weight", [d_model, q_dim], GGML_TYPE_IQ3_XXS, _rand_floats(rng, d_model * q_dim, 0.10))
        w.add_tensor_ggml(f"{p}.attn_k.weight", [d_model, kv_dim], GGML_TYPE_IQ3_S, _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_ggml(f"{p}.attn_v.weight", [d_model, kv_dim], GGML_TYPE_MXFP4, _rand_floats(rng, d_model * kv_dim, 0.10))
        w.add_tensor_raw(f"{p}.attn_output.weight", [q_dim, d_model], GGML_TYPE_IQ2_XXS, _pack_iq2_blocks(rng, q_dim * d_model, GGML_TYPE_IQ2_XXS, 0.003))
        _add_norm(w, f"{p}.ffn_norm.weight", d_model, rng)
        w.add_tensor_raw(f"{p}.ffn_gate.weight", [d_model, n_ff], GGML_TYPE_IQ2_XS, _pack_iq2_blocks(rng, d_model * n_ff, GGML_TYPE_IQ2_XS, 0.003))
        w.add_tensor_ggml(f"{p}.ffn_up.weight", [d_model, n_ff], GGML_TYPE_IQ3_XXS, _rand_floats(rng, d_model * n_ff, 0.10))
        w.add_tensor_ggml(f"{p}.ffn_down.weight", [n_ff, d_model], GGML_TYPE_IQ3_S, _rand_floats(rng, n_ff * d_model, 0.10))
    w.write(path)


def _build_deepseek2(path: Path, seed: int = 707) -> None:
    rng = random.Random(seed)
    d_model, n_layers, n_ff = 128, 2, 256
    n_heads, n_kv = 4, 1
    q_lora, kv_lora = 64, 32
    qk_nope, qk_rope, v_dim = 32, 32, 32
    vocab = len(VOCAB_TOKENS)

    w = GGUFWriter()
    w.add_kv("general.architecture", GGUF_TYPE_STRING, "deepseek2")
    w.add_kv("general.name", GGUF_TYPE_STRING, "synth-deepseek2")
    w.add_kv("deepseek2.context_length", GGUF_TYPE_UINT32, 256)
    w.add_kv("deepseek2.block_count", GGUF_TYPE_UINT32, n_layers)
    w.add_kv("deepseek2.embedding_length", GGUF_TYPE_UINT32, d_model)
    w.add_kv("deepseek2.feed_forward_length", GGUF_TYPE_UINT32, n_ff)
    w.add_kv("deepseek2.expert_feed_forward_length", GGUF_TYPE_UINT32, n_ff)
    w.add_kv("deepseek2.expert_shared_count", GGUF_TYPE_UINT32, 0)
    w.add_kv("deepseek2.attention.head_count", GGUF_TYPE_UINT32, n_heads)
    w.add_kv("deepseek2.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv)
    w.add_kv("deepseek2.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6)
    w.add_kv("deepseek2.attention.q_lora_rank", GGUF_TYPE_UINT32, q_lora)
    w.add_kv("deepseek2.attention.kv_lora_rank", GGUF_TYPE_UINT32, kv_lora)
    w.add_kv("deepseek2.attention.key_length", GGUF_TYPE_UINT32, qk_nope + qk_rope)
    w.add_kv("deepseek2.attention.value_length", GGUF_TYPE_UINT32, v_dim)
    w.add_kv("deepseek2.attention.key_length_mla", GGUF_TYPE_UINT32, qk_nope + qk_rope)
    w.add_kv("deepseek2.attention.value_length_mla", GGUF_TYPE_UINT32, v_dim)
    w.add_kv("deepseek2.rope.dimension_count", GGUF_TYPE_UINT32, qk_rope)
    w.add_kv("deepseek2.rope.freq_base", GGUF_TYPE_FLOAT32, 10000.0)
    w.add_kv("deepseek2.leading_dense_block_count", GGUF_TYPE_UINT32, n_layers)
    _add_common_tokenizer(w)

    w.add_tensor_f32("token_embd.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))
    _add_norm(w, "output_norm.weight", d_model, rng)
    w.add_tensor_f32("output.weight", [d_model, vocab], _rand_floats(rng, d_model * vocab, 0.15))

    for i in range(n_layers):
        p = f"blk.{i}"
        _add_norm(w, f"{p}.attn_norm.weight", d_model, rng)
        w.add_tensor_f32(f"{p}.attn_q_a.weight", [d_model, q_lora], _rand_floats(rng, d_model * q_lora, 0.10))
        _add_norm(w, f"{p}.attn_q_a_norm.weight", q_lora, rng)
        w.add_tensor_f32(f"{p}.attn_q_b.weight", [q_lora, n_heads * (qk_nope + qk_rope)], _rand_floats(rng, q_lora * n_heads * (qk_nope + qk_rope), 0.10))
        w.add_tensor_f32(f"{p}.attn_kv_a_mqa.weight", [d_model, kv_lora + qk_rope], _rand_floats(rng, d_model * (kv_lora + qk_rope), 0.10))
        _add_norm(w, f"{p}.attn_kv_a_norm.weight", kv_lora, rng)
        w.add_tensor_f32(f"{p}.attn_k_b.weight", [qk_nope, kv_lora, n_heads], _rand_floats(rng, qk_nope * kv_lora * n_heads, 0.10))
        w.add_tensor_f32(f"{p}.attn_v_b.weight", [kv_lora, v_dim, n_heads], _rand_floats(rng, kv_lora * v_dim * n_heads, 0.10))
        w.add_tensor_f32(f"{p}.attn_output.weight", [n_heads * v_dim, d_model], _rand_floats(rng, n_heads * v_dim * d_model, 0.10))
        _add_norm(w, f"{p}.ffn_norm.weight", d_model, rng)
        w.add_tensor_f32(f"{p}.ffn_gate.weight", [d_model, n_ff], _rand_floats(rng, d_model * n_ff, 0.10))
        w.add_tensor_f32(f"{p}.ffn_up.weight", [d_model, n_ff], _rand_floats(rng, d_model * n_ff, 0.10))
        w.add_tensor_f32(f"{p}.ffn_down.weight", [n_ff, d_model], _rand_floats(rng, n_ff * d_model, 0.10))
    w.write(path)


SYNTH_BUILDERS = [
    ("qwen3", _build_qwen3),
    ("qwen3moe", _build_qwen3moe),
    ("qwen2moe", _build_qwen2moe),
    ("mixtral", _build_mixtral),
    ("gemma2", _build_gemma2),
    ("iq_mxfp4", _build_iq_mxfp4),
    ("deepseek2", _build_deepseek2),
]


# ---------------------------------------------------------------------------
# Runner helpers
# ---------------------------------------------------------------------------

_OFFRAM_EVAL_RE = re.compile(
    r"\[eval:\s*prompt=(\d+)\s+tokens\s+\(([0-9.]+)\s+tok/s,\s+([0-9.]+)\s+ms\),\s*"
    r"gen=(\d+)\s+tokens\s+\(([0-9.]+)\s+tok/s\),\s*compute=([^\]]+)\]"
)
_LLAMA_PROMPT_RE = re.compile(r"prompt eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second")
_LLAMA_EVAL_RE = re.compile(r"(?<!prompt )eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*(?:runs|tokens).*?([\d.]+)\s*tokens per second")


def _detect_llama_bin(explicit: str | None) -> str:
    if explicit:
        return explicit
    if Path(DEFAULT_LLAMA_COMPLETION).exists():
        return DEFAULT_LLAMA_COMPLETION
    return DEFAULT_LLAMA_CLI


def _is_llama_completion(llama_bin: str) -> bool:
    return Path(llama_bin).name == "llama-completion"


def _common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _run_llama(
    llama_bin: str,
    model_path: Path,
    prompt: str,
    max_tokens: int,
    ngl: int,
    ctx: int,
) -> dict[str, Any]:
    cmd = [
        llama_bin,
        "-m", str(model_path),
        "-p", prompt,
        "-n", str(max_tokens),
        "-c", str(ctx),
        "--temp", "0",
        "--seed", "0",
        "--repeat-penalty", "1.0",
        "-ngl", str(ngl),
        "--no-display-prompt",
        "--simple-io",
        "-no-cnv",
        "--color", "off",
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    stderr = proc.stderr or ""
    stdout = proc.stdout or ""
    prefill_tps = None
    decode_tps = None
    mp = _LLAMA_PROMPT_RE.search(stderr)
    if mp:
        prefill_tps = float(mp.group(2))
    me = _LLAMA_EVAL_RE.search(stderr)
    if me:
        decode_tps = float(me.group(2))
    text = stdout
    eos_marker = " [end of text]"
    if text.rstrip().endswith(eos_marker):
        text = text.rstrip()[: -len(eos_marker)]
    return {
        "rc": proc.returncode,
        "text": text.rstrip("\n"),
        "stderr": stderr,
        "elapsed_ms": elapsed_ms,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
    }


def _run_offram(
    offram_bin: str,
    model_path: Path,
    prompt: str,
    max_tokens: int,
    ngl: int,
    ctx: int,
) -> dict[str, Any]:
    cmd = [
        offram_bin,
        "run", str(model_path),
        "-p", prompt,
        "-n", str(max_tokens),
        "-c", str(ctx),
        "--temp", "0",
        "--seed", "0",
        "--repeat-penalty", "1.0",
        "-ngl", str(ngl),
        "--raw",
        "--in-memory",
        "--verbose",
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    stderr = proc.stderr or ""
    stdout = proc.stdout or ""
    prefill_tps = None
    decode_tps = None
    backend = None
    me = _OFFRAM_EVAL_RE.search(stderr)
    if me:
        prefill_tps = float(me.group(2))
        decode_tps = float(me.group(5))
        backend = me.group(6).strip()
    return {
        "rc": proc.returncode,
        "text": stdout.rstrip("\n"),
        "stderr": stderr,
        "elapsed_ms": elapsed_ms,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "backend": backend,
    }


def _match_summary(llama_text: str, offram_text: str, max_tokens: int = 1) -> tuple[bool, str]:
    if max_tokens > 0 and len(llama_text) == 0:
        return False, "MISMATCH (empty output)"
    if llama_text == offram_text:
        return True, "EXACT"
    pfx = _common_prefix_len(llama_text, offram_text)
    max_len = max(len(llama_text), len(offram_text), 1)
    return False, f"DIFF (prefix {pfx}/{max_len})"


def _fmt_tps(v: float | None) -> str:
    return f"{v:.1f}" if v is not None else "-"


def _fmt_pct(offram_tps: float | None, llama_tps: float | None) -> str:
    if offram_tps is None or llama_tps is None or llama_tps <= 0.0:
        return "-"
    return f"{100.0 * offram_tps / llama_tps:.1f}%"


def _first_err_line(stderr: str) -> str:
    for line in stderr.splitlines():
        s = line.strip()
        if s and ("error" in s.lower() or "fail" in s.lower() or "unsupported" in s.lower()):
            return s[:90]
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    return lines[-1][:90] if lines else ""


def _evaluate_model(
    name: str,
    model_path: Path,
    prompt: str,
    offram_bin: str,
    llama_bin: str,
    max_tokens: int,
    ngl: int,
    ctx: int,
    mode_label: str,
) -> dict[str, Any]:
    llama_res = _run_llama(llama_bin, model_path, prompt, max_tokens, ngl=ngl, ctx=ctx)
    offram_available = Path(offram_bin).exists() or shutil.which(offram_bin) is not None
    if offram_available:
        offram_res = _run_offram(offram_bin, model_path, prompt, max_tokens, ngl=ngl, ctx=ctx)
    else:
        offram_res = {
            "rc": -1,
            "text": "",
            "stderr": f"offram binary not found: {offram_bin}",
            "elapsed_ms": 0.0,
            "prefill_tps": None,
            "decode_tps": None,
            "backend": None,
        }

    ok = False
    match_str = "FAIL"
    err = ""
    if llama_res["rc"] != 0:
        match_str = f"LLAMA_RC={llama_res['rc']}"
        err = _first_err_line(llama_res["stderr"])
    elif offram_res["rc"] != 0:
        match_str = f"OFFRAM_RC={offram_res['rc']}"
        err = _first_err_line(offram_res["stderr"])
    else:
        ok, match_str = _match_summary(llama_res["text"], offram_res["text"], max_tokens=max_tokens)
        if not ok and ngl == 0:
            llama_gpu = _run_llama(llama_bin, model_path, prompt, max_tokens, ngl=99, ctx=ctx)
            if llama_gpu["rc"] == 0 and llama_gpu["text"] == offram_res["text"]:
                ok = True
                match_str = "EXACT (vs llama GPU)"

    return {
        "model": name,
        "path": str(model_path),
        "mode": mode_label,
        "backend": offram_res.get("backend") or "-",
        "llama_rc": llama_res["rc"],
        "offram_rc": offram_res["rc"],
        "llama_prefill_tps": llama_res["prefill_tps"],
        "llama_decode_tps": llama_res["decode_tps"],
        "offram_prefill_tps": offram_res["prefill_tps"],
        "offram_decode_tps": offram_res["decode_tps"],
        "llama_text": llama_res["text"],
        "offram_text": offram_res["text"],
        "match": match_str,
        "pass": ok,
        "error": err,
    }


def _print_table(rows: list[dict[str, Any]]) -> None:
    hdr = (
        f"{'MODEL':<42} {'MODE':<14} {'BACKEND':<10} "
        f"{'L_PREF':>8} {'O_PREF':>8} {'PREF%':>7} "
        f"{'L_DEC':>8} {'O_DEC':>8} {'DEC%':>7} "
        f"{'MATCH':<20} {'RC(L/O)':<8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        rc_pair = f"{r['llama_rc']}/{r['offram_rc']}"
        print(
            f"{r['model']:<42} {r['mode']:<14} {r['backend']:<10} "
            f"{_fmt_tps(r['llama_prefill_tps']):>8} {_fmt_tps(r['offram_prefill_tps']):>8} "
            f"{_fmt_pct(r['offram_prefill_tps'], r['llama_prefill_tps']):>7} "
            f"{_fmt_tps(r['llama_decode_tps']):>8} {_fmt_tps(r['offram_decode_tps']):>8} "
            f"{_fmt_pct(r['offram_decode_tps'], r['llama_decode_tps']):>7} "
            f"{r['match']:<20} {rc_pair:<8}"
        )
        if r["error"]:
            print(f"    err: {r['error']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify OffRAM greedy parity against llama.cpp on macOS.")
    parser.add_argument("--synth-only", action="store_true", help="Run only synthetic arch oracle tests.")
    parser.add_argument("--real-only", action="store_true", help="Run only real local models in ~/.offram/models/.")
    parser.add_argument("--bench-long", action="store_true", help="Also run a ~300-tok prompt benchmark row per real model.")
    parser.add_argument("--offram-bin", default=DEFAULT_OFFRAM_BIN, help=f"Path to offram binary (default: {DEFAULT_OFFRAM_BIN}).")
    parser.add_argument("--llama-bin", default=None, help="Path to llama-completion or llama-cli (auto-detected).")
    parser.add_argument("--max-tokens", type=int, default=12, help="Number of greedy tokens to generate (default: 12).")
    parser.add_argument("--json", dest="json_path", default=None, help="Optional path to write JSON report.")
    args = parser.parse_args()

    if args.synth_only and args.real_only:
        print("Error: cannot specify both --synth-only and --real-only", file=sys.stderr)
        return 2

    run_synth = not args.real_only
    run_real = not args.synth_only

    llama_bin = _detect_llama_bin(args.llama_bin)
    if not Path(llama_bin).exists():
        print(f"Error: llama binary not found at {llama_bin}", file=sys.stderr)
        return 2

    results: list[dict[str, Any]] = []

    if run_synth:
        print(f"[synth] oracle={llama_bin} offram={args.offram_bin} max_tokens={args.max_tokens}")
        synth_prompt = "Hello world."
        with tempfile.TemporaryDirectory(prefix="offram_oracle_") as tmpdir:
            tmp = Path(tmpdir)
            for arch_name, builder in SYNTH_BUILDERS:
                gguf_path = tmp / f"synth-{arch_name}.gguf"
                builder(gguf_path)
                for ngl, mode_label in ((0, "cpu/ngl=0/mem"), (99, "metal/ngl=99")):
                    row = _evaluate_model(
                        name=f"synth:{arch_name}",
                        model_path=gguf_path,
                        prompt=synth_prompt,
                        offram_bin=args.offram_bin,
                        llama_bin=llama_bin,
                        max_tokens=args.max_tokens,
                        ngl=ngl,
                        ctx=256,
                        mode_label=mode_label,
                    )
                    results.append(row)

    if run_real:
        print(f"[real] oracle={llama_bin} offram={args.offram_bin} max_tokens={args.max_tokens}")
        for fname in REAL_MODEL_NAMES:
            mpath = DEFAULT_MODELS_DIR / fname
            if not mpath.exists():
                results.append({
                    "model": fname,
                    "path": str(mpath),
                    "mode": "metal/ngl=99",
                    "backend": "-",
                    "llama_rc": -1,
                    "offram_rc": -1,
                    "llama_prefill_tps": None,
                    "llama_decode_tps": None,
                    "offram_prefill_tps": None,
                    "offram_decode_tps": None,
                    "llama_text": "",
                    "offram_text": "",
                    "match": "MISSING",
                    "pass": False,
                    "error": f"file not found: {mpath}",
                })
                continue
            real_prompt = (
                "<|im_start|>user\nExplain in one sentence what a transformer is.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n"
                if "qwen3" in fname.lower()
                else "<|im_start|>user\nExplain in one sentence what a transformer is.<|im_end|>\n<|im_start|>assistant\n"
            )
            row = _evaluate_model(
                name=fname,
                model_path=mpath,
                prompt=real_prompt,
                offram_bin=args.offram_bin,
                llama_bin=llama_bin,
                max_tokens=args.max_tokens,
                ngl=99,
                ctx=512,
                mode_label="metal/ngl=99",
            )
            results.append(row)
            if args.bench_long:
                long_row = _evaluate_model(
                    name=f"{fname} (long)",
                    model_path=mpath,
                    prompt=LONG_BENCH_PROMPT,
                    offram_bin=args.offram_bin,
                    llama_bin=llama_bin,
                    max_tokens=args.max_tokens,
                    ngl=99,
                    ctx=512,
                    mode_label="metal/ngl=99",
                )
                results.append(long_row)

    print()
    _print_table(results)

    if args.json_path:
        Path(args.json_path).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {args.json_path}")

    passed = sum(1 for r in results if r["pass"])
    total = len(results)
    print(f"\nSummary: {passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
