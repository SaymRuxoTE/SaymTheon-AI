#!/usr/bin/env python3
"""Builds a tiny but structurally valid GGUF file (llama arch, Q8_0 weights)
so the actual compiled runtime can be exercised end-to-end for a real
determinism test, without needing network access to a real model repo."""

import struct
import numpy as np

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3

# gguf metadata value types
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32 = range(7)
T_BOOL, T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = range(7, 13)

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8

# ---- tiny model dims (must satisfy the runtime's constraints) ----
HIDDEN = 64        # multiple of 32, divisible by n_heads
N_HEADS = 4
N_KV_HEADS = 2     # GQA: group = 2
HEAD_DIM = HIDDEN // N_HEADS   # 16
KV_DIM = N_KV_HEADS * HEAD_DIM  # 32, must be multiple of 32 -> ok
FFN = 64           # multiple of 32
N_LAYERS = 2
CTX = 32

rng = np.random.default_rng(1234)

buf = bytearray()

def w_u32(v): buf.extend(struct.pack('<I', v))
def w_u64(v): buf.extend(struct.pack('<Q', v))
def w_i32(v): buf.extend(struct.pack('<i', v))
def w_f32(v): buf.extend(struct.pack('<f', v))
def w_str(s):
    b = s.encode('utf-8')
    w_u64(len(b))
    buf.extend(b)

def kv_str(key, val):
    w_str(key); w_u32(T_STRING); w_str(val)

def kv_u32(key, val):
    w_str(key); w_u32(T_UINT32); w_u32(val)

def kv_f32(key, val):
    w_str(key); w_u32(T_FLOAT32); w_f32(val)

def kv_arr_str(key, arr):
    w_str(key); w_u32(T_ARRAY)
    w_u32(T_STRING); w_u64(len(arr))
    for s in arr:
        w_str(s)

def kv_bool(key, val):
    w_str(key); w_u32(T_BOOL)
    buf.extend(struct.pack('<B', 1 if val else 0))

def kv_u32val(key, val):
    w_str(key); w_u32(T_UINT32); w_u32(val)

# ---- vocabulary: byte-level GPT2-ish vocab, small ----
# We need enough tokens for the runtime; build a small byte vocab + a couple
# of merges + specials.
base_chars = [chr(c) for c in range(33, 127)]  # printable ASCII, matches bytes_to_unicode 'direct' range for these
vocab = list(base_chars)
# add a "Ġ" (space marker, U+0120) prefixed token and a few short words so BPE has something to do
vocab.append("Ġthe")
vocab.append("Ġcat")
vocab.append("Ġsat")
vocab.append("<s>")
vocab.append("</s>")
vocab.append("<unk>")
# pad vocab so hidden/vocab alignment isn't a concern for embedding row math (no constraint actually)
VOCAB = len(vocab)

BOS_ID = vocab.index("<s>")
EOS_ID = vocab.index("</s>")

merges = []  # keep empty; token_to_id direct hits will be used, encode() falls back to codepoints anyway

# ---- KV section ----
kv_items = []

def add_kv(builder):
    kv_items.append(builder)

# We must count kv entries -> build kv bytes separately then count
kv_buf = bytearray()
def kv_write(fn, *args):
    global kv_buf
    start = len(buf)
    fn(*args)
    kv_buf.extend(buf[start:])
    del buf[start:]

count = 0
kv_write(kv_str, "general.architecture", "llama"); count += 1
kv_write(kv_u32, "general.alignment", 32); count += 1
kv_write(kv_u32, "llama.block_count", N_LAYERS); count += 1
kv_write(kv_u32, "llama.embedding_length", HIDDEN); count += 1
kv_write(kv_u32, "llama.feed_forward_length", FFN); count += 1
kv_write(kv_u32, "llama.attention.head_count", N_HEADS); count += 1
kv_write(kv_u32, "llama.attention.head_count_kv", N_KV_HEADS); count += 1
kv_write(kv_u32, "llama.context_length", CTX); count += 1
kv_write(kv_f32, "llama.rope.freq_base", 10000.0); count += 1
kv_write(kv_str, "tokenizer.ggml.model", "gpt2"); count += 1
kv_write(kv_str, "tokenizer.ggml.pre", "smollm"); count += 1
kv_write(kv_bool, "tokenizer.ggml.add_bos_token", True); count += 1
kv_write(kv_u32val, "tokenizer.ggml.bos_token_id", BOS_ID); count += 1
kv_write(kv_u32val, "tokenizer.ggml.eos_token_id", EOS_ID); count += 1
kv_write(kv_arr_str, "tokenizer.ggml.tokens", vocab); count += 1
kv_write(kv_arr_str, "tokenizer.ggml.merges", merges); count += 1

KV_COUNT = count

# ---- Q8_0 quantization helper ----
def quantize_q8_0(row):
    """row: 1D float array, len multiple of 32. Returns bytes (scale f16 + 32 int8 per block)."""
    assert len(row) % 32 == 0
    out = bytearray()
    for b in range(0, len(row), 32):
        block = row[b:b+32].astype(np.float32)
        amax = np.max(np.abs(block))
        scale = (amax / 127.0) if amax > 0 else 1.0
        # fp16 encode of scale
        scale_f16 = np.float16(scale)
        qs = np.clip(np.round(block / scale if scale != 0 else block), -127, 127).astype(np.int8)
        out.extend(struct.pack('<e', float(scale_f16)))
        out.extend(qs.tobytes())
    return bytes(out)

def make_q8_tensor(dim0, dim1):
    """GGUF dims=[dim0, dim1] row-major over dim0 (contiguous), dim1 rows."""
    mat = rng.normal(0, 0.05, size=(dim1, dim0)).astype(np.float32)
    blob = bytearray()
    for r in range(dim1):
        blob.extend(quantize_q8_0(mat[r]))
    return bytes(blob)

def make_f32_tensor(n):
    vec = np.ones(n, dtype=np.float32) * 0.5  # simple stable norm weight
    return vec.tobytes()

# ---- tensor definitions ----
tensors = []  # (name, dims[list], ggml_type, data_bytes)

tensors.append(("token_embd.weight", [HIDDEN, VOCAB], GGML_TYPE_Q8_0, make_q8_tensor(HIDDEN, VOCAB)))

for l in range(N_LAYERS):
    p = f"blk.{l}."
    tensors.append((p+"attn_norm.weight", [HIDDEN], GGML_TYPE_F32, make_f32_tensor(HIDDEN)))
    tensors.append((p+"attn_q.weight", [HIDDEN, HIDDEN], GGML_TYPE_Q8_0, make_q8_tensor(HIDDEN, HIDDEN)))
    tensors.append((p+"attn_k.weight", [HIDDEN, KV_DIM], GGML_TYPE_Q8_0, make_q8_tensor(HIDDEN, KV_DIM)))
    tensors.append((p+"attn_v.weight", [HIDDEN, KV_DIM], GGML_TYPE_Q8_0, make_q8_tensor(HIDDEN, KV_DIM)))
    tensors.append((p+"attn_output.weight", [HIDDEN, HIDDEN], GGML_TYPE_Q8_0, make_q8_tensor(HIDDEN, HIDDEN)))
    tensors.append((p+"ffn_norm.weight", [HIDDEN], GGML_TYPE_F32, make_f32_tensor(HIDDEN)))
    tensors.append((p+"ffn_gate.weight", [HIDDEN, FFN], GGML_TYPE_Q8_0, make_q8_tensor(HIDDEN, FFN)))
    tensors.append((p+"ffn_up.weight", [HIDDEN, FFN], GGML_TYPE_Q8_0, make_q8_tensor(HIDDEN, FFN)))
    tensors.append((p+"ffn_down.weight", [FFN, HIDDEN], GGML_TYPE_Q8_0, make_q8_tensor(FFN, HIDDEN)))

tensors.append(("output_norm.weight", [HIDDEN], GGML_TYPE_F32, make_f32_tensor(HIDDEN)))
# tied embeddings: no output.weight tensor -> runtime uses token_embd.weight as LM head

TENSOR_COUNT = len(tensors)

# ---- assemble tensor-info section ----
ti_buf = bytearray()
offset = 0
alignment = 32
tensor_data_blobs = []

for name, dims, ggml_type, data in tensors:
    nb = name.encode('utf-8')
    ti_buf += struct.pack('<Q', len(nb))
    ti_buf += nb
    ti_buf += struct.pack('<I', len(dims))
    for d in dims:
        ti_buf += struct.pack('<Q', d)
    ti_buf += struct.pack('<I', ggml_type)
    # pad offset to alignment
    pad = (alignment - (offset % alignment)) % alignment
    offset += pad
    ti_buf += struct.pack('<Q', offset)
    tensor_data_blobs.append((pad, data))
    offset += len(data)

# ---- header ----
header = struct.pack('<IIQQ', GGUF_MAGIC, GGUF_VERSION, TENSOR_COUNT, KV_COUNT)

header_and_kv = header + bytes(kv_buf) + bytes(ti_buf)
header_end = len(header_and_kv)
data_offset = ((header_end + alignment - 1) // alignment) * alignment
pad_to_data = data_offset - header_end

out = bytearray()
out += header_and_kv
out += b'\x00' * pad_to_data

for pad, data in tensor_data_blobs:
    out += b'\x00' * pad
    out += data

with open('test_model.gguf', 'wb') as f:
    f.write(out)

print(f"Wrote test_model.gguf: {len(out)} bytes")
print(f"HIDDEN={HIDDEN} N_HEADS={N_HEADS} N_KV_HEADS={N_KV_HEADS} HEAD_DIM={HEAD_DIM} KV_DIM={KV_DIM} FFN={FFN} N_LAYERS={N_LAYERS} VOCAB={VOCAB}")
