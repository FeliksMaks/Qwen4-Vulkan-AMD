#!/usr/bin/env python3
"""Convert dflash-Qwen4-35B-A3B-Q8_0.gguf into Carnelian DF2P pack format (qwen4-dflash2-q8.df2p).

Copies every Q8_0 linear matrix and F32 norm/conv_base byte-for-byte from the GGUF.
Dequantizes the two Q8_0 selector codebooks and writes them as either Q4_0 (default,
matching Carnelian's --q4_0-selector) or BF16.
"""
import argparse
import struct
import sys
import numpy as np


def read_gguf(path):
    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", f"not GGUF: {magic}"

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if n > 64:
                    if et in (0, 1, 7):
                        f.seek(n, 1)
                    elif et in (2, 3):
                        f.seek(2 * n, 1)
                    elif et in (4, 5, 6):
                        f.seek(4 * n, 1)
                    elif et in (10, 11, 12):
                        f.seek(8 * n, 1)
                    elif et == 8:
                        for _ in range(n):
                            rstr()
                    return None
                return [rval(et) for _ in range(n)]
            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            return struct.unpack(fmts[t], f.read(struct.calcsize(fmts[t])))[0]

        meta = {}
        for _ in range(nkv):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            meta[k] = rval(t)

        tensors = {}
        for _ in range(nt):
            nm = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors[nm] = (tt, dims, off)

        align = int(meta.get("general.alignment", 32) or 32)
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
    return meta, tensors, data_start


def dequant_q8_0(raw_bytes, rows, cols):
    assert cols % 32 == 0
    nb = cols // 32
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(rows, nb, 34)
    d = arr[..., :2].copy().view(np.float16).astype(np.float32)  # (rows, nb, 1)
    q = arr[..., 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(rows, cols)


def quant_q4_0(w):
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32).astype(np.float32)
    idx = np.abs(b).argmax(axis=-1)
    mx = np.take_along_axis(b, idx[..., None], axis=-1)[..., 0]
    d = mx / np.float32(-8.0)
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0).astype(np.float32)
    q = np.minimum(15, (b * inv[..., None] + np.float32(8.5)).astype(np.int32)).astype(np.uint8)
    out = np.empty((rows, cols // 32, 18), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return out.tobytes()


def f32_to_bf16_bytes(w):
    u = w.astype(np.float32).view(np.uint32)
    rounding = ((u >> 16) & 1) + np.uint32(0x7FFF)
    return ((u + rounding) >> 16).astype(np.uint16).tobytes()


def tensor_nbytes(tt, dims):
    ne = int(np.prod(dims))
    if tt == 0:
        return ne * 4
    if tt == 8:
        assert ne % 32 == 0
        return (ne // 32) * 34
    raise ValueError(f"unsupported ggml type {tt} for dims {dims}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("--codebook", choices=("q4_0", "bf16"), default="q4_0")
    args = ap.parse_args()

    meta, ts, ds = read_gguf(args.gguf)
    L = int(meta["dflash.block_count"])
    N = int(meta["dflash.embedding_length"])
    I = int(meta["dflash.feed_forward_length"])
    NH = int(meta["dflash.attention.head_count"])
    NKV = int(meta["dflash.attention.head_count_kv"])
    HD = int(meta["dflash.attention.key_length"])
    WIN = int(meta["dflash.attention.sliding_window"])
    THETA = meta["dflash.rope.freq_base"]
    EPS = meta["dflash.attention.layer_norm_rms_epsilon"]
    BLK = int(meta["dflash.block_size"])
    CG = int(meta["dflash.conv_group_size"])
    CK = int(meta["dflash.conv_kernel_size"])
    MASK = int(meta["tokenizer.ggml.mask_token_id"])
    RANK = int(meta["dflash.selector_rank"])
    TOPK = int(meta["dflash.selector_top_k"])
    raw_taps = [int(x) for x in meta["dflash.target_layers"]]
    # GGUF stores 1-indexed target_layers ([20,24,28,32,36]) for Qwen4 block-input tap ([19,23,27,31,35])
    taps = [t - 1 for t in raw_taps]
    vocab = int(ts["selector_predecessor.weight"][1][1])

    mapping = [
        ("fc.weight", "fc.weight", "mat"),
        ("enc.output_norm.weight", "hidden_norm.weight", "vec"),
        ("output_norm.weight", "norm.weight", "vec"),
    ]
    for l in range(L):
        gp, dp = f"blk.{l}.", f"layers.{l}."
        for gn, dn in (
            ("attn_q.weight", "self_attn.q_proj.weight"),
            ("attn_k.weight", "self_attn.k_proj.weight"),
            ("attn_v.weight", "self_attn.v_proj.weight"),
            ("attn_output.weight", "self_attn.o_proj.weight"),
            ("ffn_gate.weight", "mlp.gate_proj.weight"),
            ("ffn_up.weight", "mlp.up_proj.weight"),
            ("ffn_down.weight", "mlp.down_proj.weight"),
            ("attn_conv_proj.weight", "attention_conv.kernel_projection.weight"),
            ("ffn_conv_proj.weight", "mlp_conv.kernel_projection.weight"),
        ):
            mapping.append((gp + gn, dp + dn, "mat"))
        for gn, dn in (
            ("attn_norm.weight", "input_layernorm.weight"),
            ("ffn_norm.weight", "post_attention_layernorm.weight"),
            ("attn_q_norm.weight", "self_attn.q_norm.weight"),
            ("attn_k_norm.weight", "self_attn.k_norm.weight"),
            ("attn_conv_base", "attention_conv.base_kernel"),
            ("ffn_conv_base", "mlp_conv.base_kernel"),
        ):
            mapping.append((gp + gn, dp + dn, "vec"))
    mapping.append(("selector_hidden.weight", "candidate_selector.hidden_projection.weight", "mat"))
    mapping.append(("selector_predecessor.weight", "candidate_selector.predecessor_codebook", "cb"))
    mapping.append(("selector_successor.weight", "candidate_selector.successor_codebook", "cb"))

    records = []
    blobs = []
    with open(args.gguf, "rb") as f:
        for gn, dn, kind in mapping:
            tt, dims, off = ts[gn]
            nb = tensor_nbytes(tt, dims)
            f.seek(ds + off)
            raw = f.read(nb)
            assert len(raw) == nb, f"short read {gn}"
            # GGUF dims are reversed vs [rows, cols]
            if kind == "mat":
                assert tt == 8, f"{gn}: expected Q8_0 (8), got {tt}"
                cols, rows = int(dims[0]), int(dims[1])
                records.append({"name": dn, "dtype": "q8_0", "rows": rows, "cols": cols, "bytes": len(raw)})
                blobs.append(raw)
            elif kind == "vec":
                assert tt == 0, f"{gn}: expected F32 (0), got {tt}"
                ne = int(np.prod(dims))
                # base_kernel is (2048, 2, 2) -> rows=4, cols=2048 (matches dflash2.cpp vector(4*N))
                if len(dims) == 1:
                    rows, cols = ne, 1
                else:
                    cols, rows = int(dims[0]), int(ne // dims[0])
                records.append({"name": dn, "dtype": "f32", "rows": rows, "cols": cols, "bytes": len(raw)})
                blobs.append(raw)
            else:
                assert tt == 8, f"{gn}: expected Q8_0 (8), got {tt}"
                cols, rows = int(dims[0]), int(dims[1])
                # Convert in chunks to keep RAM tiny
                chunks = []
                row_bytes = (cols // 32) * 34
                step = 16384
                for r0 in range(0, rows, step):
                    n = min(step, rows - r0)
                    w = dequant_q8_0(raw[r0 * row_bytes : (r0 + n) * row_bytes], n, cols)
                    chunks.append(quant_q4_0(w) if args.codebook == "q4_0" else f32_to_bf16_bytes(w))
                cb_data = b"".join(chunks)
                records.append({"name": dn, "dtype": args.codebook, "rows": rows, "cols": cols, "bytes": len(cb_data)})
                blobs.append(cb_data)

    off = 0
    for r in records:
        off = (off + 255) & ~255
        r["offset"] = off
        off += r["bytes"]

    df_meta = {
        "hidden": N,
        "layers": L,
        "heads": NH,
        "kv_heads": NKV,
        "head_dim": HD,
        "inter": I,
        "window": WIN,
        "rope_theta": THETA,
        "eps": EPS,
        "block": BLK,
        "conv_group": CG,
        "conv_kernel": CK,
        "mask_token": MASK,
        "rank": RANK,
        "top_k": TOPK,
        "taps": ",".join(str(x) for x in taps),
        "vocab": vocab,
        "source": "RadixArk/Qwen4-35B-A3B-Dflash2",
        "tap": "block-input",
    }
    lines = [f"cfg {k} {str(v).replace(' ', '_')}" for k, v in df_meta.items()]
    for r in records:
        lines.append(f"t {r['name']} {r['dtype']} {r['rows']} {r['cols']} {r['offset']} {r['bytes']}")
    lines.append("end")
    js = ("\n".join(lines) + "\n").encode()
    js += b" " * ((-(len(js) + 12)) % 4096)

    with open(args.out, "wb") as o:
        o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
        base = o.tell()
        for r, b in zip(records, blobs):
            o.seek(base + r["offset"])
            o.write(b)
    print(f"wrote {args.out}: {len(records)} tensors, {(base + off) / 1e6:.1f} MB (codebook={args.codebook}, taps={taps})")


if __name__ == "__main__":
    main()
