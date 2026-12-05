#!/usr/bin/env python3
"""Write an MXFP8-dense variant of a Flash-Next ModelOpt pack: dense projections only.

The served decode round streams the dense projections almost half again as many bytes as it needs,
because this checkpoint keeps them BF16 while the routed experts are 4-bit and the n-gram table is
FP8. Every dense attention/DeltaNet projection the per-layer pass reads is a `[n, k]` BF16 matrix the
loader (`zig/src/families/flashnext/cuda_projection_load.zig:readMicro`) already knows how to read
as E4M3 codes with one scale a 32-input group:

    X.weight        F8_E4M3  [n, k]        row-major e4m3 codes
    X.weight_scale  U8       [n, k/32]     one UE8M0 byte a 32-input block

`zig/src/cuda/mxfp8.zig:packScales` moves those bytes into the lane's `[npad/64][k/64][64][2]` tile
unchanged, and `kernels/cuda/qmmf.cu:e8m0f` reads byte `b` as `2**(b-127)` (`b == 0` is zero, `b ==
255` is NaN, `127` is 1.0 — which is why `packScales` pads rows with 127). The scale is a
power-of-two multiplier, not an f32, so the block's scale has to round *up* to a power of two or the
block can overflow the format:

    e     = ceil(log2(amax / 448))            (0 for an all-zero block)
    byte  = clamp(e + 127, 1, 254)            (never 0, never the NaN byte 255)
    code  = round_to_nearest_even(w / 2**e)   (E4M3, saturating at 448; unreachable after ceil)
    dequant = code * 2**(byte - 127)

The multiply is by a power of two, so `w / 2**e` is exact in float32 and the only rounding is the
E4M3 one. That is the MXFP8 recipe (OCP MX v1.0's `2**(floor(log2(amax)) - emax)`) moved up one
octave only when the spec's floor would clip a code.

What is converted — read out of the pack's own `config.json` `layer_types`, never guessed: on a
linear (DeltaNet) layer `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`; on a full
attention layer `q_proj`, `k_proj`, `v_proj`, `indexer.index_qk_proj`, `o_proj`. The four stitched
parts must convert together: `loadStitched` picks its branch from the *first* part's dtype and then
reads every part through `readMicro`, and `cuda_config.zig:declared` refuses a layer whose stitched
parts are mixed MXFP8 and BF16 — the same all-or-none rule this writer enforces. `lm_head` stays
BF16 in the pack on purpose: the FP8 head arm (`cuda_head_fp8.zig`, `TF_FLASHNEXT_LMHEAD_FP8`) ranks
through an FP8 copy and rescores its top-64 against the exact bf16 rows, so the bf16 table has to
stay resident. The shared expert, router `gate`, `embed_tokens`, `mtp.*`, the hyper-connection mixes
and every routed expert are copied byte for byte.

Every other tensor is copied through unchanged and the output keeps the source's shard names, so the
new index has the same shards plus one `weight_scale` tensor a converted projection.

    python3 tools/flashnext_fp8_dense.py --src ~/Models/qwen4-35b-nvfp4 \\
        --out ~/Models/qwen4-35b-nvfp4-fp8dense
    python3 tools/flashnext_fp8_dense.py --src ~/Models/qwen4-35b-nvfp4 \\
        --out ~/Models/qwen4-35b-nvfp4-fp8dense --verify

`--verify` re-reads the written pack against the source: the index's tensor set, every tensor's
dtype/shape/byte length against the new header, every unchanged tensor byte-for-byte against the
source shard, every converted tensor against a fresh quantization of the source, and each shard
file's length against its header's offset table. Pure numpy and the standard library (no torch, no
safetensors, no GPU), and deterministic: the same source writes the same bytes.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "dflash2" / "quantize"))

import dflash_fp8 as F  # noqa: E402  the repo's e4m3 rounder and safetensors primitives

TOOL_VERSION = "1.0.0"
E4M3_MAX = F.E4M3_MAX
GROUP = 32
SCALE_ONE = 127  # UE8M0 byte for 2**0, the value `mxfp8.packScales` pads rows with
DTYPE_SIZE = dict(F.DTYPE_SIZE)
CHUNK_ROWS = 4096

LINEAR_PARTS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
ATTN_PARTS = ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj")
STITCHED = {
    "linear_attention": ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
    "full_attention": ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"),
}


def planned(src: Path) -> dict[str, str]:
    """Projection prefix -> its layer kind, from the config's own `layer_types`."""
    cfg = json.loads((src / "config.json").read_text())
    text = cfg.get("text_config") or cfg
    kinds = text.get("layer_types")
    if not isinstance(kinds, list) or not kinds:
        raise SystemExit("config.json: no layer_types to read the projections' kinds from")
    out: dict[str, str] = {}
    for i, kind in enumerate(kinds):
        if kind not in STITCHED:
            raise SystemExit(f"config.json: layer {i} type {kind!r} is not one this writer knows")
        parts = LINEAR_PARTS if kind == "linear_attention" else ATTN_PARTS
        container = "linear_attn" if kind == "linear_attention" else "self_attn"
        for part in parts:
            out[f"model.language_model.layers.{i}.{container}.{part}"] = kind
    return out


def family(prefix: str) -> str:
    return "indexer.index_qk_proj" if prefix.endswith("indexer.index_qk_proj") else prefix.split(".")[-1]


# -- MXFP8 ---------------------------------------------------------------------------------


def quantize_mx(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """E4M3 codes [n, k], UE8M0 scale bytes [n, k/32] and exact error sums for a float32 [n, k]."""
    if w.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got {w.shape}")
    n, k = w.shape
    if k % GROUP != 0:
        raise ValueError(f"[{n}, {k}]: K is not a multiple of {GROUP}")
    w = np.ascontiguousarray(w, dtype=np.float32)
    blocks = w.reshape(n, k // GROUP, GROUP)
    amax = np.abs(blocks).max(axis=2)
    if not np.all(np.isfinite(amax)):
        raise ValueError("non-finite amax: refusing to write a NaN scale")

    # ceil(log2(amax/448)) exactly, from frexp: amax/448 = m * 2**ex with m in [0.5, 1)
    ratio = (amax / np.float32(E4M3_MAX)).astype(np.float64)
    m, ex = np.frexp(ratio)
    e = np.where(m == 0.5, ex - 1, ex)  # an exact power of two keeps its own exponent
    e = np.where(amax == 0.0, 0, e)
    byte = np.clip(e + SCALE_ONE, 1, 254).astype(np.uint8)
    exponent = byte.astype(np.int32) - SCALE_ONE  # what the kernel will apply

    inv = np.exp2(-exponent.astype(np.float64)).astype(np.float32)
    q = blocks * inv[:, :, None]  # exact: a power-of-two multiply on bf16-exact float32
    values = F.to_e4m3(q)
    codes = F.encode_codes(values).reshape(n, k)
    deq = values * np.exp2(exponent.astype(np.float64))[:, :, None]
    err2 = ((deq.astype(np.float64) - blocks.astype(np.float64)) ** 2).sum()
    ref2 = (blocks.astype(np.float64) ** 2).sum()
    stats = {
        "err2": float(err2),
        "ref2": float(ref2),
        "sum_sq": float(ref2),
        "max_abs": float(np.abs(deq - blocks).max()),
        "count": int(blocks.size),
        "blocks": int(amax.size),
        "zero_blocks": int((amax == 0).sum()),
        "top_code": int((codes & 0x7F).max()),
        "scale_min": int(byte.min()),
        "scale_max": int(byte.max()),
    }
    return np.ascontiguousarray(codes), np.ascontiguousarray(byte), stats


def dequantize_mx(codes: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The reader's arithmetic: `e4m3(code) * 2**(byte-127)`, per 32-input block."""
    n, k = codes.shape
    if scale.shape != (n, k // GROUP):
        raise ValueError(f"scales {scale.shape} do not match codes {codes.shape}")
    values = F.decode_codes(codes)
    mult = np.exp2((scale.astype(np.int32) - SCALE_ONE).astype(np.float64)).astype(np.float32)
    return (values.reshape(n, k // GROUP, GROUP) * mult[:, :, None]).reshape(n, k)


# -- pack I/O ------------------------------------------------------------------------------


class Shard:
    """One memory-mapped safetensors file: header, data start, and a tensor's raw bytes."""

    def __init__(self, path: Path):
        self.path = path
        self.header, self.start = F.read_header(path)
        self._f = None
        self._map = None

    def blob(self):
        if self._map is None:
            self._f = open(self.path, "rb")
            self._map = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        return memoryview(self._map)

    def tensor(self, name: str):
        return F.tensor_bytes(self.blob(), self.start, self.header, name)

    def close(self) -> None:
        # a numpy view made with frombuffer still exports the mapping; the GC unmaps it, and holding
        # one mapping open past its shard is harmless (one shard at a time, freed before the next)
        if self._map is not None:
            try:
                self._map.close()
            except BufferError:
                pass
            self._f.close()
            self._map = self._f = None


def write_shard(path: Path, plan: list[tuple[str, str, tuple, int]], bodies: dict[str, bytes]) -> int:
    """`plan` is (name, dtype, shape, nbytes); `bodies[name]` is the exact payload. 8-byte aligned."""
    entries, offset = {}, 0
    for name, dtype, shape, nbytes in plan:
        entries[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes + (-nbytes % 8)
    header = json.dumps(entries, separators=(",", ":"), sort_keys=True).encode()
    header += b" " * ((-len(header)) % 8)
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        for name, _dtype, _shape, nbytes in plan:
            body = bodies.pop(name)
            if len(body) != nbytes:
                raise ValueError(f"{name}: {len(body)} bytes, planned {nbytes}")
            f.write(body)
            pad = -nbytes % 8
            if pad:
                f.write(b"\0" * pad)
    os.replace(tmp, path)
    return path.stat().st_size


def nbytes(entry: dict) -> int:
    return entry["data_offsets"][1] - entry["data_offsets"][0]


def data_end(header: dict) -> int:
    """The header's last data offset: the shard's payload length (tensors are contiguous)."""
    return max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")


def convert(src: Path, out: Path, force: bool) -> dict:
    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    targets = planned(src)
    for prefix in targets:
        if f"{prefix}.weight" not in weight_map:
            raise SystemExit(f"{prefix}.weight is not in the index: refusing to guess the tensor set")
        if f"{prefix}.weight_scale" in weight_map:
            raise SystemExit(f"{prefix}.weight: already quantized in the source")

    if out.exists() and any(out.iterdir()) and not force:
        raise SystemExit(f"{out} is not empty; pass --force")
    out.mkdir(parents=True, exist_ok=True)

    shards = sorted(set(weight_map.values()))
    new_map: dict[str, str] = {}
    report: dict = {"converted": 0, "families": {}, "shards": [], "bytes_before": 0, "bytes_after": 0}
    fam_err = {f: {"err2": 0.0, "ref2": 0.0} for f in {family(p) for p in targets}}
    for shard_name in shards:
        s = Shard(src / shard_name)
        try:
            order = sorted(F.tensor_names(s.header), key=lambda nm: s.header[nm]["data_offsets"][0])
            emit: list[tuple[str, str, tuple, int]] = []
            bodies: dict[str, bytes] = {}
            for name in order:
                entry = s.header[name]
                dtype, shape = entry["dtype"], tuple(entry["shape"])
                prefix = name[:-len(".weight")] if name.endswith(".weight") else None
                if prefix is not None and prefix in targets:
                    if dtype != "BF16" or len(shape) != 2:
                        raise SystemExit(f"{name}: {dtype} {shape}, expected a 2-D BF16 weight")
                    n, k = shape
                    u = np.frombuffer(s.tensor(name), dtype="<u2")  # the shard's bytes, no copy
                    if u.size != n * k:
                        raise SystemExit(f"{name}: {u.size} halves for {n} x {k}")
                    codes = np.empty((n, k), dtype=np.uint8)
                    scale = np.empty((n, k // GROUP), dtype=np.uint8)
                    tot = {"err2": 0.0, "ref2": 0.0, "max_abs": 0.0, "count": 0, "blocks": 0,
                           "zero_blocks": 0, "top_code": 0, "scale_min": 255, "scale_max": 0}
                    for r0 in range(0, n, CHUNK_ROWS):
                        r1 = min(n, r0 + CHUNK_ROWS)
                        f32 = F.bf16_to_f32(u[r0 * k : r1 * k]).reshape(r1 - r0, k)
                        c, sc, st = quantize_mx(f32)
                        codes[r0:r1] = c
                        scale[r0:r1] = sc
                        for key in ("err2", "ref2", "max_abs", "count", "blocks", "zero_blocks"):
                            tot[key] += st[key]
                        tot["top_code"] = max(tot["top_code"], st["top_code"])
                        tot["scale_min"] = min(tot["scale_min"], st["scale_min"])
                        tot["scale_max"] = max(tot["scale_max"], st["scale_max"])
                    del u  # release the shard mapping's export before the next tensor
                    bodies[name] = codes.tobytes()
                    bodies[f"{prefix}.weight_scale"] = scale.tobytes()
                    emit.append((name, "F8_E4M3", shape, codes.size))
                    emit.append((f"{prefix}.weight_scale", "U8", (n, k // GROUP), scale.size))
                    new_map[f"{prefix}.weight_scale"] = shard_name
                    fam = family(prefix)
                    agg = report["families"].setdefault(fam, {"tensors": 0, "before": 0, "after": 0,
                                                              "err2": 0.0, "ref2": 0.0, "top_code": 0,
                                                              "scale_min": 255, "scale_max": 0})
                    agg["tensors"] += 1
                    agg["before"] += n * k * 2
                    agg["after"] += codes.size + scale.size
                    agg["err2"] += tot["err2"]
                    agg["ref2"] += tot["ref2"]
                    agg["top_code"] = max(agg["top_code"], tot["top_code"])
                    agg["scale_min"] = min(agg["scale_min"], tot["scale_min"])
                    agg["scale_max"] = max(agg["scale_max"], tot["scale_max"])
                    fam_err[fam]["err2"] += tot["err2"]
                    fam_err[fam]["ref2"] += tot["ref2"]
                    report["converted"] += 1
                    report["bytes_before"] += n * k * 2
                    report["bytes_after"] += codes.size + scale.size
                else:
                    bodies[name] = bytes(s.tensor(name))
                    emit.append((name, dtype, shape, nbytes(entry)))
                new_map[name] = shard_name
            size = write_shard(out / shard_name, emit, bodies)
            print(f"{shard_name}: {len(emit)} tensors, {size} bytes", file=sys.stderr, flush=True)
            with open(out / shard_name, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
            report["shards"].append({"file": shard_name, "tensors": len(emit),
                                     "header_bytes": 8 + header_len, "file_bytes": size})
        finally:
            s.close()

    if len(new_map) != len(weight_map) + report["converted"]:
        raise SystemExit(f"index has {len(new_map)} tensors, expected {len(weight_map) + report['converted']}")
    data_total = 0
    for shard in report["shards"]:
        header, _ = F.read_header(out / shard["file"])
        data_total += data_end(header)
        shard["data_bytes"] = data_end(header)
    for fam, agg in report["families"].items():
        agg["rel_l2"] = float(np.sqrt(fam_err[fam]["err2"] / fam_err[fam]["ref2"])) if fam_err[fam]["ref2"] else 0.0
        del agg["err2"], agg["ref2"]
    new_index = {"metadata": dict(index.get("metadata") or {}), "weight_map": new_map}
    new_index["metadata"]["total_size"] = data_total
    (out / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=1, sort_keys=True) + "\n")
    report.update({
        "index_tensors": len(new_map),
        "source_tensors": len(weight_map),
        "data_bytes": data_total,
        "file_bytes": sum(s["file_bytes"] for s in report["shards"]),
        "saved_bytes": report["bytes_before"] - report["bytes_after"],
        "config": write_config(src, out),
    })
    return report


# -- config.json ---------------------------------------------------------------------------

# Every non-weight file the served pack needs (the tokenizer, the chat template, the generation
# config); the shards and the index are written, never copied.
SIDECARS = ("tokenizer.json", "vocab.json", "merges.txt", "chat_template.jinja", "tokenizer_config.json",
            "generation_config.json", "configuration.json", "preprocessor_config.json",
            "processor_config.json", "tiktoken.model", "hf_quant_config.json", "README.md")


def write_config(src: Path, out: Path) -> dict:
    """The source's config.json with the converted projections declared MXFP8/32, plus the sidecars.

    `cuda_config.modeloptMismatch` reads `quantized_layers[name] = {quant_algo: MXFP8, group_size: 32}`
    for a projection it admits (all of a stitched group or none of it), and refuses a layer whose
    stitched parts are mixed; this writer's plan is all-or-nothing per group, so the declaration and
    the tensors cannot drift.
    """
    cfg = json.loads((src / "config.json").read_text())
    text = cfg.get("text_config") or cfg
    kinds = text.get("layer_types")
    targets = planned(src)
    quant = cfg.setdefault("quantization_config", {})
    layers = quant.setdefault("quantized_layers", {})
    for prefix in targets:
        layers[prefix] = {"quant_algo": "MXFP8", "group_size": GROUP}
    groups = quant.setdefault("config_groups", {})
    groups["group_2"] = {
        "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
        "weights": {"dynamic": False, "num_bits": 8, "type": "float", "group_size": GROUP},
        "targets": sorted(targets),
    }
    # the source's `ignore` said these projections were left unquantized; they are not any more
    drop = re.compile(r"^model\.language_model\.layers\.\d+\.(linear_attn|self_attn)\*$")
    ignored = [p for p in quant.get("ignore", []) if not drop.match(p)]
    if "ignore" in quant:
        quant["ignore"] = ignored
    (out / "config.json").write_text(json.dumps(cfg, indent=1, sort_keys=False) + "\n")
    copied = []
    for name in SIDECARS:
        s = src / name
        if not s.is_file():
            continue
        if (out / name).exists() and (out / name).read_bytes() == s.read_bytes():
            copied.append(name)
            continue
        (out / name).write_bytes(s.read_bytes())
        copied.append(name)
    return {"declared": len(targets), "mx_entries_in_quantized_layers": sum(
        1 for v in layers.values() if isinstance(v, dict) and v.get("quant_algo") == "MXFP8"), "sidecars": copied}


# -- verify --------------------------------------------------------------------------------


def verify(src: Path, out: Path) -> dict:
    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    new_index = json.loads((out / "model.safetensors.index.json").read_text())
    new_map: dict[str, str] = new_index["weight_map"]
    targets = planned(src)
    want = set(weight_map) | {f"{p}.weight_scale" for p in targets}
    if set(new_map) != want:
        raise SystemExit(f"index mismatch: {len(new_map)} tensors, want {len(want)} "
                         f"(missing {sorted(want - set(new_map))[:4]}, extra {sorted(set(new_map) - want)[:4]})")
    counts = {"unchanged": 0, "converted": 0, "shards": []}
    for shard_name in sorted(set(new_map.values())):
        ns, ss = Shard(out / shard_name), Shard(src / shard_name)
        try:
            names = sorted(n for n, s in new_map.items() if s == shard_name)
            end = data_end(ns.header)
            size = (out / shard_name).stat().st_size
            if size < 8 + end:
                raise SystemExit(f"{shard_name}: {size} bytes, header's data ends at {8 + end}")
            for name in names:
                entry = ns.header[name]
                got = ns.tensor(name)
                numel = int(np.prod(entry["shape"], dtype=np.int64)) if entry["shape"] else 1
                if len(got) != numel * DTYPE_SIZE[entry["dtype"]]:
                    raise SystemExit(f"{shard_name}:{name}: {len(got)} bytes for {entry['dtype']} {entry['shape']}")
                prefix = name[:-len(".weight")] if name.endswith(".weight") else None
                if name.endswith(".weight_scale") and name[:-len(".weight_scale")] in targets:
                    # checked beside its `.weight`, where the codes and the scale bytes are recomputed
                    continue
                if prefix is not None and prefix in targets:
                    if entry["dtype"] != "F8_E4M3":
                        raise SystemExit(f"{name}: {entry['dtype']} in the new pack")
                    n, k = entry["shape"]
                    f32 = F.bf16_to_f32(np.frombuffer(ss.tensor(name), dtype="<u2")).reshape(n, k)
                    codes, scale, _ = quantize_mx(f32)
                    if bytes(got) != codes.tobytes():
                        raise SystemExit(f"{name}: codes differ from a fresh quantization")
                    se = ns.header[f"{prefix}.weight_scale"]
                    if se["dtype"] != "U8" or tuple(se["shape"]) != (n, k // GROUP):
                        raise SystemExit(f"{name}.weight_scale: {se['dtype']} {se['shape']}")
                    if bytes(ns.tensor(f"{prefix}.weight_scale")) != scale.tobytes():
                        raise SystemExit(f"{name}.weight_scale: bytes differ from a fresh quantization")
                    counts["converted"] += 1
                else:
                    src_entry = ss.header[name]
                    if entry["dtype"] != src_entry["dtype"] or tuple(entry["shape"]) != tuple(src_entry["shape"]):
                        raise SystemExit(f"{name}: header changed in the copy")
                    if bytes(got) != bytes(ss.tensor(name)):
                        raise SystemExit(f"{name}: bytes differ from the source")
                    counts["unchanged"] += 1
            counts["shards"].append({"file": shard_name, "tensors": len(names), "file_bytes": size,
                                     "data_bytes": end})
        finally:
            ns.close()
            ss.close()
    return {"tensors": len(new_map), **counts,
            "index_total_size": new_index["metadata"].get("total_size"),
            "source_total_size": (index.get("metadata") or {}).get("total_size")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--src", type=Path, required=True, help="the BF16-dense source pack")
    ap.add_argument("--out", type=Path, help="the new pack")
    ap.add_argument("--verify", action="store_true", help="audit --out against --src and exit")
    ap.add_argument("--force", action="store_true", help="write into a non-empty --out")
    ap.add_argument("--config-only", action="store_true", help="only write config.json and the sidecars")
    ap.add_argument("--reindex", action="store_true", help="recompute the index's metadata.total_size from the shards")
    args = ap.parse_args(argv)
    src = args.src.resolve()
    if args.verify:
        if args.out is None:
            ap.error("--verify needs --out")
        print(json.dumps(verify(src, args.out.resolve()), indent=1))
        return 0
    if args.out is None:
        ap.error("--out is required")
    out = args.out.resolve()
    if out == src:
        raise SystemExit("--out is the source pack")
    if args.config_only:
        out.mkdir(parents=True, exist_ok=True)
        print(json.dumps(write_config(src, out), indent=1))
        return 0
    if args.reindex:
        index = json.loads((out / "model.safetensors.index.json").read_text())
        total = 0
        for shard in sorted(set(index["weight_map"].values())):
            header, _ = F.read_header(out / shard)
            total += data_end(header)
        index["metadata"]["total_size"] = total
        (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"shards": len(set(index["weight_map"].values())), "tensors": len(index["weight_map"]),
                          "total_size": total}, indent=1))
        return 0
    print(json.dumps(convert(src, out, args.force), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
