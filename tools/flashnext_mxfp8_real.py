#!/usr/bin/env python3
"""Write an `mxfp8-real` fixture from the two served packs: one projection's FP8 codes and UE8M0
bytes, its BF16 parent rows, and unit-scale pseudo-random bf16 activation rows.

    python3 tools/mxfp8_real_fixture.py <out_dir> <tensor_prefix> [rows]

`<tensor_prefix>` is a projection prefix, e.g. `model.language_model.layers.0.linear_attn.out_proj`.
The arrays are the served packs' own bytes; nothing is requantized here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/relja/Projects/TensorFold/.worktrees/running")
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools" / "dflash2" / "quantize"))
import dflash_fp8 as F  # noqa: E402
from flashnext_fp8_dense import Shard  # noqa: E402

SRC = Path("/home/relja/Models/qwen4-35b-nvfp4")
DST = Path("/home/relja/Models/qwen4-35b-nvfp4-fp8dense")
GROUP = 32


def index(pack: Path) -> dict:
    return json.loads((pack / "model.safetensors.index.json").read_text())["weight_map"]


def raw(pack: Path, name: str, map_: dict) -> tuple[memoryview, dict]:
    s = Shard(pack / map_[name])
    entry = dict(s.header[name])
    b = s.tensor(name)
    return b, entry, s


def main(argv: list[str]) -> int:
    out = Path(argv[1])
    prefix = argv[2]
    rows = [int(x) for x in (argv[3] if len(argv) > 3 else "1,7,16").split(",")]
    out.mkdir(parents=True, exist_ok=True)
    sm, dm = index(SRC), index(DST)

    w8, e8, s8 = raw(DST, prefix + ".weight", dm)
    sc, esc, ssc = raw(DST, prefix + ".weight_scale", dm)
    wb, eb, sb = raw(SRC, prefix + ".weight", sm)
    n, k = e8["shape"]
    assert e8["dtype"] == "F8_E4M3" and esc["shape"] == [n, k // GROUP]

    (out / "codes.u8").write_bytes(bytes(w8))
    (out / "scales.u8").write_bytes(bytes(sc))
    (out / "w.bf16").write_bytes(bytes(wb))
    del w8, sc, wb
    s8.close()
    ssc.close()
    sb.close()

    rng = np.random.default_rng(0x8e80_20261205)
    g = rng.standard_normal((max(rows), k)).astype(np.float32)
    g /= np.sqrt((g.astype(np.float64) ** 2).mean(axis=1, keepdims=True)).astype(np.float32)  # unit RMS rows
    bf = (g.view(np.uint32) + 0x7FFF + ((g.view(np.uint32) >> 16) & 1)) >> 16  # round to nearest bf16
    bf = bf.astype(np.uint16)
    arrays = {
        "codes": {"file": "codes.u8", "dtype": "u8", "shape": [n, k]},
        "scales": {"file": "scales.u8", "dtype": "u8", "shape": [n, k // GROUP]},
        "wbf": {"file": "w.bf16", "dtype": "bf16", "shape": [n, k]},
    }
    for m in rows:
        name = f"x{m}.bf16"
        (out / name).write_bytes(bf[:m].tobytes())
        arrays[f"x{m}"] = {"file": name, "dtype": "bf16", "shape": [m, k]}
    manifest = {
        "params": {"n": n, "k": k, "rows": ",".join(str(m) for m in rows), "tensor": prefix},
        "arrays": arrays,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{out}: {prefix} {n}x{k}, rows {rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
