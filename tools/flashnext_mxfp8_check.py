#!/usr/bin/env python3
"""Compare an `mxfp8-real` run's outputs against float64 references built in Python.

    python3 tools/mxfp8_real_check.py <fixture_dir>

References (all float64):
  * `Wq`   = e4m3(code) * 2**(byte-127), per 32-input block: the converter's documented semantics.
  * `Wb`   = the BF16 parent's rows.
  * `yq`   = Wq @ x, `yb` = Wb @ x.
And the engine's own outputs, read back from the fixture directory:
  * `out_fp8_{f32,bf16,prompt}_{m}` — the MXFP8 lane through qlinear's decode/f32/prompt
  * `out_bf16_{f32,bf16}_{m}`      — the BF16 parent's weight on the same lane
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/relja/Projects/TensorFold/.worktrees/running")
sys.path.insert(0, str(REPO / "tools" / "dflash2" / "quantize"))
import dflash_fp8 as F  # noqa: E402

GROUP = 32


def bf16_to_f64(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view("<f4").astype(np.float64)


def rel(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    return {
        "rel_l2": float(np.sqrt((d**2).sum() / max((b**2).sum(), 1e-300))),
        "rel_rms": float(np.sqrt((d**2).mean() / max((b**2).mean(), 1e-300))),
        "max_abs": float(np.abs(d).max()),
        "cos": float((a.ravel() @ b.ravel()) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300)),
    }


def main(argv: list[str]) -> int:
    d = Path(argv[1])
    man = json.loads((d / "manifest.json").read_text())
    n, k = man["params"]["n"], man["params"]["k"]
    rows = [int(x) for x in man["params"]["rows"].split(",")]
    codes = np.frombuffer((d / "codes.u8").read_bytes(), dtype=np.uint8).reshape(n, k)
    scales = np.frombuffer((d / "scales.u8").read_bytes(), dtype=np.uint8).reshape(n, k // GROUP)
    wbf = bf16_to_f64((d / "w.bf16").read_bytes()).reshape(n, k)

    vals = F.decode_codes(codes).astype(np.float64)
    mult = np.exp2((scales.astype(np.int32) - 127).astype(np.float64))
    wq = (vals.reshape(n, k // GROUP, GROUP) * mult[:, :, None]).reshape(n, k)

    print(f"== {man['params'].get('tensor')}  [{n}, {k}]")
    print(f"   weights: MXFP8 vs BF16  rel_l2 {rel(wq, wbf)['rel_l2']:.6f}  "
          f"max_abs {np.abs(wq - wbf).max():.6g}")
    table = []
    for m in rows:
        x = bf16_to_f64((d / f"x{m}.bf16").read_bytes()).reshape(m, k)
        yq = wq @ x.T  # [n, m]
        yb = wbf @ x.T
        qerr = rel(yq, yb)
        row = {"rows": m, "quant_err_vs_bf16": qerr["rel_l2"]}
        for tag, path, dtype in (
            ("fp8_kernel_f32", f"out_fp8_f32_{m}.bin", np.float32),
            ("fp8_kernel_bf16", f"out_fp8_bf16_{m}.bin", None),
            ("fp8_kernel_prompt", f"out_fp8_prompt_{m}.bin", None),
            ("bf16_kernel_f32", f"out_bf16_f32_{m}.bin", np.float32),
            ("bf16_kernel_bf16", f"out_bf16_bf16_{m}.bin", None),
        ):
            p = d / path
            if not p.is_file():
                continue
            if dtype is np.float32:
                got = np.frombuffer(p.read_bytes(), dtype="<f4").astype(np.float64).reshape(m, n)
            else:
                got = bf16_to_f64(p.read_bytes()).reshape(m, n)
            ref = yq.T if tag.startswith("fp8") else yb.T
            r = rel(got, ref)
            row[tag] = r["rel_l2"]
            row[tag + "_max"] = r["max_abs"]
            row[tag + "_cos"] = r["cos"]
            if tag == "fp8_kernel_f32":
                # charge only the arithmetic: compare against the same dequant, in float64
                row["fp8_kernel_vs_quant_err_ratio"] = r["rel_l2"] / max(qerr["rel_l2"], 1e-300)
        table.append(row)
    print(json.dumps(table, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
