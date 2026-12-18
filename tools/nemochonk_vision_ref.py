#!/usr/bin/env python3
"""NemoChonk's vision tower and projector in torch (fp32 math on the checkpoint's bf16 weights): the reference the native tower is checked against.

usage: nemochonk_vision_ref.py [--bf16] <model dir> <out dir> <image>...
  --bf16: the same tower in bfloat16 (tf-cuda-test nemochonk-vision bounds the native tower's error by this run's)
Writes <out>/case<i>/{patches.f32, patches_merge.f32, grid.json, embed.f32, block0.f32, all.f32, merged.f32, features.f32}.

The processor and tower follow mistral-common's ImageEncoder and Mistral 5's Pixtral wrapper
(vision_encoder -> pre_mm_projector_norm -> patch_merger -> vision_language_adapter).
"""
import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

DT = torch.float32
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def vision_config(model: Path) -> dict:
    v = json.loads((model / "params.json").read_text())["vision_encoder"]
    assert v["mm_projector_id"] == "patch_merge" and v["spatial_merge_size"] == 2
    assert v["patch_size"] == 14 and v["image_size"] == v["max_image_size"] == 1540
    assert v["hidden_size"] == 2048 and v["num_attention_heads"] == 16 and v["num_hidden_layers"] == 30
    assert v["intermediate_size"] == 6144 and v["rope_theta"] == 10000.0
    return v


def geometry(width: int, height: int, v: dict) -> tuple[int, int]:
    """Mistral-common ImageEncoder._image_to_num_tokens: merged token columns and rows."""
    w, h = float(width), float(height)
    ratio = max(h / v["max_image_size"], w / v["max_image_size"])
    if ratio > 1:
        w = max(round(w / ratio), 1)
        h = max(round(h / ratio), 1)
    unit = v["patch_size"] * v["spatial_merge_size"]
    return (int(w) - 1) // unit + 1, (int(h) - 1) // unit + 1


def to_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, "WHITE")
    bg.paste(img, (0, 0), img)
    return bg.convert("RGB")


def process(img: Image.Image, v: dict):
    """The image's patches [gh * gw, 3 * 14 * 14] fp32 (row-major patches) and its (gh, gw) patch grid."""
    wt, ht = geometry(img.width, img.height, v)
    unit = v["patch_size"] * v["spatial_merge_size"]
    rgb = to_rgb(img)
    arr = np.array(rgb, dtype=np.float32)
    arr = cv2.resize(arr, (wt * unit, ht * unit), interpolation=cv2.INTER_AREA)
    arr = ((arr / np.float32(255.0)) - MEAN) / STD
    arr = arr.transpose(2, 0, 1)  # C, H, W
    p, gh, gw = v["patch_size"], ht * v["spatial_merge_size"], wt * v["spatial_merge_size"]
    patches = arr.reshape(3, gh, p, gw, p).transpose(1, 3, 0, 2, 4).reshape(gh * gw, 3 * p * p)
    return np.ascontiguousarray(patches, dtype=np.float32), (gh, gw)


def merge_order(patches: np.ndarray, grid, m: int = 2) -> np.ndarray:
    """The patches in the merge-block order core/picture/patches.zig emits: (block_y, block_x, y, x)."""
    gh, gw = grid
    p = patches.shape[-1]
    n = gh // m
    cols = gw // m
    a = patches.reshape(n, m, cols, m, p)
    return np.ascontiguousarray(a.transpose(0, 2, 1, 3, 4).reshape(gh * gw, p))


def load_weights(model: Path, v: dict) -> dict:
    """The tower's tensors from the consolidated shards: header first, then only the wanted byte ranges."""
    idx = json.loads((model / "consolidated.safetensors.index.json").read_text())["weight_map"]
    wanted = [k for k in idx if k.startswith(("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter."))]
    keep = set(wanted)
    out = {}
    for fname in sorted(set(idx[k] for k in wanted)):
        with open(model / fname, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(n))
            base = 8 + n
            for k, e in head.items():
                if k not in keep:
                    continue
                assert e["dtype"] == "BF16", (k, e["dtype"])
                a, b = e["data_offsets"]
                f.seek(base + a)
                buf = f.read(b - a)
                out[k] = torch.frombuffer(bytearray(buf), dtype=torch.bfloat16).reshape(e["shape"])
    return out


def rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def rope2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    re, im = xf[..., 0::2], xf[..., 1::2]
    out = torch.empty_like(xf)
    out[..., 0::2] = re * cos - im * sin
    out[..., 1::2] = re * sin + im * cos
    return out.to(x.dtype)


def rotary(h: int, w: int, dim: int, theta: float):
    """precompute_freqs_cis_2d over the h x w patch grid in row-major patch order: cos, sin [hw, 1, dim / 2] fp32."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    rows = torch.arange(h, dtype=torch.float32).repeat_interleave(w)
    cols = torch.arange(w, dtype=torch.float32).repeat(h)
    ang = torch.cat([rows[:, None] * freqs[::2][None, :], cols[:, None] * freqs[1::2][None, :]], 1)
    return ang.cos()[:, None, :], ang.sin()[:, None, :]


def tower(W: dict, v: dict, patches: np.ndarray, grid, keep: dict) -> torch.Tensor:
    W = {k: t.to(DT) for k, t in W.items()}
    hidden = v["hidden_size"]
    heads = v["num_attention_heads"]
    dim = hidden // heads
    gh, gw = grid
    x = torch.from_numpy(patches).to(DT) @ W["vision_encoder.patch_conv.weight"].type(DT).reshape(hidden, -1).T
    x = rms(x, W["vision_encoder.ln_pre.weight"])
    if keep is not None:
        keep["embed"] = x.clone()
    cos, sin = rotary(gh, gw, dim, v["rope_theta"])
    for i in range(v["num_hidden_layers"]):
        p = f"vision_encoder.transformer.layers.{i}."
        y = rms(x, W[p + "attention_norm.weight"])
        q = (y @ W[p + "attention.wq.weight"].T).reshape(-1, heads, dim)
        k = (y @ W[p + "attention.wk.weight"].T).reshape(-1, heads, dim)
        vv = (y @ W[p + "attention.wv.weight"].T).reshape(-1, heads, dim)
        q, k = rope2d(q, cos, sin), rope2d(k, cos, sin)
        qf, kf, vf = q.transpose(0, 1).float(), k.transpose(0, 1).float(), vv.transpose(0, 1).float()
        a = torch.softmax((qf @ kf.transpose(-2, -1)) * (dim**-0.5), -1)
        o = (a @ vf).to(DT).transpose(0, 1).reshape(-1, hidden)
        x = x + o @ W[p + "attention.wo.weight"].T
        y = rms(x, W[p + "ffn_norm.weight"])
        g = y @ W[p + "feed_forward.w1.weight"].T
        u = y @ W[p + "feed_forward.w3.weight"].T
        act = torch.nn.functional.silu(g.float()).to(DT) * u
        x = x + act @ W[p + "feed_forward.w2.weight"].T
        if keep is not None:
            if i == 0:
                keep["block0"] = x.clone()
            keep.setdefault("all", []).append(x.clone())
    x = rms(x, W["pre_mm_projector_norm.weight"])
    # patch merger: each 2 x 2 block's patches channel-major, as F.unfold orders them
    grid4 = x.float().view(gh, gw, hidden).permute(2, 0, 1).unsqueeze(0)
    unfold = torch.nn.functional.unfold(grid4, kernel_size=2, stride=2)[0]
    merged = unfold.view(hidden, 2, 2, -1).reshape(-1, unfold.shape[-1]).t().to(DT)
    if keep is not None:
        keep["merged"] = merged.clone()
    x = merged @ W["patch_merger.merging_layer.weight"].T
    x = x @ W["vision_language_adapter.w_in.weight"].T
    x = torch.nn.functional.gelu(x.float(), approximate="tanh").to(DT)
    x = x @ W["vision_language_adapter.w_out.weight"].T
    return x


def dump(path: Path, name: str, t: torch.Tensor) -> None:
    t.float().reshape(-1).numpy().astype(np.float32).tofile(path / f"{name}.f32")


def main() -> None:
    global DT
    if len(sys.argv) > 1 and sys.argv[1] == "--bf16":
        DT = torch.bfloat16
        del sys.argv[1]
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    v = vision_config(model)
    W = load_weights(model, v)
    torch.set_num_threads(16)
    for i, src in enumerate(sys.argv[3:]):
        img = Image.open(src)
        patches, grid = process(img, v)
        keep: dict = {}
        with torch.no_grad():
            feats = tower(W, v, patches, grid, keep)
        d = out / f"case{i}"
        d.mkdir(parents=True, exist_ok=True)
        patches.tofile(d / "patches.f32")
        merge_order(patches, grid).tofile(d / "patches_merge.f32")
        for name, t in (("embed", keep["embed"]), ("block0", keep["block0"]), ("blocks", keep["all"][-1]), ("merged", keep["merged"]), ("features", feats)):
            dump(d, name, t)
        torch.stack(keep["all"]).float().numpy().astype(np.float32).tofile(d / "all.f32")
        (d / "grid.json").write_text(json.dumps({"grid": list(grid), "tokens": int(feats.shape[0]), "source": Path(src).name, "image_size": list(img.size)}))
        print(f"case{i}: {Path(src).name} grid {grid} -> {feats.shape[0]} tokens, |features| rms {feats.float().pow(2).mean().sqrt():.4f}", flush=True)


if __name__ == "__main__":
    main()
