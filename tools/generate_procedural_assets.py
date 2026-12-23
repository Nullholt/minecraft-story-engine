#!/usr/bin/env python3
"""
Synthesize original CC0 procedural placeholder textures and foley WAVs from
assets/ASSET_MANIFEST.json so the voxel engine compiles and renders out-of-the-box
without bundling any copyrighted third-party game assets.

For authentic resource-pack visuals/audio, replace files under tex/ and audio/mc/
with your own legally owned local asset pack.
"""
import hashlib
import json
import math
import os
import wave
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "assets", "ASSET_MANIFEST.json")

PALETTE_HINTS = {
    "grass": (96, 168, 72),
    "leaf": (68, 128, 56),
    "leaves": (68, 128, 56),
    "oak": (156, 122, 74),
    "spruce": (108, 78, 48),
    "birch": (214, 206, 186),
    "planks": (166, 128, 78),
    "stone": (132, 134, 138),
    "cobble": (118, 120, 124),
    "dirt": (134, 96, 66),
    "sand": (218, 204, 152),
    "water": (56, 112, 212),
    "copper": (196, 114, 82),
    "oxidized": (82, 164, 134),
    "weathered": (106, 156, 118),
    "exposed": (160, 124, 102),
    "iron": (212, 214, 218),
    "gold": (244, 208, 62),
    "fire": (255, 146, 42),
    "lava": (236, 98, 28),
    "lantern": (255, 206, 104),
    "redstone": (214, 38, 34),
    "pumpkin": (212, 118, 32),
    "zombie": (86, 136, 74),
    "bee": (236, 192, 48),
    "sun": (255, 246, 204),
    "moon": (228, 234, 248),
    "cloud": (245, 248, 255),
}


def pick_color(name: str):
    low = name.lower()
    for key, rgb in PALETTE_HINTS.items():
        if key in low:
            return rgb
    h = hashlib.sha256(name.encode()).digest()
    return (80 + h[0] % 130, 80 + h[1] % 130, 80 + h[2] % 130)


def make_texture(name: str, w: int, h: int) -> Image.Image:
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    base = np.array(pick_color(name), dtype=np.float32)
    noise = rng.normal(0.0, 18.0, size=(h, w, 1))
    rgb = np.clip(base[None, None, :] + noise, 0, 255).astype(np.uint8)
    alpha = np.full((h, w, 1), 255, dtype=np.uint8)
    if any(k in name.lower() for k in ("water", "glass", "ice")):
        alpha[:] = 180
    elif any(k in name.lower() for k in ("grass_short", "flower", "poppy", "dandelion", "sapling", "fern")):
        alpha[: max(1, h // 4), :, :] = 0
        alpha[:, : max(1, w // 4), :] = 0
        alpha[:, w - max(1, w // 4) :, :] = 0
    rgba = np.concatenate([rgb, alpha], axis=2)
    return Image.fromarray(rgba, mode="RGBA")


def make_sound(name: str, path: str, sr: int = 48000):
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    dur = 0.28
    n = int(sr * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    freq = 180.0 + (seed % 520)
    env = np.exp(-t * 14.0)
    sig = (0.35 * np.sin(2.0 * math.pi * freq * t) + 0.15 * rng.normal(0, 1, n)) * env
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main():
    data = json.load(open(MANIFEST, "r", encoding="utf-8"))
    for rel, meta in data["textures"].items():
        dst = os.path.join(ROOT, "tex", rel)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            make_texture(rel, int(meta["width"]), int(meta["height"])).save(dst)
    for rel in data["sounds"]:
        dst = os.path.join(ROOT, "audio", "mc", rel)
        if not os.path.exists(dst):
            make_sound(rel, dst)
    print(f"Generated {len(data['textures'])} procedural textures and {len(data['sounds'])} procedural sounds.")


if __name__ == "__main__":
    main()
