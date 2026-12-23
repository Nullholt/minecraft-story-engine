# Minecraft Story Engine

> **No game client. No Blender. 0% AI video.**
> A custom C++17 CPU voxel software rasterizer + Python choreography & spatial audio pipeline that renders continuous one-take 4K 60fps Minecraft-style story shorts locally on CPU.

---

### Want the Full 1-Prompt Agent `SKILL.md` + Master Prompt?
This repo contains the open-source C++17 rasterizer and Python rendering pipeline.
If you want the turnkey **Agent `SKILL.md` + Master Prompt** (automated story scripting, word-level voice alignment, camera choreography rules, contact-sheet QA gates, and 4K60 mastering for Claude / Cursor / Codex / Gemini):

**Grab it free at [nullholt.com](https://nullholt.com)** — paste the X post link from **[@Nullholt](https://x.com/Nullholt)** to unlock.

---

## Architecture

Every frame is rendered deterministically from code on CPU with zero GPU drivers, zero game client capture, and zero generative video diffusion:

| Component | File | What It Does |
| :--- | :--- | :--- |
| **C++17 Software Rasterizer** | `src/rast.cpp` | Perspective-correct quad/triangle rasterizer (`16-wide AVX-512` on x86-64 + bit-faithful portable C++17 fallback on Apple Silicon ARM64 & standard x86), trilinear mipmaps with alpha-coverage preservation, vanilla lightmap curve, frustum/chunk culling, 3-channel Dijkstra flood lighting, ordered-dithered sky + sunrise glow, supersampled box resolve, and multi-radius bloom. |
| **Bindings & Transforms** | `src/mc.py` | `ctypes` bridge to `librast.dylib` / `librast.so`, texture atlas & animated strip loader, 4x4 transform stack, opaque & sorted translucent frame batches. |
| **Voxel World & Lighting** | `src/world.py` | `224 x 64 x 224` voxel world grid, chunked static mesh builder, per-vertex AO, 3-channel block/sky light flood, procedural biome terrain and structures. |
| **Articulated Entities** | `src/ents.py` | Hierarchical rigged voxel character and mob assemblies (pivoted limbs, head look-at, eyelids, held items, hit flash). |
| **FX & Atmosphere** | `src/fx.py` | Particle emitters, weather, celestial bodies (sun/moon/clouds), animated water, and surface dust. |
| **One-Take Spline Camera** | `src/cam.py` | Uncut Catmull-Rom spline camera with dynamic entity tracking and FOV easing. |
| **Episode Choreography** | `src/show.py` | Reference timeline choreography driven strictly by aligned word timestamps (`audio/words_t.json`). |
| **Renderer & Mastering** | `src/render.py`, `src/final.py` | Per-frame lighting/caption composition and chunked parallel `FFmpeg` H.264 `BT.709` (`yuv420p`, `60fps`, `+faststart`) 1080p/4K exporter. |
| **Spatial Audio & Score** | `src/audio.py`, `src/score.py` | 3D distance-attenuated/panned SFX placement, synthesized accents, MIDI/SoundFont score, and `-16 LUFS` loudness mastering. |
| **Voice Alignment & QA** | `src/align.py`, `src/retime.py`, `src/voice.py`, `src/check.py`, `src/glitch.py` | Forced alignment, silence tightening, PSOLA retiming, camera/actor collision & line-of-sight auditing, and single-frame glitch detection. |

---

## Quickstart (macOS Apple Silicon & Linux)

### 1. Compile the C++17 Rasterizer
```bash
bash src/build.sh
```
This automatically builds `src/librast.dylib` on macOS (`arm64` or `x86_64`) or `src/librast.so` on Linux (`-march=native`, enabling the 16-wide AVX-512 path automatically on supported x86-64 CPUs).

### 2. Run the Standalone C++ Smoke Test (Zero Python Deps)
```bash
# macOS
c++ -O3 -std=c++17 tools/smoke_test.cpp src/librast.dylib -Wl,-rpath,@loader_path/../src -o tools/smoke_test && ./tools/smoke_test

# Linux
g++ -O3 -std=c++17 tools/smoke_test.cpp src/librast.so -Wl,-rpath,'$ORIGIN/../src' -o tools/smoke_test && ./tools/smoke_test
```
Outputs `smoke_test.ppm` rendered completely by `rast.cpp` on CPU.

### 3. Install Python Pipeline Dependencies
Requires **Python 3.10+** and **FFmpeg**.
```bash
pip install -r requirements.txt
```

---

## Assets & Copyright Notice

**Zero copyrighted third-party game textures, sounds, or music are redistributed in this repository.** This is an independent open-source engine and is **not affiliated with or endorsed by Mojang AB or Microsoft.**

To run the full scene renderer (`src/render.py` / `src/final.py`), choose either:

1. **Synthesize original CC0 procedural assets** (instant local test, zero external files needed):
   ```bash
   python3 tools/generate_procedural_assets.py
   ```
   This reads `assets/ASSET_MANIFEST.json` and generates original procedural pixel textures under `tex/` and synthesized foley under `audio/mc/`.
2. **Use your own legally owned resource pack / local assets:**
   Place your own `.png` textures under `tex/` and `.wav`/`.ogg` sounds under `audio/mc/` matching the relative paths listed in `assets/ASSET_MANIFEST.json`. For background music, supply your own track or synthesize an original score with `src/score.py` (set `SF2_PATH` to a local SoundFont such as `FluidR3_GM.sf2`).

---

## Built By
Shared free by **[@Nullholt](https://x.com/Nullholt)** — more pure-code engines and agent skills at **[nullholt.com](https://nullholt.com)**.

Licensed under the [MIT License](LICENSE).
