# HandDive benchmarks

Every number here comes from a timer around a real call on one machine. Raw output is in
[`bench/results/native.json`](bench/results/native.json) and
[`bench/results/laya.json`](bench/results/laya.json). Re-run them yourself:

```powershell
handdive bench --wav bench/fixtures/command.wav --hand <photo of a hand> --json my-run.json
python engine/laya_worker.py --bench      # optional System 1
```

## Machine

| Part | Value |
|---|---|
| CPU | Intel Core i7-14700HX (20 cores / 28 threads) |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU, 8 GB (driver 572.16) + Intel UHD Graphics |
| RAM | 31.7 GB |
| Camera | built-in "HD Webcam", 640×360 YUYV at 30 fps (picked by HandDive) |
| Display | 1920×1080 at 125 % |
| OS | Windows 11 Home 10.0.26200 |
| Runtimes | Rust 1.100.1 · rune `b3efd07` · ONNX Runtime 1.24.4 (DirectML 1.15.4) · llama.cpp b13465 (CUDA 12.4) |
| Date | 18 Dec 2026 |

## Hand tracking (MediaPipe palm + landmark models, ONNX Runtime)

| | DirectML (RTX 4070) | CPU, 2 threads |
|---|---:|---:|
| Palm detector, p50 / p95 | 1.35 / 1.46 ms | 5.52 / 6.25 ms |
| Hand landmarks, p50 / p95 | 1.56 / 1.73 ms | 2.42 / 2.65 ms |

Measured 100× each on a still photo of a hand ([CC0, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Left_Hand_of_a_Female_Human.png)).

Live webcam, 300 frames, CPU default: **30.3 fps** from the camera, **3.0 ms** mean work per frame,
11.8 ms p95. While no hand is tracked the palm detector runs on every third frame only, which is why the
p50 is near zero.

Whole app (final 18 MB build), sampled over 10 s from the process counters. Camera off: **140 MB**.
Camera on:

| Hands on | RAM (working set) | CPU |
|---|---:|---:|
| CPU (default) | 247 MB | 27 % of one core |
| DirectML GPU (`HANDDIVE_HANDS=gpu`) | 460 MB | 23 % of one core |

CPU is the default: it uses half the RAM for about the same CPU, and it leaves the RTX to LFM3-Omni.
Before ONNX Runtime's thread spinning was turned off and the hand search was throttled, the CPU path
used 2.3 cores; that is fixed.

## LFM3-Omni-2B on CUDA (llama.cpp, Q4_K_M + mmproj Q8_0)

| Metric | Value |
|---|---:|
| Sidecar start to ready (weights from disk) | **1.42 s** |
| VRAM in use: before → loaded → after requests → after idle stop | 0 → 2,417 → 2,451 → **0 MB** |
| Sidecar RAM | 1,825 MB (only while loaded) |
| Speech → text, 3.55 s clip, first request | **217 ms** (69 prompt tokens in 147 ms), text: “Open a new tab and search for Rust tutorials.” |
| Screenshot + 36 elements → one tool call, first request | **352 ms** (1,386 prompt tokens in 208 ms, 24 tokens out) |
| Decode speed | 174 tok/s |

Repeat requests with an identical prompt hit llama.cpp's prompt cache (4 prompt tokens), so they are
faster (68 ms for speech, 155 ms for planning); the table uses the first, uncached request.
The planning test ran on Windows Calculator with the goal “Calculate 7 plus 8”: the model answered
`type_into {"id": 22, "text": "+"}`, a usable but not ideal step. A 2B general model is fast, not
infallible, which is why HandDive tries cheaper exact paths first (below).

## Native agent (`handdive bench`)

| Operation | p50 | p95 | n |
|---|---:|---:|---:|
| Screen capture, 1920×1080 | 21.6 ms | 23.6 ms | 60 |
| Downscale to 1280 px + JPEG (142 KB) | 23.5 ms | 24.7 ms | 60 |
| Windows OCR of the full screenshot (60 lines) | 83.0 ms | 101.1 ms | 10 |
| Accessibility tree, foreground window (61 elements, 330 nodes) | 123.1 ms | 131.4 ms | 10 |
| Cursor move (SendInput) | 0.022 ms | 0.029 ms | 200 |

## Command routing in the demo

“Open the Rust playground” on rust-lang.org: the on-screen word match (System 0) found the single
“Playground” link and clicked it **143 ms** after the command arrived, without calling a model.
Without it, the first take of the demo let LFM3-Omni plan, and it picked “New Tab” instead.

## laya-browser System 1 (optional, PyTorch CUDA)

Load 5.0 s · peak GPU memory 1,560 MB · process RSS 1,597 MB (that is why it is off by default).

| Page (real accessibility tree) | Back to back p50 | After 1.5 s idle p50 |
|---|---:|---:|
| Calculator (39 actions) | 35.3 ms | 48.2 ms |
| Edge on rust-lang.org (29 actions) | 51.7 ms | 94.5 ms |

It picked the right target for “Open the Rust Playground” (Playground, 0.78) and “Go to the install
page” (Install, 0.79), but also clicked “Open Navigation” with 0.81 confidence for an off-topic goal.
HandDive only takes a laya click when the target label shares a word with your command.
