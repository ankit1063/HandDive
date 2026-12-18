<div align="center">

<img src="assets/icon.svg" width="88" alt="HandDive logo">

# HandDive

**Point. Pinch. Speak. Your computer does it, and nothing leaves your machine.**

A native Rust desktop app that lets you drive Windows with easy hand gestures from your webcam and
with your voice. Hand tracking runs in **3 ms a frame**; speech and screenshots go to
[LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) on your **NVIDIA GPU (CUDA)**, which hears a
command in **0.22 s** and picks the next click from a screenshot in **0.35 s**. The UI is
[rune](https://github.com/anomalyco/rune).

![Rust](https://img.shields.io/badge/Rust-native-orange?logo=rust)
![UI](https://img.shields.io/badge/UI-rune-22e4ff)
![CUDA](https://img.shields.io/badge/LFM3--Omni-CUDA-76b900?logo=nvidia)
![Cloud](https://img.shields.io/badge/cloud%20calls-0-3ee58f)
![License](https://img.shields.io/badge/license-MIT-blue)

<img src="docs/demo.gif" width="800" alt="HandDive demo: a hand pinches 7 + 8 = on Calculator, then the spoken command Open the Rust playground opens it">

<sub>▶ <a href="docs/demo.mp4">demo.mp4</a> (18 s, 300 KB). Real cursor, real clicks, real models on an RTX 4070 laptop.
The hand is scripted (<code>handdive --demo</code>): a recorder can't raise one, so a synthetic hand feeds the same gesture engine the webcam does.</sub>

</div>

---

## Where the idea came from

HandDive started as a small browser game: **Neon Survival**, a full-screen fruit-slicing game where
your index finger, tracked by the webcam, is the blade. It is still in the repo as
[`extras/neon-playground.html`](extras/neon-playground.html).

Playing it showed something useful: a fingertip tracked at camera speed is already precise enough
to aim at things on a screen. If it can slice a watermelon, it can move a cursor and click a button.

At the same time, [DeskDive](https://github.com/lymvista/DeskDive) and
[freefall](https://github.com/walidboulanouar/freefall) were showing what voice-driven desktop agents
can do: you talk, a model reads the screen, an executor clicks. They are voice-only, though, and they
usually lean on cloud models.

HandDive puts the two together:

- **Hands** for everything that should feel instant: moving, clicking, dragging, scrolling.
- **Voice** for everything that needs understanding.
- **All of it on your own hardware.** [LFM3-Omni](https://huggingface.co/LiquidAI/LFM3-Omni-2B) hears
  and sees on your GPU, and [laya-browser](https://huggingface.co/cklxx/laya-browser) can make fast
  single-step decisions.

The first version ran in the browser on WebGPU. It worked, but it ate too many resources on a laptop,
so HandDive became the native Rust app it is today.

## Why HandDive

[DeskDive](https://github.com/lymvista/DeskDive) and [freefall](https://github.com/walidboulanouar/freefall)
showed the loop: you talk, a model looks at the screen, an executor clicks. HandDive keeps that loop and adds
the thing you already point with: **your hand**. Moving, clicking, dragging and scrolling never wait for a model.
Spoken commands go to a local omni model that hears audio directly and sees the screenshot.

| | DeskDive | freefall | **HandDive** |
|---|---|---|---|
| Input | voice + text | voice + text | **hand gestures** + voice + text |
| Speech | Whisper STT or Gemini Live | whisper.cpp or cloud realtime | **LFM3-Omni hears the audio itself** (no separate STT) |
| Planner | cloud or local LLM / VLM | cloud or local LLM / VLM | **exact on-screen match → laya-browser (optional) → LFM3-Omni on CUDA** |
| Reads the screen as | screenshots | screenshots | screenshot **+ UI Automation tree + on-device OCR** (click `#12 Search`, not pixels) |
| App | Rust CLI / MCP | Swift + Python | **one Rust desktop app (rune UI)** |
| Needs an API key | optional | optional | **never** |

## How it works

```mermaid
flowchart LR
  CAM[Webcam 640×360] -->|latest frame only| HANDS["hands thread<br/>palm + landmark ONNX<br/>3 ms/frame"]
  HANDS --> FSM["gesture engine<br/>One-Euro filter, pinch debounce"]
  FSM -->|move / click / drag / scroll| GATE{"safety gate<br/>Esc Esc · 👍 confirm"}
  FSM -->|fist| MIC["audio thread<br/>push-to-talk"]
  MIC -->|16 kHz wav| LFM["LFM3-Omni-2B<br/>llama.cpp · CUDA<br/>starts on demand, unloads when idle"]
  LFM -->|transcript| AGENT["agent thread"]
  OBS["screen capture · UI Automation · Windows OCR"] --> AGENT
  AGENT -->|"1. instant commands<br/>2. on-screen word match<br/>3. laya-browser (opt.)<br/>4. screenshot → LFM3 tool call"| GATE
  GATE --> EXEC[mouse + keyboard]
  UI["rune window<br/>(Intel iGPU)"] -.-> HANDS & AGENT
```

**Built to stay light.** Each stage is its own thread and none of them queue:

- The camera writes into a single-slot mailbox. If tracking ever falls behind, old frames are dropped instead of piling up.
- While no hand is visible, the palm detector runs on every third frame. Once a hand is found, each frame is a single 224×224 landmark pass, as in MediaPipe.
- ONNX Runtime threads sleep between frames instead of spinning. The models load when you press **Start** and are freed 5 s after you press **Stop**.
- LFM3-Omni runs in a `llama-server` sidecar. Making a fist starts it, so the 1.4 s load overlaps with you talking. It stops after 8 idle minutes and gives back all 2.4 GB of VRAM.
- The sidecar lives in a kill-on-close job object, so it can never outlive HandDive.
- A **GPU semaphore** lets one model job run at a time. While it runs, hand tracking drops to half rate so the two never fight over the card.
- rune draws the window on the integrated GPU, leaving the RTX for inference.

## Gestures

| Gesture | Does |
|---|---|
| 🖐 open hand inside the frame | moves the cursor (palm centre, so it stays put while you pinch) |
| 🤏 thumb + index pinch | click · hold ~0.4 s to drag |
| 🤌 thumb + middle pinch | right click |
| ✌️ two fingers up, move up/down | scroll |
| ✊ fist (hold) | push to talk, open your hand to send |
| 👍 / 👎 | confirm a held action / cancel or stop |
| 🤘 | pause or resume gesture control |
| Esc Esc | stop everything, from any app |

Short spoken commands never touch a model ("scroll down", "new tab", "go back", "press ctrl t",
"type hello"). Risky steps (closing windows, deleting, paying, sending, `win+…` chords) wait for a 👍.

## Quick start (Windows 10/11)

```powershell
git clone https://github.com/ankit1063/HandDive; cd HandDive
cargo build --release                 # Rust 1.85+ and the MSVC build tools
.\target\release\handdive.exe setup   # downloads runtimes + models once (~2.4 GB with CUDA, ~1.7 GB without)
.\target\release\handdive.exe         # opens the window
```

Press **Start** and put your hand in front of the camera. Other commands:

- `handdive --camera`: start the camera with the window.
- `handdive --dry-run`: log actions instead of performing them.
- `handdive bench`: measure this machine.
- `handdive hands-test --image hand.jpg --out check`: draw the 21 landmarks on a photo.
- `handdive doctor`: show what HandDive can see.

Without an NVIDIA GPU, `setup` fetches the CPU build of llama.cpp instead. It is slower, but it works the same.

Optional System 1, [laya-browser](https://huggingface.co/cklxx/laya-browser), needs Python and CUDA PyTorch and about 1.6 GB of RAM:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r engine/requirements.txt
python engine/laya_worker.py          # then click the "laya" pill in HandDive
```

## Benchmarks (this laptop, real runs)

i7-14700HX · RTX 4070 Laptop GPU 8 GB · 32 GB RAM · Windows 11 · 1920×1080 at 125 %. Full tables:
[BENCHMARKS.md](BENCHMARKS.md).

| What | Measured |
|---|---:|
| Hand tracking per frame, live webcam (CPU default) | **3.0 ms** mean, 30 fps |
| Palm detector / landmarks on DirectML | 1.35 / 1.56 ms |
| LFM3-Omni ready from cold (CUDA) | **1.42 s** |
| Speech → text, 3.5 s clip | **217 ms**, word for word |
| Screenshot + 36 elements → next action | **352 ms** (1,386 prompt tokens) |
| Decode | 174 tok/s |
| “Open the Rust playground” → click (on-screen match) | **143 ms** |
| VRAM while LFM3-Omni is loaded → after idle | 2.4 GB → **0** |
| App RAM: idle / camera on | **140 MB** / 247 MB |
| App CPU with camera on | 27 % of one core |
| Screen capture / OCR / UI tree | 21.6 / 83 / 123 ms |

## Size

| Piece | Size |
|---|---|
| `handdive.exe` (release, stripped, lean rune features) | **18 MB** |
| Rust source | ~4,800 lines in 13 files |
| Hand models (MediaPipe via opencv_zoo) | 8 MB |
| LFM3-Omni Q4_K_M + mmproj Q8_0 | 1.6 GB, loaded only while you use your voice |
| ONNX Runtime + DirectML / llama.cpp CUDA | 36 MB / 750 MB, in `%LOCALAPPDATA%\HandDive` |

## Privacy and safety

- No network calls at runtime; `setup` is the only thing that downloads. Camera frames, audio and screenshots stay in memory.
- The model server listens on `127.0.0.1` only. On-screen text is treated as data, never instructions.
- Every action passes the safety gate. Risky actions need your 👍, and Esc Esc or 👎 stops a running command.

## Project layout

```
src/app.rs       rune window + thread pipeline (camera, hands, audio, agent, reaper, demo)
src/hands.rs     palm detector + landmark model, ROI tracking, rotation-aware crops
src/gestures.rs  pose classifier, One-Euro filter, pinch/drag/scroll/talk state machine
src/brain.rs     llama.cpp sidecar, GPU semaphore, speech-to-text and tool-calling planner
src/agent.rs     instant commands → on-screen match → laya → LFM3-Omni loop
src/observe.rs   screen capture, UI Automation tree, Windows OCR
src/input.rs     mouse/keyboard executor + safety gate
src/camera.rs, voice.rs, platform.rs, setup.rs, bench.rs
engine/          optional laya-browser worker (Python)
extras/          the original neon slicing game HandDive grew out of
```

## Limitations

- Windows first: the UI Automation tree, OCR, kill switch and DirectML are Windows APIs.
- Primary display only.
- LFM3-Omni is a 2B general model, not a computer-use specialist. It is quick but sometimes picks a weak step, so HandDive tries exact matches first and stops if the model repeats itself.
- The gestures were tuned with a scripted hand and a short live check. Thresholds (`PINCH_ON`, `ZONE`) live at the top of `src/gestures.rs`.

## Support HandDive

If HandDive is useful to you, you can support its development over UPI (India):

**UPI ID: `ankit34567@oksbi`**

Paying from a phone? [Open in your UPI app](upi://pay?pa=ankit34567@oksbi&pn=Ankit&cu=INR).

Stars, issues and pull requests help too.

## Credits and licenses

HandDive is MIT. It downloads, but does not bundle:

- LFM3-Omni-2B GGUF weights (LFM Open License v1.0).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
- MediaPipe hand models via [opencv_zoo](https://huggingface.co/opencv) (Apache-2.0).
- ONNX Runtime and DirectML (MIT).
- [laya-browser](https://huggingface.co/cklxx/laya-browser) (Apache-2.0).

UI by [rune](https://github.com/anomalyco/rune) (MIT). Inspired by DeskDive and freefall.
