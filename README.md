<div align="center">

<img src="assets/icon.svg" width="88" alt="HandDive logo">

# HandDive

**Point. Pinch. Speak. Your computer does it, and nothing leaves your machine.**

A native Rust desktop app that lets you drive Windows with easy hand gestures from your webcam, finger
snaps and your voice, and that **talks back**. Hand tracking runs in **3 ms a frame**. Everything that needs
understanding runs on your **NVIDIA GPU (CUDA)**:

- [LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) is the **ears and eyes**: it hears a command in
  **0.22 s** and reads screenshots.
- [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) is the **brain**: it answers questions out loud and
  plans the next step from what is on screen in **~0.35 s**.
- [laya-cua](https://huggingface.co/sodan/laya-cua) and [laya-browser](https://huggingface.co/cklxx/laya-browser)
  are the **reflexes**: tiny models that say what kind of step comes next, whether the task is done, and
  which element to click.

**Ava**, a 3D lip-synced avatar ([townbox/ava](https://huggingface.co/spaces/townbox/ava): TalkingHead +
HeadAudio + Silero VAD), lives inside the HandDive window. Just talk to her, no button to hold: she hears you
hands-free, HandDive answers or acts with the models above, and she says the result with her lips in sync.
The window stays on top (and can be see-through), so you can watch it work on the apps behind it. The UI is
[rune](https://github.com/anomalyco/rune).

![Rust](https://img.shields.io/badge/Rust-native-orange?logo=rust)
![UI](https://img.shields.io/badge/UI-rune-22e4ff)
![CUDA](https://img.shields.io/badge/LFM3%20%2B%20laya-CUDA-76b900?logo=nvidia)
![Cloud](https://img.shields.io/badge/cloud%20calls-0-3ee58f)
![License](https://img.shields.io/badge/license-MIT-blue)

<a href="docs/demo-ava.mp4"><img src="docs/demo-ava.gif" width="800" alt="HandDive with Ava: a 3D avatar inside the window answers questions and opens YouTube, a search, the weather and This PC by voice"></a>

<sub>▶ Click for <a href="docs/demo-ava.mp4">demo-ava.mp4</a> with sound (64 s, 1 MB). A real run on an RTX 4070 laptop: Ava hears six spoken
requests (a recorded voice fed to her mic), HandDive answers and acts with its local models, and she replies with lip-sync.
Questions, YouTube, a YouTube search, a Google search, "what am I looking at?" and This PC.</sub>

<details><summary>Earlier demo: gestures on Calculator (18 s)</summary>

<img src="docs/demo.gif" width="800" alt="HandDive demo: a hand pinches 7 + 8 = on Calculator, then the spoken command Open the Rust playground opens it">

<sub>▶ <a href="docs/demo.mp4">demo.mp4</a> (18 s, 300 KB). Real cursor, real clicks, real models on an RTX 4070 laptop.
The hand is scripted (<code>handdive --demo</code>): a recorder can't raise one, so a synthetic hand feeds the same gesture engine the webcam does.</sub>

</details>

</div>

---

## Ava

Press **👩 Ava** in the window (or start with `handdive --ava`). The first time, HandDive fetches her page
and 3D model from the Space at a pinned revision (~45 MB) into `%LOCALAPPDATA%\HandDive\ava`. Then:

```mermaid
flowchart LR
  MIC["Ava's mic + Silero VAD<br/>(hands-free, barge-in)"] -->|16 kHz turn| BRIDGE["bridge worker<br/>(replaces her WebGPU model)"]
  BRIDGE -->|127.0.0.1| ASR["LFM3-Omni hears it"]
  ASR --> AGENT["agent: answer, open, click<br/>LFM3-1.7B · laya · LFM3-Omni"]
  AGENT -->|reply text| TTS["Windows voice → samples"]
  TTS --> LIPS["Ava speaks, HeadAudio lip-sync"]
```

- Nothing runs in the browser but her face and ears: her own 1.6 GB in-browser model is never downloaded.
  Every answer and action comes from HandDive's models on your NVIDIA GPU.
- Her page is served from `127.0.0.1` with its web-font links removed, so she makes no outside requests.
- She is a Chrome (or Edge) app window with its own profile, placed inside the HandDive window as a child.
  It closes with HandDive, even after a crash.
- Press **Start talking** once (browsers need one click before a page may use the mic and play sound).
  Talk over her to interrupt.
- **Hide Ava** closes her and frees her memory (~250 MB). The small built-in face comes back.
- **Start** brings her in and she is listening at once: HandDive presses her Start talking for you.
- **She looks at you.** A 230 KB face detector (YuNet) finds your face in the camera five times a second
  and her eyes and head turn toward it.
- **She reacts.** Curious while she thinks, a smile when she answers, a thumbs-up when an action worked,
  a wave when you say hello. When something fails she looks unhappy, shrugs and takes her glasses off.
- **She only says "Done" when it is done.** She says "Opening YouTube." first, HandDive does it and checks
  that the window really appeared, and only then does she say "Done, YouTube is open." Each line is streamed
  to her as it is said, so her voice stays in step with what happens on screen.

### Things she can do right away (no model, real data)

| Say | What happens |
|---|---|
| "How much memory am I using?" | real numbers from Windows, and Task Manager opens |
| "What is my CPU usage?" / "How much disk space do I have?" / "Battery?" / "What time is it?" | real numbers, spoken |
| "Create a new folder called Notes on the desktop" (or in Downloads, Documents...) | the folder is made and opened |
| "Open my computer" / "this PC" / "my laptop" / "file manager" | This PC or Explorer opens, checked |
| "Open my computer and create a new folder called Ideas" | both steps, in order |

**Speed.** The models stay loaded while Ava is shown, the brain's system prompt and tools are prefilled
once so each turn only prefills what changed, and llama.cpp reuses its KV cache across turns
(`--cache-reuse`). vLLM and SGLang have no official Windows builds, and exllamav2 does not support the LFM
architecture, so llama.cpp on CUDA stays the runtime.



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
| Planner | cloud or local LLM / VLM | cloud or local LLM / VLM | **exact on-screen match → laya-cua + laya-browser → LFM3-1.7B → LFM3-Omni, all on CUDA** |
| Talks back | yes | yes | **yes, Windows' built-in voice (no download, no GPU)** |
| Reads the screen as | screenshots | screenshots | screenshot **+ UI Automation tree + on-device OCR** (click `#12 Search`, not pixels) |
| App | Rust CLI / MCP | Swift + Python | **one Rust desktop app (rune UI)** |
| Needs an API key | optional | optional | **never** |

## How it works

```mermaid
flowchart LR
  CAM[Webcam 640×360] -->|latest frame only| HANDS["hands thread<br/>palm + landmark ONNX<br/>3 ms/frame"]
  HANDS --> FSM["gesture engine<br/>One-Euro filter, pinch debounce"]
  FSM -->|move / click / double click / drag / scroll| GATE{"safety gate<br/>Esc Esc · 👍 confirm"}
  SNAP["snap listener<br/>🫰 + gesture combos"] --> GATE
  FSM -->|fist| MIC["audio thread<br/>push-to-talk"]
  MIC -->|16 kHz wav| EARS["LFM3-Omni-2B · ears + eyes<br/>llama.cpp · CUDA"]
  EARS -->|transcript| AGENT["agent thread"]
  OBS["screenshot → UI Automation tree + Windows OCR"] --> AGENT
  AGENT -->|"1. instant keys / open app or site<br/>2. on-screen word match<br/>3. laya-cua: kind of step, done?<br/>4. laya-browser: which element<br/>5. LFM3-1.7B: answer or plan<br/>6. LFM3-Omni: read the screenshot"| GATE
  AGENT -->|answers, results| TTS["voice reply<br/>Windows SAPI"]
  GATE --> EXEC[mouse + keyboard + app launcher]
  UI["rune window<br/>avatar · see-through · on top"] -.-> HANDS & AGENT
```

**Built to stay light.** Each stage is its own thread and none of them queue:

- The camera writes into a single-slot mailbox. If tracking ever falls behind, old frames are dropped instead of piling up.
- While no hand is visible, the palm detector runs on every third frame. Once a hand is found, each frame is a single 224×224 landmark pass, as in MediaPipe.
- ONNX Runtime threads sleep between frames instead of spinning. The models load when you press **Start** and are freed 5 s after you press **Stop**.
- LFM3-Omni and LFM3-1.7B each run in their own `llama-server` sidecar. Making a fist starts both, so loading overlaps with you talking. Each stops after 8 idle minutes and gives its VRAM back.
- The laya worker (laya-browser + laya-cua, one Python process on CUDA) works the same way: started on first use, stopped when idle, offline at runtime.
- Every sidecar lives in a kill-on-close job object, so none can outlive HandDive.

**Built to stay reliable.** After every step HandDive takes a fresh frame and checks it:

- **Did anything change?** A 32×18 thumbnail is compared with the last one. A step that changed nothing is
  marked so in the history the planner sees, and two such steps in a row stop the command.
- **Is the plan stale?** If another window came forward while the model was thinking, a click by element
  id is not sent; HandDive looks again.
- **Done yet?** laya-cua's "task done" check ends a command as soon as the screen says it is finished.
- **You stay in charge.** Esc Esc stops everything, 👎 cancels, and moving the mouse yourself pauses a
  running command.
- A **GPU semaphore** lets one model job run at a time. While it runs, hand tracking drops to half rate so the two never fight over the card.
- rune draws the window on the integrated GPU, leaving the RTX for inference.

## Gestures

| Gesture | Does |
|---|---|
| 🖐 open hand inside the frame | moves the cursor (palm centre, so it stays put while you pinch) |
| 🤏 thumb + index pinch | click · **hold ~0.4 s to drag**, open to drop |
| 💍 thumb + ring pinch | **double click** |
| 🤌 thumb + middle pinch | right click |
| ✌️ two fingers up, move up/down | scroll |
| ✊ fist (hold) | push to talk, open your hand to send |
| 👍 / 👎 | confirm a held action / cancel or stop |
| 🤘 | pause or resume gesture control |
| Esc Esc | stop everything, from any app |

**Snap combos** (🫰 a finger snap, "chutki"; the **Snap** switch, on while the camera is on):

| Show, then snap | Does |
|---|---|
| 🫰 snap | open **This PC** (My Computer) |
| ✌️ then 🫰 | open Google Chrome |
| 👍 then 🫰 | new Chrome tab |
| ☝️ then 🫰 | show the desktop |
| 🤘 then 🫰 | screenshot (Snipping Tool) |
| 🫰🫰 double snap | listen for 4 s, hands free, then run what you said |

**Reach.** The cursor now covers the whole screen with a smaller hand movement, and a hand anywhere in
the camera frame steers (clamped at the edges). The **Reach** switch cycles Normal, Wide (default) and Max.

Short spoken commands never touch a model ("scroll down", "new tab", "go back", "press ctrl t",
"type hello"), and neither does opening things:

- "open chrome", "open a new chrome window", "open incognito", "open edge"
- "open my computer" / "this pc", "open downloads", "open settings", "open wifi settings", "open notepad"
- "open youtube", "open gmail", "go to github.com", "open hugging face"
- "search for rust tutorials", "search youtube for lofi", "play lofi on youtube", "search amazon for a mouse"

Questions ("what is on my screen?", "what's the capital of France?") are answered out loud by LFM3-1.7B.
Risky steps (closing windows, deleting, paying, sending, `win+…` chords) wait for a 👍.

## Sharing the screen with the agent

HandDive draws on top of your screen with two click-through windows that never take focus, using the
HandDive reticle set:

| Reticle | When |
|---|---|
| **Gesture glide** (teal crosshair) | your open hand moves the cursor |
| **Pinch target** (locked ring + `SNAP: Images`) | thumb and index close in on an element |
| **Agent drive** (blue ring + `CLICK · laya`) | the agent is about to act, and why it chose that element |
| **Safety gate** (amber ring + `HOLD FOR 👍`) | a risky step waits for your thumbs-up |

- **Do it / Show me.** In *Show me* the agent circles each step, captions it and says it, and you click
  it yourself: a way to learn a workflow instead of watching it happen.
- **Speed profiles.** *Safe glide* moves the cursor visibly to its target (`cursor_glide_ms` = 420),
  *Fast* snaps straight to the UI Automation centre.
- **Human always wins.** Move the mouse while the agent is gliding and it stops at once, yields to you
  for 1.5 s and its reticle turns amber. Esc Esc still stops everything.
- **Magnetic snap.** While your hand steers, the cursor is pulled gently toward the centre of the button
  under it (from the window's accessibility tree, refreshed about once a second only while a hand is
  in view). As thumb and index close in, the reticle locks onto that button, so the pinch lands on its
  centre instead of on hand tremor. The click fires on a clean pinch.
- **Reach.** *Max* is now the default, and *Ultra* moves the cursor across the whole screen with about a
  finger's worth of hand movement.
- **Action log** (off by default, metadata only): held, cancelled, failed and taken-over actions go to
  `%LOCALAPPDATA%\HandDive\audit.log`, to debug bad plans.
- The footer shows live **CPU, app RAM, GPU load and VRAM**.

`handdive overlay-test` shows each reticle for a few seconds.

## One Ava, one voice, one memory

- **One voice.** While Ava is shown, every reply comes out of her mouth with lip-sync, also for commands
  given with the fist or typed. Her own mic ignores you while you hold a fist, so nothing is answered twice.
- **One memory, in PostgreSQL.** HandDive runs its own container, `handdive-postgres`
  (postgres:16-alpine, `127.0.0.1:5434`, data in the `handdive-pgdata` volume), with Docker. It starts the
  container (and Docker Desktop, if needed) when the app opens, and stops it when the app closes. Three tables:
  - `messages`: what you said and what was answered, from Ava, the fist or the text box.
  - `actions`: every step tried and whether it worked.
  - `lessons`: what went wrong on a task, given to the brain the next time a similar task comes up.

  The last exchanges and matching lessons go into every planning step, so Ava remembers you across restarts.
  `handdive memory` shows what is stored. Without Docker, HandDive keeps working with this session's
  context only.
- **She looks at you** when the camera is on (YuNet face detector on a letterboxed 640×640 copy of the
  frame, five times a second).
- **Mic permission** for her page is set in her private browser profile, so she starts listening straight away.

## Thinking, context and barge-in

- **Think first.** For a request with several actions ("search for X, and then open the first result"),
  LFM3-1.7B first writes a short numbered plan (shown in the log as `plan`), and every step after that
  plans against it. Single actions skip this, so they stay fast.
- **One conversation.** The last few exchanges, spoken to Ava, said with the fist or typed, go to the
  brain with every step, so follow-ups keep their context. **Ctrl+Shift+Space** from any app brings
  HandDive forward to type a command or a correction.
- **Barge-in.** Start talking again (fist, or talk over Ava) and the running task stops and is re-planned
  from what you say now. An instant first part ("open YouTube and ...") runs at once while the rest is
  planned, and a search after it stays on that site.
- **Results.** "Open the first / second result" picks the real result links (organic results first, not
  filters or menus), after waiting for the page to load.
- **Delta watching.** When neither the window nor the pixels changed since the last look, the UI tree
  walk and OCR are skipped and the last reading is reused.
- `handdive elements` prints what the agent reads from the window in front, for debugging plans.

## Quick start (Windows 10/11)

```powershell
git clone https://github.com/ankit1063/HandDive; cd HandDive
cargo build --release                 # Rust 1.85+ and the MSVC build tools
.\target\release\handdive.exe setup   # downloads everything once (~3.5 GB models + ~4 GB for laya with CUDA)
.\target\release\handdive.exe         # opens the window
```

Press **Start** and put your hand in front of the camera. Other commands:

- `handdive --camera`: start the camera with the window.
- `handdive --dry-run`: log actions instead of performing them.
- `handdive ask "what is the capital of France?"`: one command or question from the terminal.
- `handdive say "hello"`: test the voice reply.
- `handdive --ava`: open with Ava. `HANDDIVE_CHROME_PROFILE=<folder>` makes browser automation use a
  separate Chrome profile.
- `handdive bench`: measure this machine.
- `handdive hands-test --image hand.jpg --out check`: draw the 21 landmarks on a photo.
- `handdive doctor`: show what HandDive can see.

Without an NVIDIA GPU, `setup` fetches the CPU build of llama.cpp instead. It is slower, but it works the same.

**laya sets itself up.** You do not install Python or run pip. On an NVIDIA machine HandDive fetches
[uv](https://github.com/astral-sh/uv), which brings a private Python 3.12, installs CUDA PyTorch and the laya
packages into `%LOCALAPPDATA%\HandDive\py`, and pre-downloads laya-browser and laya-cua. `setup` does this as
its last step, and the app does it in the background on first launch if it is missing (watch the log, or
click the **laya** pill to retry). Nothing touches your own Python install. Skip it with `setup --no-laya`.

The window: **↻ Refresh** stops what is running, clears the log, restarts the camera and re-checks the models.
**Glass** cycles how see-through the window is, **On top** keeps it above other windows, **Voice replies**
mutes the spoken answers.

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
| LFM3-1.7B: question → spoken answer (warm) | **464 ms** (1,767 prompt tokens, 129 tok/s) |
| LFM3-1.7B: element list → next action (warm) | **337 ms** |
| LFM3-1.7B ready from cold (CUDA) | ~3.5 s |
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
| Rust source | ~6,900 lines in 18 files |
| Hand models (MediaPipe via opencv_zoo) | 8 MB |
| LFM3-Omni Q4_K_M + mmproj Q8_0 | 1.6 GB, loaded only while you use your voice |
| LFM3-1.7B Q4_K_M | 1.1 GB, loaded only while you use your voice |
| laya env (Python, CUDA PyTorch) + laya-browser + laya-cua | ~4 GB on disk, in `%LOCALAPPDATA%\HandDive\py` |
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
src/agent.rs     instant / open → on-screen match → laya-cua → laya-browser → LFM3-1.7B → LFM3-Omni
src/launch.rs    open apps, folders, sites and searches without a model (no shell involved)
src/laya.rs      installs the laya Python env with uv and runs the worker as a sidecar
src/speech.rs    spoken replies (Windows SAPI)
src/snap.rs      finger-snap detector
src/avatar.rs    the small animated face (when Ava is hidden)
src/ava.rs       Ava: fetch, local server, bridge API, window embedding
assets/ava/      the bridge worker that replaces Ava's in-browser model
src/observe.rs   screen capture, UI Automation tree, Windows OCR
src/input.rs     mouse/keyboard executor + safety gate
src/camera.rs, voice.rs, platform.rs, setup.rs, bench.rs
engine/          laya worker (laya-browser + laya-cua, Python; embedded in the exe)
extras/          the original neon slicing game HandDive grew out of
```

## Limitations

- Windows first: the UI Automation tree, OCR, kill switch and DirectML are Windows APIs.
- Primary display only.
- laya-cua only predicts the kind of the next step and whether the task looks done. It does not read
  pixels or pick coordinates, and its card reports ~81 % action-type accuracy on its own test set, so
  HandDive uses it as a hint and a stop check, never on its own.
- The snap detector listens for a sharp, short click. Loud claps or a pen tap can trigger it; turn **Snap** off if they do.
- LFM3-Omni is a 2B general model, not a computer-use specialist. It is quick but sometimes picks a weak step, so HandDive tries exact matches first and stops if the model repeats itself.
- The gestures were tuned with a scripted hand and a short live check. Thresholds (`PINCH_ON`, `ZONE`) live at the top of `src/gestures.rs`.

## Support HandDive

If HandDive is useful to you, you can support its development over UPI (India):

**UPI ID: `ankit34567@oksbi`**

Paying from a phone? [Open in your UPI app](upi://pay?pa=ankit34567@oksbi&pn=Ankit&cu=INR).

Stars, issues and pull requests help too.

## Credits and licenses

HandDive is MIT. It downloads, but does not bundle:

- LFM3-Omni-2B and LFM3-1.7B GGUF weights (LFM Open License v1.0).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
- MediaPipe hand models via [opencv_zoo](https://huggingface.co/opencv) (Apache-2.0).
- ONNX Runtime and DirectML (MIT).
- [laya-browser](https://huggingface.co/cklxx/laya-browser) and [laya-cua](https://huggingface.co/sodan/laya-cua) (Apache-2.0).
- [uv](https://github.com/astral-sh/uv) (MIT / Apache-2.0) and PyTorch (BSD-3).
- Ava's page and avatar from [townbox/ava](https://huggingface.co/spaces/townbox/ava) (TalkingHead, HeadAudio,
  Silero VAD: MIT). HandDive does not fetch the Space's CC BY-NC sample avatar.

UI by [rune](https://github.com/anomalyco/rune) (MIT). Inspired by DeskDive and freefall.
