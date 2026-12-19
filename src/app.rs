//! The HandDive window (rune UI) and the thread pipeline behind it.
//!
//! Threads, all bounded and frame-dropping:
//!   camera  -> single-slot mailbox (never queues)
//!   hands   -> palm/landmark ONNX + gesture FSM -> executor (cursor, clicks)
//!   audio   -> push-to-talk recording, released when you open your fist
//!   agent   -> one command at a time: instant / laya / LFM3-1.7B / LFM3-Omni on CUDA
//!   snap    -> finger-snap listener (only while the camera and Snap are on)
//!   avatar  -> draws the animated face (8-15 fps, tiny buffer)
//!   reaper  -> stops the model sidecars after idle minutes
//! The UI thread only renders; workers post events and wake it.

use crate::agent::{self, Event};
use crate::avatar::{self, Mood};
use crate::brain::{Brain, GPU};
use crate::camera::{self, Mailbox};
use crate::gestures::{Engine, Hand, Intent, Pose};
use crate::hands::{self, Tracker};
use crate::input::{Action, Executor, MouseButton};
use crate::{ava, gestures, laya, platform, snap, speech, voice};
use crossbeam_channel::{Receiver, Sender, bounded};
use rune::tok::{self, type_};
use rune::{
    AppSpec, Color, Cx, El, Pixels, TextEdit, TextStyle, Tx, Waker, col, el, row, text, text_input,
};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const PREVIEW: (usize, usize) = (320, 240);

#[derive(Default, Clone)]
struct Metrics {
    hands_ms: f32,
    fps: f32,
    device: String,
    ttft: String,
    decode: String,
    brain: String,
    /// Live resources: "CPU 7% · RAM 230 MB · GPU 12% · VRAM 3.1/8 GB".
    cpu: String,
    gpu: String,
}

enum Msg {
    Log(&'static str, String),
    Confirm(String),
    ConfirmDone,
    Listening(bool),
    Gesture(String),
    Mood,
    /// Re-apply glass / on-top (after Ava closes).
    Restyle,
}

struct Shared {
    exec: Executor,
    brain: Brain,
    mail: Arc<Mailbox>,
    cam_run: Arc<AtomicBool>,
    cam_stats: Arc<Mutex<Option<camera::CameraStats>>>,
    preview: Pixels,
    live: AtomicBool,
    laya: AtomicBool,
    cancel: AtomicBool,
    inbox: Mutex<Vec<Msg>>,
    metrics: Mutex<Metrics>,
    waker: OnceLock<Waker>,
    jobs: Sender<String>,
    jobs_rx: Receiver<String>,
    talk: Sender<bool>,
    talk_rx: Receiver<bool>,
    confirm: Mutex<Option<Sender<bool>>>,
    frames_seen: AtomicU32,
    busy: AtomicBool,
    avatar: Pixels,
    listening: AtomicBool,
    snap_on: AtomicBool,
    /// Last pose seen and when (for snap + gesture combos).
    pose: Mutex<(Option<Pose>, Instant)>,
}

fn shared() -> &'static Shared {
    static S: OnceLock<Shared> = OnceLock::new();
    S.get_or_init(|| {
        let (jobs, jobs_rx) = bounded(4);
        let (talk, talk_rx) = bounded(8);
        Shared {
            exec: Executor::new(crate::DRY_RUN.load(Ordering::Relaxed)),
            brain: Brain::new(),
            mail: Arc::new(Mailbox::default()),
            cam_run: Arc::new(AtomicBool::new(false)),
            cam_stats: Arc::new(Mutex::new(None)),
            preview: Pixels::from_rgba(
                PREVIEW.0 as u32,
                PREVIEW.1 as u32,
                vec![12; PREVIEW.0 * PREVIEW.1 * 4],
            ),
            live: AtomicBool::new(true),
            laya: AtomicBool::new(laya::installed()),
            cancel: AtomicBool::new(false),
            inbox: Mutex::new(vec![]),
            metrics: Mutex::new(Metrics::default()),
            waker: OnceLock::new(),
            jobs,
            jobs_rx,
            talk,
            talk_rx,
            confirm: Mutex::new(None),
            frames_seen: AtomicU32::new(0),
            busy: AtomicBool::new(false),
            avatar: Pixels::from_rgba(
                avatar::SIZE as u32,
                avatar::SIZE as u32,
                vec![8; avatar::SIZE * avatar::SIZE * 4],
            ),
            listening: AtomicBool::new(false),
            snap_on: AtomicBool::new(true),
            pose: Mutex::new((None, Instant::now())),
        }
    })
}

fn post(m: Msg) {
    let s = shared();
    if let Msg::Listening(on) = m {
        s.listening.store(on, Ordering::Relaxed);
    }
    s.inbox.lock().unwrap().push(m);
    if let Some(w) = s.waker.get() {
        w();
    }
}

fn log(kind: &'static str, text: impl Into<String>) {
    post(Msg::Log(kind, text.into()));
}

// ---------------------------------------------------------------- workers

struct UiHost;

impl agent::Host for UiHost {
    fn event(&self, e: Event) {
        match e {
            Event::Log(k, t) => log(k, t),
            Event::Model(t) => {
                let mut m = shared().metrics.lock().unwrap();
                m.ttft = format!("{:.0} ms prefill", t.prompt_ms);
                m.decode = format!("{:.0} tok/s", t.decode_tps);
            }
        }
    }
    fn confirm(&self, q: String) -> bool {
        let (tx, rx) = bounded(1);
        *shared().confirm.lock().unwrap() = Some(tx);
        post(Msg::Confirm(q));
        let yes = rx.recv_timeout(Duration::from_secs(30)).unwrap_or(false);
        post(Msg::ConfirmDone);
        yes
    }
    fn cancelled(&self) -> bool {
        shared().cancel.load(Ordering::Relaxed)
    }
}

fn answer_confirm(yes: bool) -> bool {
    match shared().confirm.lock().unwrap().take() {
        Some(tx) => {
            let _ = tx.send(yes);
            true
        }
        None => false,
    }
}

fn act(a: Action) {
    if let Err(e) = shared().exec.run(&a, &[]) {
        log("note", e);
    }
}

/// Downscale + mirror the camera frame into the preview and draw the hand.
fn draw_preview(img: &camera::Image, hand: Option<&Hand>, pinch: bool) -> Vec<u8> {
    let (pw, ph) = PREVIEW;
    let mut out = vec![0u8; pw * ph * 4];
    for y in 0..ph {
        let sy = y * img.h / ph;
        for x in 0..pw {
            let sx = img.w - 1 - x * img.w / pw;
            let s = (sy * img.w + sx) * 3;
            let d = (y * pw + x) * 4;
            // dim the video so the skeleton reads
            out[d] = (img.rgb[s] as u16 * 5 / 10) as u8;
            out[d + 1] = (img.rgb[s + 1] as u16 * 5 / 10) as u8;
            out[d + 2] = (img.rgb[s + 2] as u16 * 6 / 10) as u8;
            out[d + 3] = 255;
        }
    }
    if let Some(h) = hand {
        const BONES: [(usize, usize); 21] = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (0, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (5, 9),
            (9, 10),
            (10, 11),
            (11, 12),
            (9, 13),
            (13, 14),
            (14, 15),
            (15, 16),
            (13, 17),
            (17, 18),
            (18, 19),
            (19, 20),
            (0, 17),
        ];
        let px = |p: crate::gestures::Pt| ((1.0 - p.x) * pw as f32, p.y * ph as f32);
        let mut dot = |x: f32, y: f32, r: i32, c: [u8; 3]| {
            for dy in -r..=r {
                for dx in -r..=r {
                    let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                    if dx * dx + dy * dy <= r * r
                        && xx >= 0
                        && yy >= 0
                        && (xx as usize) < pw
                        && (yy as usize) < ph
                    {
                        let d = (yy as usize * pw + xx as usize) * 4;
                        out[d..d + 3].copy_from_slice(&c);
                    }
                }
            }
        };
        for (a, b) in BONES {
            let ((x0, y0), (x1, y1)) = (px(h[a]), px(h[b]));
            for k in 0..=12 {
                let t = k as f32 / 12.0;
                dot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, 1, [34, 228, 255]);
            }
        }
        for (i, p) in h.iter().enumerate() {
            let (x, y) = px(*p);
            let tip = i == 4 || i == 8;
            dot(
                x,
                y,
                if tip { 3 } else { 2 },
                if tip && pinch {
                    [62, 229, 143]
                } else {
                    [255, 255, 255]
                },
            );
        }
    }
    out
}

/// Clickable elements of the window you are working in, refreshed about once
/// a second while your hand is in view (for the magnetic snap).
static UIA: Mutex<Vec<crate::observe::Element>> = Mutex::new(Vec::new());
static HAND_SEEN_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The element under (or within 18 px of) a screen point, smallest first.
fn element_at(px: i32, py: i32) -> Option<crate::observe::Element> {
    let els = UIA.lock().unwrap();
    els.iter()
        .filter(|e| e.kind == "click" || e.kind == "fill")
        .filter(|e| {
            px >= e.x - 18 && px <= e.x + e.w + 18 && py >= e.y - 18 && py <= e.y + e.h + 18
        })
        .filter(|e| e.w < 900 && e.h < 400)
        .min_by_key(|e| e.w * e.h)
        .cloned()
}

/// Magnetic UI-tree snap: a soft pull toward the centre of the element under
/// the hand cursor, and a hard lock while thumb and index close in, so the
/// pinch lands on the element's centre instead of on hand tremor.
fn magnet(px: i32, py: i32, armed: bool) -> (i32, i32, Option<crate::observe::Element>) {
    let Some(e) = element_at(px, py) else {
        return (px, py, None);
    };
    let (cx, cy) = (e.x + e.w / 2, e.y + e.h / 2);
    if armed {
        return (cx, cy, Some(e));
    }
    let pull = 0.35;
    (
        px + ((cx - px) as f32 * pull) as i32,
        py + ((cy - py) as f32 * pull) as i32,
        Some(e),
    )
}

fn apply(intents: &mut Vec<Intent>, scripted: bool, armed: bool) {
    let s = shared();
    let live = s.live.load(Ordering::Relaxed);
    for it in intents.drain(..) {
        match it {
            Intent::Move(x, y) if live => {
                platform::note_hand_move();
                HAND_SEEN_MS.store(platform::now_ms(), Ordering::Relaxed);
                let (w, h) = s.exec.display().unwrap_or((1920, 1080));
                let (px, py) = ((x * (w - 1) as f32) as i32, (y * (h - 1) as f32) as i32);
                let (mx, my, el) = magnet(px, py, armed);
                act(Action::Move {
                    x: mx as f64 / (w - 1) as f64,
                    y: my as f64 / (h - 1) as f64,
                });
                // The reticle: glide while travelling, a locked ring + label on approach.
                match (&el, armed) {
                    (Some(e), true) => crate::overlay::reticle(
                        mx,
                        my,
                        crate::overlay::Reticle::Pinch,
                        format!("SNAP: {}", e.label.chars().take(28).collect::<String>()),
                    ),
                    _ => crate::overlay::reticle(
                        mx,
                        my,
                        crate::overlay::Reticle::Glide,
                        String::new(),
                    ),
                }
            }
            Intent::Click if live => act(Action::Click {
                x: None,
                y: None,
                button: MouseButton::Left,
                count: 1,
            }),
            Intent::DoubleClick if live => act(Action::Click {
                x: None,
                y: None,
                button: MouseButton::Left,
                count: 2,
            }),
            Intent::RightClick if live => act(Action::Click {
                x: None,
                y: None,
                button: MouseButton::Right,
                count: 1,
            }),
            Intent::DragStart if live => act(Action::Down {
                button: MouseButton::Left,
            }),
            Intent::DragEnd if live => act(Action::Up {
                button: MouseButton::Left,
            }),
            Intent::Scroll(dy) if live => act(Action::Scroll { dx: 0, dy }),
            // A scripted hand never opens the microphone; the demo brings its own audio.
            Intent::TalkStart if scripted => post(Msg::Listening(true)),
            Intent::TalkEnd if scripted => post(Msg::Listening(false)),
            Intent::TalkStart => {
                let _ = s.talk.try_send(true);
            }
            Intent::TalkEnd => {
                let _ = s.talk.try_send(false);
            }
            Intent::Confirm => {
                answer_confirm(true);
            }
            Intent::Cancel => {
                if !answer_confirm(false) {
                    s.cancel.store(true, Ordering::Relaxed);
                    platform::trigger_stop(1500);
                }
            }
            Intent::Toggle => {
                let on = !s.live.fetch_xor(true, Ordering::Relaxed);
                log(
                    "done",
                    if on {
                        "Gesture control on"
                    } else {
                        "Gesture control paused (\u{1f91f} again to resume)"
                    },
                );
            }
            _ => {}
        }
    }
}

fn hands_worker() {
    let s = shared();
    // The models (and their GPU device) exist only while the camera is on.
    let mut tracker: Option<Tracker> = None;
    let mut idle_since = Instant::now();
    let mut engine = Engine::new();
    let (mut seq, mut n, mut last_pose) = (0u64, 0u64, None);
    let mut ms = vec![];
    let mut intents = vec![];
    let mut face_det: Option<crate::face::Detector> = None;
    let mut face_failed = false;
    loop {
        if !s.cam_run.load(Ordering::Relaxed) {
            engine.step(None, engine.now(), &mut intents);
            intents.clear();
            if tracker.is_some() && idle_since.elapsed() > Duration::from_secs(5) {
                tracker = None; // release ONNX Runtime + DirectML memory
            }
            std::thread::sleep(Duration::from_millis(200));
            continue;
        }
        idle_since = Instant::now();
        if tracker.is_none() {
            // CPU by default: measured at half the RAM of DirectML for about the
            // same CPU, and it leaves the RTX to LFM3-Omni. HANDDIVE_HANDS=gpu opts in.
            let gpu = std::env::var("HANDDIVE_HANDS").is_ok_and(|v| v == "gpu");
            match Tracker::new(&hands::data_dir().join("models"), gpu) {
                Ok(t) => {
                    s.metrics.lock().unwrap().device = t.device.to_string();
                    tracker = Some(t);
                }
                Err(e) => {
                    log(
                        "note",
                        format!("Hand tracking unavailable: {e}. Run `handdive setup`."),
                    );
                    s.cam_run.store(false, Ordering::Relaxed);
                    continue;
                }
            }
        }
        let tracker = tracker.as_mut().unwrap();
        let Some(img) = s.mail.next(seq, Duration::from_millis(250)) else {
            continue;
        };
        seq = img.seq;
        n += 1;
        // While LFM3-Omni holds the GPU, track at half rate.
        if GPU.busy.load(Ordering::Acquire) && n % 2 == 1 {
            continue;
        }
        // Ava looks at you: find your face a few times a second while she is shown.
        if ava_shown() && n % 6 == 0 {
            if face_det.is_none() && !face_failed {
                match crate::face::Detector::new() {
                    Ok(d) => face_det = Some(d),
                    Err(e) => {
                        face_failed = true;
                        log("note", format!("face tracking unavailable: {e}"));
                    }
                }
            }
            if let Some(d) = face_det.as_mut() {
                if let Ok(Some(f)) = d.find(&hands::Frame {
                    rgb: &img.rgb,
                    w: img.w,
                    h: img.h,
                }) {
                    ava::face(f.x, f.y);
                }
            }
        }
        let t0 = Instant::now();
        let hand = match tracker.step(&hands::Frame {
            rgb: &img.rgb,
            w: img.w,
            h: img.h,
        }) {
            Ok((h, _)) => h,
            Err(e) => {
                log("note", format!("hand tracking: {e}"));
                std::thread::sleep(Duration::from_secs(1));
                continue;
            }
        };
        ms.push(t0.elapsed().as_secs_f32() * 1000.0);
        let pose = engine.step(hand.as_ref(), engine.now(), &mut intents);
        if pose.is_some() {
            *s.pose.lock().unwrap() = (pose, Instant::now());
        }
        if pose != last_pose {
            last_pose = pose;
            post(Msg::Gesture(match pose {
                None => "No hand".into(),
                Some(Pose::Open) | Some(Pose::Other) => "Hand".into(),
                Some(p) => format!("{p:?}"),
            }));
        }
        apply(&mut intents, false, engine.armed);
        if hand.is_none() && last_pose.is_none() {
            crate::overlay::hide_reticle();
        }
        if n % 2 == 0 {
            s.preview.set(
                PREVIEW.0 as u32,
                PREVIEW.1 as u32,
                draw_preview(&img, hand.as_ref(), engine.pinching()),
            );
            if let Some(w) = s.waker.get() {
                w(); // repaint the preview (15 Hz); the view itself is not rebuilt
            }
        }
        s.frames_seen.fetch_add(1, Ordering::Relaxed);
        if ms.len() >= 30 {
            let mut m = s.metrics.lock().unwrap();
            m.hands_ms = ms.iter().sum::<f32>() / ms.len() as f32;
            m.fps = s
                .cam_stats
                .lock()
                .unwrap()
                .as_ref()
                .map(|c| c.fps)
                .unwrap_or(0.0);
            ms.clear();
            drop(m);
            if let Some(w) = s.waker.get() {
                w();
            }
        }
    }
}

fn audio_worker() {
    let s = shared();
    let mut rec: Option<(voice::Recording, Instant)> = None;
    for start in s.talk_rx.iter() {
        if start && rec.is_none() {
            // Barge-in: talking again cancels what is running; it is re-planned
            // from what you say now.
            if s.busy.load(Ordering::Relaxed) {
                s.cancel.store(true, Ordering::Relaxed);
                platform::trigger_stop(300);
                log("note", "Stopped the last task to listen to you");
            }
            // Warm the models while you talk.
            speech::hush();
            std::thread::spawn(|| {
                if let Err(e) = shared().brain.ensure() {
                    log("note", format!("LFM3-Omni: {e}"));
                }
                if Brain::mind_installed() {
                    if let Err(e) = shared().brain.ensure_mind() {
                        log("note", format!("LFM3-1.7B: {e}"));
                    }
                }
            });
            match voice::start() {
                Ok(r) => {
                    rec = Some((r, Instant::now()));
                    post(Msg::Listening(true));
                }
                Err(e) => log("note", format!("microphone: {e}")),
            }
        } else if !start {
            let Some((r, t0)) = rec.take() else { continue };
            TALK_END_MS.store(platform::now_ms(), Ordering::Relaxed);
            post(Msg::Listening(false));
            let samples = r.finish();
            if t0.elapsed() < Duration::from_millis(400) {
                log("note", "That was too short. Hold the fist while you talk.");
                continue;
            }
            match s.brain.transcribe(&samples) {
                Ok((t, timing)) if !t.is_empty() => {
                    s.metrics.lock().unwrap().ttft = format!("ASR {:.0} ms", timing.total_ms);
                    let _ = s.jobs.try_send(t);
                }
                Ok(_) => log("note", "I did not catch that."),
                Err(e) => log("note", format!("speech: {e}")),
            }
        }
    }
}

/// One command at a time, whether it came from the fist, the text box or Ava.
static AGENT: Mutex<()> = Mutex::new(());

fn agent_worker() {
    let s = shared();
    for goal in s.jobs_rx.iter() {
        let _one = AGENT.lock().unwrap();
        s.cancel.store(false, Ordering::Relaxed);
        s.busy.store(true, Ordering::Relaxed);
        log("you", goal.clone());
        if let Err(e) = agent::run(
            &goal,
            &s.exec,
            &s.brain,
            s.laya.load(Ordering::Relaxed),
            &UiHost,
        ) {
            log("note", e);
        }
        s.busy.store(false, Ordering::Relaxed);
    }
}

/// A turn Ava heard (her mic + VAD): hear it with LFM3-Omni, run it through
/// the agent, and hand back what to say so she speaks it with lip-sync.
/// When the fist recording last ended (Ava's mic hears you too: ignore it then).
static TALK_END_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn ava_turn(pcm: &[f32], say: &(dyn Fn(String) + Sync)) {
    let s = shared();
    if pcm.len() < 16_000 / 3 {
        return;
    }
    // One conversation, one voice: while you hold the fist HandDive is already
    // listening, so what Ava's own mic caught is the same sentence. Skip it.
    let since = platform::now_ms().saturating_sub(TALK_END_MS.load(Ordering::Relaxed));
    if s.listening.load(Ordering::Relaxed) || since < 2500 {
        return;
    }
    agent::feel("thinking");
    let text = match s.brain.transcribe(pcm) {
        Ok((t, timing)) if !t.trim().is_empty() => {
            s.metrics.lock().unwrap().ttft = format!("ASR {:.0} ms", timing.total_ms);
            t
        }
        Ok(_) => return,
        Err(e) => {
            log("note", format!("Ava speech: {e}"));
            agent::feel("sorry");
            return say("Sorry, I could not hear that.".into());
        }
    };
    let _one = AGENT.lock().unwrap();
    s.cancel.store(false, Ordering::Relaxed);
    s.busy.store(true, Ordering::Relaxed);
    log("you", format!("(to Ava) {text}"));
    // Each line the agent says is spoken by Ava the moment it is said, so
    // "Opening YouTube." comes before the action and "Done" after the check.
    let (tx, rx) = crossbeam_channel::unbounded::<String>();
    speech::begin_capture(tx);
    let mut spoke = false;
    let r = std::thread::scope(|sc| {
        let job = sc.spawn(|| {
            let r = agent::run(
                &text,
                &s.exec,
                &s.brain,
                s.laya.load(Ordering::Relaxed),
                &UiHost,
            );
            speech::end_capture();
            r
        });
        for line in rx.iter() {
            spoke = true;
            say(line);
        }
        job.join().unwrap_or_else(|_| Err("agent crashed".into()))
    });
    s.busy.store(false, Ordering::Relaxed);
    if let Err(e) = r {
        log("note", e.clone());
        if !spoke && e != "stopped" {
            agent::feel("sorry");
            say("Sorry, that did not work.".into());
        }
    } else if !spoke && !ava::aborted() {
        say("Okay.".into());
    }
}

/// Height of Ava's panel at the top of the HandDive window (logical px).
const AVA_H: f32 = 330.0;
/// Height of the Chrome app window's own title bar, hidden above the panel.
const AVA_TITLEBAR: f32 = 32.0;
/// Ava's window handle once it lives inside ours (0 = not shown).
static AVA_HWND: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);

fn ava_shown() -> bool {
    AVA_HWND.load(Ordering::Relaxed) != 0
}

fn close_ava() {
    speech::set_route(None);
    let h = AVA_HWND.swap(0, Ordering::Relaxed);
    if h != 0 {
        platform::close_window(h);
        post(Msg::Restyle);
    }
    if let Some(w) = shared().waker.get() {
        w();
    }
}

fn open_ava() {
    if ava_shown() {
        return close_ava();
    }
    std::thread::spawn(|| {
        if !ava::installed() {
            log("done", "Fetching Ava (3D avatar, ~45 MB, one time)");
            if let Err(e) = ava::install(&|l| log("done", l)) {
                return log("note", format!("Ava: {e}"));
            }
        }
        if let Err(e) = ava::serve(ava_turn) {
            return log("note", e);
        }
        if let Err(e) = ava::open() {
            return log("note", format!("Ava: {e}"));
        }
        // Warm the ears and brain while her page loads.
        let _ = shared().brain.ensure();
        if Brain::mind_installed() {
            let _ = shared().brain.ensure_mind();
        }
        // Bring her inside the HandDive window, in the panel at the top.
        let Some(me) = platform::find_window_titled(platform::DOCK_TITLE) else {
            return;
        };
        let mut child = None;
        for _ in 0..80 {
            if let Some(h) = platform::find_window_titled(ava::TITLE) {
                child = Some(h);
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let Some(child) = child else {
            return log("note", "Ava's window did not appear");
        };
        platform::embed(child, me);
        AVA_HWND.store(child, Ordering::Relaxed);
        // From now on every reply, also to the fist, is spoken by Ava.
        speech::set_route(Some(ava::speak));
        // A see-through window would make her a ghost: solid while she is shown.
        platform::set_opacity(me, 255);
        if let Some(w) = shared().waker.get() {
            w();
        }
        log(
            "done",
            "Ava is here and listening: just talk, or hold a fist",
        );
        // Keep her panel the width of the window, and notice if she is closed.
        let mut last = (0, 0);
        while AVA_HWND.load(Ordering::Relaxed) == child {
            if !platform::is_window(child) {
                AVA_HWND.store(0, Ordering::Relaxed);
                speech::set_route(None);
                break;
            }
            if let Some((w, _, scale)) = platform::client(me) {
                // Chrome draws its own title bar inside the window: slide it
                // up out of view so only Ava's page shows.
                let bar = (AVA_TITLEBAR * scale) as i32;
                let size = (w, (AVA_H * scale) as i32 + bar);
                if size != last {
                    platform::move_child(child, 0, -bar, size.0, size.1);
                    last = size;
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        if let Some(w) = shared().waker.get() {
            w();
        }
    });
}

/// What a finger snap does, depending on the gesture shown just before it.
fn on_snap(kind: snap::Snap) {
    use crate::launch;
    let s = shared();
    if !s.live.load(Ordering::Relaxed) {
        return;
    }
    let (pose, at) = *s.pose.lock().unwrap();
    let pose = if at.elapsed() < Duration::from_millis(1200) {
        pose
    } else {
        None
    };
    let (what, a): (&str, Option<Action>) = match (kind, pose) {
        (snap::Snap::Double, _) => {
            // Hands-free voice: listen for 4 s, then send.
            let _ = s.talk.try_send(true);
            std::thread::spawn(|| {
                std::thread::sleep(Duration::from_secs(4));
                let _ = shared().talk.try_send(false);
            });
            ("Double snap: listening for 4 s", None)
        }
        (_, Some(Pose::Victory)) => ("Snap + \u{270c} open Chrome", Some(launch::browse("", &[]))),
        (_, Some(Pose::Point)) => (
            "Snap + \u{261d} show desktop",
            Some(Action::Key {
                keys: "win+d".into(),
            }),
        ),
        (_, Some(Pose::Rock)) => (
            "Snap + \u{1f918} screenshot",
            Some(Action::Key {
                keys: "win+shift+s".into(),
            }),
        ),
        (_, Some(Pose::ThumbUp)) => (
            "Snap + \u{1f44d} new Chrome tab",
            Some(launch::browse("", &["--new-tab"])),
        ),
        _ => ("Snap: open This PC", launch::parse("open my computer")),
    };
    if let Some(a) = a {
        act(a);
    }
    log("done", what);
}

fn snap_worker() {
    let s = shared();
    let (tx, rx) = bounded(4);
    let mut listener: Option<snap::Listener> = None;
    loop {
        let want = s.snap_on.load(Ordering::Relaxed) && s.cam_run.load(Ordering::Relaxed);
        if want && listener.is_none() {
            match snap::listen(tx.clone()) {
                Ok(l) => listener = Some(l),
                Err(e) => {
                    log("note", format!("snap: {e}"));
                    s.snap_on.store(false, Ordering::Relaxed);
                }
            }
        } else if !want && listener.is_some() {
            listener = None; // releases the microphone
        }
        if let Ok(k) = rx.recv_timeout(Duration::from_millis(300)) {
            if !s.listening.load(Ordering::Relaxed) {
                on_snap(k);
            }
        }
    }
}

fn mood() -> Mood {
    let s = shared();
    if s.listening.load(Ordering::Relaxed) {
        Mood::Listening
    } else if speech::speaking() {
        Mood::Speaking
    } else if s.busy.load(Ordering::Relaxed) {
        if GPU.busy.load(Ordering::Acquire) {
            Mood::Thinking
        } else {
            Mood::Acting
        }
    } else {
        Mood::Idle
    }
}

fn avatar_worker() {
    let s = shared();
    let t0 = Instant::now();
    let mut buf = vec![0u8; avatar::SIZE * avatar::SIZE * 4];
    let (w, h) = s.exec.display().unwrap_or((1920, 1080));
    let mut last = Mood::Idle;
    loop {
        let m = mood();
        let look = s
            .exec
            .cursor()
            .map(|(x, y)| (x as f32 / w as f32, y as f32 / h as f32))
            .unwrap_or((0.5, 0.5));
        avatar::draw(t0.elapsed().as_secs_f32(), m, look, &mut buf);
        s.avatar
            .set(avatar::SIZE as u32, avatar::SIZE as u32, buf.clone());
        if m != last {
            last = m;
            post(Msg::Mood);
        } else if let Some(wk) = s.waker.get() {
            wk();
        }
        std::thread::sleep(Duration::from_millis(if m == Mood::Idle {
            120
        } else {
            66
        }));
    }
}

fn start_laya_install() {
    if laya::installing() || laya::installed() {
        return;
    }
    std::thread::spawn(|| {
        log(
            "done",
            "Setting up laya-browser + laya-cua in the background (one time)",
        );
        match laya::install(&|line| log("done", line)) {
            Ok(()) => {
                shared().laya.store(true, Ordering::Relaxed);
                std::thread::spawn(|| {
                    let _ = laya::ensure();
                });
            }
            Err(e) => log(
                "note",
                format!("laya setup: {e}. Click the laya pill to retry."),
            ),
        }
    });
}

/// Refresh: stop what is running, clear the log, restart the camera pipeline
/// and re-check which models are installed.
fn refresh(st: &mut State) {
    let s = shared();
    s.cancel.store(true, Ordering::Relaxed);
    platform::trigger_stop(400);
    let _ = answer_confirm(false);
    speech::hush();
    st.log.clear();
    st.confirm = None;
    st.listening = false;
    s.listening.store(false, Ordering::Relaxed);
    *s.metrics.lock().unwrap() = Metrics::default();
    st.metrics = Metrics::default();
    if st.camera {
        s.cam_run.store(false, Ordering::Relaxed);
        std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(600));
            shared().cam_run.store(true, Ordering::Relaxed);
        });
        st.gesture = "Looking for a hand".into();
    }
    apply_window(st.glass, st.pinned);
    let mut status = vec![];
    status.push(if Brain::installed() {
        "LFM3-Omni \u{2713}"
    } else {
        "LFM3-Omni missing"
    });
    status.push(if Brain::mind_installed() {
        "LFM3-1.7B \u{2713}"
    } else {
        "LFM3-1.7B missing"
    });
    status.push(if laya::installed() {
        "laya \u{2713}"
    } else if laya::installing() {
        "laya installing"
    } else {
        "laya missing"
    });
    st.log.push((
        "done",
        format!("Refreshed \u{b7} {}", status.join(" \u{b7} ")),
    ));
}

/// `--demo <wav>`: the README video. A scripted hand (no camera) drives the
/// real gesture engine, cursor and Calculator; then the recorded command goes
/// through LFM3-Omni speech-to-text and the agent on a real web page.
fn demo_worker() {
    use crate::gestures::{FIST, hand};
    let s = shared();
    let Some(wav) = crate::DEMO.get().cloned() else {
        return;
    };
    let sleep = |ms: u64| std::thread::sleep(Duration::from_millis(ms));
    std::thread::spawn(|| {
        let _ = shared().brain.ensure(); // warm the model in the background
    });
    // Backdrop: a fresh, private-free Edge window on a public page.
    let edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe";
    let profile = std::env::temp_dir().join("handdive-demo-edge");
    let _ = std::process::Command::new(edge)
        .arg(format!("--user-data-dir={}", profile.display()))
        .args([
            "--no-first-run",
            "--guest",
            "--start-maximized",
            "https://www.rust-lang.org/learn",
        ])
        .spawn();
    let wait = |t: &str| {
        (0..80).find_map(|_| {
            platform::find_window(t).or_else(|| {
                sleep(250);
                None
            })
        })
    };
    let Some(web) = wait("Rust Programming Language") else {
        return log("note", "demo: Edge did not open");
    };
    let _ = std::process::Command::new("calc.exe").spawn();
    let Some(calc) = wait("Calculator") else {
        return log("note", "demo: Calculator did not open");
    };
    sleep(800);
    platform::place_window(calc, 1250, 110, 560, 780, false);
    if let Some(me) = platform::find_window_titled("HandDive") {
        platform::place_window(me, 40, 40, 525, 950, true);
    }
    platform::focus_window(calc);
    sleep(1200);
    let tree = crate::observe::elements(calc, 1500, 80);
    let (w, h) = s.exec.display().unwrap_or((1920, 1080));
    let at = |label: &str| {
        tree.elements.iter().find(|e| e.label == label).map(|e| {
            (
                (e.x + e.w / 2) as f32 / w as f32,
                (e.y + e.h / 2) as f32 / h as f32,
            )
        })
    };
    let Some(keys) = ["Seven", "Plus", "Eight", "Equals"]
        .iter()
        .map(|k| at(k))
        .collect::<Option<Vec<_>>>()
    else {
        return log("note", "demo: could not read Calculator's buttons");
    };
    log("done", "Demo: scripted hand, real cursor, real clicks");
    let blank = camera::Image {
        rgb: Arc::new(vec![18; 640 * 360 * 3]),
        w: 640,
        h: 360,
        seq: 0,
        at: Instant::now(),
    };
    let mut engine = Engine::new();
    let mut intents = vec![];
    let mut feed = |x: f32, y: f32, pinch: bool, curl: &[usize], show: bool| {
        let hd = hand(x, y, pinch, curl);
        let pose = engine.step(
            if show { Some(&hd) } else { None },
            engine.now(),
            &mut intents,
        );
        post(Msg::Gesture(match pose {
            None => "No hand".into(),
            Some(Pose::Open | Pose::Other) => "Hand (scripted)".into(),
            Some(p) => format!("{p:?} (scripted)"),
        }));
        apply(&mut intents, true, false);
        s.preview.set(
            PREVIEW.0 as u32,
            PREVIEW.1 as u32,
            draw_preview(&blank, if show { Some(&hd) } else { None }, pinch),
        );
        if let Some(wk) = s.waker.get() {
            wk();
        }
        sleep(33);
    };
    let (mut x, mut y) = (0.5f32, 0.6f32);
    for (tx, ty) in keys {
        for k in 1..=20 {
            let t = k as f32 / 20.0;
            let e = if t < 0.5 {
                2.0 * t * t
            } else {
                1.0 - (-2.0 * t + 2.0).powi(2) / 2.0
            };
            feed(x + (tx - x) * e, y + (ty - y) * e, false, &[], true);
        }
        (x, y) = (tx, ty);
        for _ in 0..8 {
            feed(x, y, false, &[], true);
        }
        for _ in 0..4 {
            feed(x, y, true, &[], true);
        }
        for _ in 0..6 {
            feed(x, y, false, &[], true);
        }
    }
    sleep(500);
    platform::focus_window(web);
    let _ = crate::observe::elements(web, 800, 150); // wake Chromium's accessibility tree
    sleep(600);
    for _ in 0..40 {
        feed(0.5, 0.55, false, &FIST, true);
    }
    feed(0.5, 0.55, false, &[], false);
    let Some(samples) = std::fs::read(&wav).ok().and_then(|b| voice::read_wav(&b)) else {
        return log("note", "demo: cannot read the wav");
    };
    match s.brain.transcribe(&samples) {
        Ok((text, t)) => {
            s.metrics.lock().unwrap().ttft = format!("ASR {:.0} ms", t.total_ms);
            let _ = s.jobs.send(text);
        }
        Err(e) => log("note", format!("demo speech: {e}")),
    }
}

fn spawn(name: &str, f: fn()) {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(f)
        .expect("spawn worker");
}

// ---------------------------------------------------------------- UI

struct State {
    log: Vec<(&'static str, String)>,
    cmd: TextEdit,
    confirm: Option<String>,
    listening: bool,
    gesture: String,
    camera: bool,
    live: bool,
    metrics: Metrics,
    brain_on: bool,
    mind_on: bool,
    mood: Mood,
    glass: usize,
    pinned: bool,
    show_legend: bool,
}

const GLASS: [(u8, &str); 4] = [
    (255, "Solid"),
    (230, "Glass 90%"),
    (196, "Glass 77%"),
    (158, "Glass 62%"),
];

fn apply_window(glass: usize, pinned: bool) {
    if let Some(h) = platform::find_window_titled(platform::DOCK_TITLE) {
        let alpha = if ava_shown() {
            255
        } else {
            GLASS[glass % GLASS.len()].0
        };
        platform::set_opacity(h, alpha);
        platform::set_topmost(h, pinned);
    }
}

fn init() -> State {
    State {
        log: vec![(
            "done",
            "Ready. Press Start, then show your hand in the camera.".into(),
        )],
        cmd: TextEdit::default(),
        confirm: None,
        listening: false,
        gesture: "Camera off".into(),
        camera: false,
        live: true,
        metrics: Metrics::default(),
        brain_on: false,
        mind_on: false,
        mood: Mood::Idle,
        glass: 1,
        pinned: true,
        show_legend: false,
    }
}

fn setup(st: &mut State, waker: Waker) {
    let s = shared();
    if crate::AUTOSTART.load(Ordering::Relaxed) {
        st.camera = true;
        st.gesture = "Looking for a hand".into();
        s.cam_run.store(true, Ordering::Relaxed);
    }
    let _ = s.waker.set(waker);
    platform::start_watchers();
    camera::spawn(s.mail.clone(), s.cam_run.clone(), s.cam_stats.clone());
    spawn("hands", hands_worker);
    spawn("audio", audio_worker);
    spawn("agent", agent_worker);
    // Long-term memory (PostgreSQL in Docker), shared by Ava and the fist.
    crate::memory::start();
    spawn("snap", snap_worker);
    spawn("hotkey", platform::typing_hotkey);
    crate::overlay::start();
    // Elements under your hand, for the magnetic snap (only while a hand is in view).
    spawn("uia", || {
        loop {
            std::thread::sleep(Duration::from_millis(1100));
            let s = shared();
            if !s.cam_run.load(Ordering::Relaxed)
                || platform::now_ms().saturating_sub(HAND_SEEN_MS.load(Ordering::Relaxed)) > 2000
            {
                continue;
            }
            let t = crate::observe::elements(platform::target(), 150, 250);
            *UIA.lock().unwrap() = t.elements;
        }
    });
    // Live resource use for the footer: this app's CPU share and RAM, the GPU.
    spawn("resources", || {
        let mut prev: Option<(u64, u64)> = None;
        loop {
            let cpu = crate::sysinfo::cpu_sample(&mut prev);
            let (ram, _) = platform::memory();
            let gpu = crate::sysinfo::gpu();
            {
                let mut m = shared().metrics.lock().unwrap();
                m.cpu = format!(
                    "{}% \u{b7} {} MB",
                    cpu.map(|c| c.to_string()).unwrap_or("-".into()),
                    ram / 1_048_576
                );
                m.gpu = gpu
                    .map(|(u, used, total)| {
                        format!("{u}% \u{b7} {:.1}/{:.0} GB", used / 1024.0, total / 1024.0)
                    })
                    .unwrap_or_default();
            }
            if let Some(w) = shared().waker.get() {
                w();
            }
            std::thread::sleep(Duration::from_secs(3));
        }
    });
    spawn("avatar", avatar_worker);
    // See-through and on top, so you can watch it work on what is behind.
    spawn("window", || {
        for _ in 0..50 {
            if platform::find_window_titled(platform::DOCK_TITLE).is_some() {
                apply_window(1, true);
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    });
    spawn("reaper", || {
        loop {
            std::thread::sleep(Duration::from_secs(30));
            // While Ava is shown she answers at any moment: keep the models warm.
            if !ava_shown() {
                shared().brain.reap_idle();
                laya::reap_idle();
            }
            if let Some(w) = shared().waker.get() {
                w();
            }
        }
    });
    if crate::DEMO.get().is_some() {
        spawn("demo", demo_worker);
    }
    if crate::WITH_AVA.load(Ordering::Relaxed) {
        open_ava();
    }
    if !Brain::installed() {
        log(
            "note",
            "LFM3-Omni is not installed yet: run `handdive setup` for voice commands.",
        );
    } else if !Brain::mind_installed() {
        log(
            "note",
            "LFM3-1.7B (the brain) is missing: run `handdive setup` again to add it.",
        );
    }
    if !laya::installed() && crate::setup::has_nvidia() && !crate::DRY_RUN.load(Ordering::Relaxed) {
        // Set up laya-browser + laya-cua in the background, once.
        start_laya_install();
    }
}

fn poll(st: &mut State, _: f64, _: &mut Tx) -> bool {
    let s = shared();
    let msgs: Vec<Msg> = std::mem::take(&mut *s.inbox.lock().unwrap());
    let mut changed = !msgs.is_empty();
    for m in msgs {
        match m {
            Msg::Log(k, t) => {
                st.log.insert(0, (k, t));
                st.log.truncate(30);
            }
            Msg::Confirm(q) => st.confirm = Some(q),
            Msg::ConfirmDone => st.confirm = None,
            Msg::Listening(on) => st.listening = on,
            Msg::Gesture(g) => st.gesture = g,
            Msg::Mood => {}
            Msg::Restyle => apply_window(st.glass, st.pinned),
        }
    }
    let m = s.metrics.lock().unwrap().clone();
    let brain_on = s.brain.running();
    let mind_on = s.brain.mind_running();
    let live = s.live.load(Ordering::Relaxed);
    let md = mood();
    if md != st.mood || mind_on != st.mind_on {
        st.mood = md;
        st.mind_on = mind_on;
        changed = true;
    }
    if m.hands_ms != st.metrics.hands_ms
        || brain_on != st.brain_on
        || live != st.live
        || m.ttft != st.metrics.ttft
        || m.cpu != st.metrics.cpu
        || m.gpu != st.metrics.gpu
    {
        st.metrics = m;
        st.brain_on = brain_on;
        st.live = live;
        if let Some(l) = *s.brain.load_ms.lock().unwrap() {
            st.metrics.brain = format!("loaded in {:.1} s", l / 1000.0);
        }
        changed = true;
    }
    changed
}

fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::srgb_u8(r, g, b)
}

/// A pill-shaped button: centred label on a filled capsule.
fn button(key: &'static str, label: &str, size: f32, fg: Color, bg: Color, h: f32) -> El {
    row()
        .key(key)
        .h(h)
        .px(h * 0.55)
        .center()
        .radius(h / 2.0)
        .fill(bg)
        .child(
            text(label.to_string())
                .font(TextStyle::new(size, 700.0))
                .color(fg),
        )
}

fn pill(label: &str, on: bool, busy: bool) -> El {
    let dot = el().size(7.0, 7.0).radius(3.5).fill(if busy {
        rgb(255, 181, 71)
    } else if on {
        rgb(62, 229, 143)
    } else {
        rgb(68, 75, 102)
    });
    row()
        .gap(6.0)
        .center_y()
        .px(10.0)
        .h(24.0)
        .radius(12.0)
        .fill(rgb(22, 25, 38))
        .child(dot)
        .child(
            text(label.to_string())
                .font(TextStyle::new(12.0, 500.0))
                .color(if on {
                    rgb(238, 241, 255)
                } else {
                    rgb(140, 147, 179)
                }),
        )
}

fn legend(icon: &str, what: &str) -> El {
    row()
        .gap(8.0)
        .center_y()
        .px(10.0)
        .h(32.0)
        .grow(1.0)
        .radius(10.0)
        .fill(rgb(18, 21, 32))
        .child(text(icon.to_string()).font(TextStyle::new(15.0, 400.0)))
        .child(
            text(what.to_string())
                .font(TextStyle::new(12.0, 400.0))
                .color(rgb(160, 167, 196)),
        )
}

fn view(st: &State, _: &mut Cx<State>) -> El {
    let s = shared();
    let accent = rgb(34, 228, 255);
    let violet = rgb(163, 91, 255);
    let fg = rgb(238, 241, 255);
    let dim = rgb(140, 147, 179);

    let start = button(
        "power",
        if st.camera { "Stop" } else { "Start" },
        13.0,
        if st.camera { fg } else { rgb(6, 16, 24) },
        if st.camera { rgb(30, 34, 50) } else { accent },
        34.0,
    )
    .on_press(|st: &mut State| {
        st.camera = !st.camera;
        shared().cam_run.store(st.camera, Ordering::Relaxed);
        // Start brings Ava in, listening; Stop leaves her as she is.
        if st.camera && !ava_shown() {
            open_ava();
        }
        st.gesture = if st.camera {
            "Looking for a hand".into()
        } else {
            "Camera off".into()
        };
    });
    let small =
        |key: &'static str, label: &str| button(key, label, 11.0, fg, rgb(30, 34, 50), 26.0);
    let refresh_btn = small("refresh", "\u{21bb} Refresh").on_press(|st: &mut State| refresh(st));
    let glass_btn = small("glass", GLASS[st.glass % GLASS.len()].1).on_press(|st: &mut State| {
        st.glass = (st.glass + 1) % GLASS.len();
        apply_window(st.glass, st.pinned);
    });
    let pin_btn = small(
        "pin",
        if st.pinned {
            "\u{1f4cc} On top"
        } else {
            "Not on top"
        },
    )
    .on_press(|st: &mut State| {
        st.pinned = !st.pinned;
        apply_window(st.glass, st.pinned);
    });
    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(
            col()
                .gap(2.0)
                .child(
                    text("HandDive")
                        .font(TextStyle::new(20.0, 800.0))
                        .color(accent),
                )
                .child(
                    text("gestures + voice, on your GPU")
                        .font(TextStyle::new(12.0, 400.0))
                        .color(dim),
                ),
        )
        .child(row().gap(6.0).center_y().child(refresh_btn).child(start));
    let legend_btn = small(
        "legend",
        if st.show_legend {
            "Hide gestures"
        } else {
            "\u{270b} Gestures"
        },
    )
    .on_press(|st: &mut State| st.show_legend = !st.show_legend);
    let ava_btn = button(
        "ava",
        if ava_shown() {
            "Hide Ava"
        } else {
            "\u{1f469} Ava"
        },
        11.0,
        rgb(6, 16, 24),
        rgb(163, 91, 255),
        26.0,
    )
    .on_press(|_: &mut State| open_ava());
    let window_row = row()
        .gap(6.0)
        .child(ava_btn)
        .child(glass_btn)
        .child(pin_btn)
        .child(legend_btn);

    let pills = row()
        .gap(6.0)
        .child(pill("Agent", !platform::is_stopped(), false))
        .child(pill(
            &format!(
                "Hands {}",
                if st.metrics.device.is_empty() {
                    ""
                } else {
                    &st.metrics.device
                }
            ),
            st.camera,
            false,
        ))
        .child(pill("LFM3-Omni", st.brain_on, st.listening && !st.brain_on))
        .child(pill("LFM3-1.7B", st.mind_on, false))
        .child(
            pill("laya", s.laya.load(Ordering::Relaxed), laya::installing()).on_press(
                |_: &mut State| {
                    if !laya::installed() {
                        if laya::installing() {
                            log("done", "laya is still installing\u{2026}");
                        } else {
                            start_laya_install();
                        }
                        return;
                    }
                    let on = !shared().laya.fetch_xor(true, Ordering::Relaxed);
                    if on {
                        std::thread::spawn(|| {
                            if let Err(e) = laya::ensure() {
                                log("note", format!("laya: {e}"));
                            }
                        });
                    } else {
                        laya::stop();
                    }
                    log(
                        "done",
                        if on {
                            "laya-browser + laya-cua on"
                        } else {
                            "laya off (worker stopped)"
                        },
                    );
                },
            ),
        );
    let assist_row = row()
        .gap(6.0)
        .child(
            pill(
                if crate::assist::mode() == crate::assist::Mode::ShowMe { "Show me" } else { "Do it" },
                true,
                crate::assist::mode() == crate::assist::Mode::ShowMe,
            )
            .on_press(|_: &mut State| {
                let show = crate::assist::mode() == crate::assist::Mode::DoIt;
                crate::assist::set_mode(if show { crate::assist::Mode::ShowMe } else { crate::assist::Mode::DoIt });
                log(
                    "done",
                    if show {
                        "Show me: I will circle each step and say it, and you click"
                    } else {
                        "Do it: I will do the steps myself"
                    },
                );
            }),
        )
        .child(
            pill(
                if crate::assist::fast() { "Speed: Fast" } else { "Speed: Safe glide" },
                true,
                false,
            )
            .on_press(|_: &mut State| {
                crate::assist::set_fast(!crate::assist::fast());
            }),
        )
        .child(pill("Overlay", crate::overlay::enabled(), false).on_press(|_: &mut State| {
            crate::overlay::set_enabled(!crate::overlay::enabled());
        }))
        .child(
            pill(
                &if crate::assist::audit_on() {
                    format!("Action log ({})", crate::assist::audit_count())
                } else {
                    "Action log off".into()
                },
                crate::assist::audit_on(),
                false,
            )
            .on_press(|_: &mut State| {
                let on = !crate::assist::audit_on();
                crate::assist::set_audit(on);
                log(
                    "done",
                    if on {
                        "Action log on: held, cancelled and failed actions go to %LOCALAPPDATA%\\HandDive\\audit.log"
                    } else {
                        "Action log off"
                    },
                );
            }),
        );
    let toggles = row()
        .gap(6.0)
        .child(
            pill("Voice replies", !speech::muted(), false).on_press(|_: &mut State| {
                speech::set_muted(!speech::muted());
            }),
        )
        .child(
            pill("Snap \u{1faf0}", s.snap_on.load(Ordering::Relaxed), false).on_press(
                |_: &mut State| {
                    shared().snap_on.fetch_xor(true, Ordering::Relaxed);
                },
            ),
        )
        .child(
            pill(
                &format!("Reach: {}", gestures::RANGE_NAMES[gestures::range()]),
                true,
                false,
            )
            .on_press(|_: &mut State| {
                gestures::set_range(gestures::range() + 1);
                log(
                    "done",
                    format!(
                        "Cursor reach: {} (smaller hand moves cover the screen)",
                        gestures::RANGE_NAMES[gestures::range()]
                    ),
                );
            }),
        );

    let caption = st
        .log
        .iter()
        .find(|(k, _)| matches!(*k, "says" | "done" | "you" | "system 0" | "system 1"))
        .map(|(_, t)| t.clone())
        .unwrap_or_else(|| "Make a fist and talk, or type below.".into());
    let face = row()
        .w_full()
        .gap(12.0)
        .center_y()
        .padding(8.0)
        .radius(16.0)
        .fill(rgb(5, 6, 11))
        .child(
            el().key("avatar")
                .size(avatar::SIZE as f32, avatar::SIZE as f32)
                .radius(avatar::SIZE as f32 / 2.0)
                .pixels(&s.avatar),
        )
        .child(
            col()
                .gap(6.0)
                .grow(1.0)
                .shrink()
                .min_w(0.0)
                .child(
                    text(st.mood.label().to_string())
                        .font(TextStyle::new(15.0, 800.0))
                        .color(accent),
                )
                .child(
                    text(caption)
                        .max_lines(4)
                        .font(TextStyle::new(12.0, 400.0))
                        .color(fg),
                ),
        );

    let hud = row()
        .w_full()
        .justify_between()
        .padding(8.0)
        .child(button(
            "gesture",
            &st.gesture,
            12.0,
            fg,
            rgb(5, 6, 11),
            24.0,
        ))
        .child(
            button(
                "mode",
                if st.live { "Controlling" } else { "Paused" },
                12.0,
                if st.live { rgb(6, 16, 24) } else { fg },
                if st.live {
                    rgb(62, 229, 143)
                } else {
                    rgb(5, 6, 11)
                },
                24.0,
            )
            .on_press(|_: &mut State| {
                shared().live.fetch_xor(true, Ordering::Relaxed);
            }),
        );
    let mut stage = col()
        .key("stage")
        .w_full()
        .h(190.0)
        .radius(16.0)
        .fill(rgb(5, 6, 11))
        .pixels(&s.preview)
        .child(hud);
    if st.listening {
        stage = stage.child(row().w_full().grow(1.0).center().child(button(
            "listening",
            "\u{25cf} Listening\u{2026} open your fist to send",
            12.0,
            fg,
            rgb(255, 77, 122),
            28.0,
        )));
    }

    let legend_grid = col()
        .gap(6.0)
        .child(
            row()
                .gap(6.0)
                .child(legend("\u{1f590}", "Palm moves cursor"))
                .child(legend("\u{1f90f}", "Pinch click \u{b7} hold drags")),
        )
        .child(
            row()
                .gap(6.0)
                .child(legend("\u{1f90c}", "Middle pinch right-click"))
                .child(legend("\u{270c}", "Two fingers scroll")),
        )
        .child(
            row()
                .gap(6.0)
                .child(legend("\u{1f48d}", "Ring pinch double-click"))
                .child(legend("\u{1faf0}", "Snap opens This PC")),
        )
        .child(
            row()
                .gap(6.0)
                .child(legend(
                    "\u{270c}+\u{1faf0}",
                    "Chrome \u{b7} \u{261d}+\u{1faf0} desktop",
                ))
                .child(legend("\u{1faf0}\u{1faf0}", "Double snap = talk 4 s")),
        )
        .child(
            row()
                .gap(6.0)
                .child(legend("\u{270a}", "Fist = push to talk"))
                .child(legend("\u{1f44d}\u{1f44e}", "Confirm \u{b7} cancel")),
        )
        .child(
            row()
                .gap(6.0)
                .child(legend("\u{1f918}", "Pause \u{b7} resume"))
                .child(legend("Esc", "Esc twice stops all")),
        );

    let field = text_input(&st.cmd, TextStyle::new(13.0, 400.0))
        .key("cmd")
        .label("Command")
        .grow(1.0)
        .min_h(36.0)
        .padding(8.0)
        .radius(10.0)
        .fill(rgb(10, 12, 20))
        .on_edit(|st: &mut State| &mut st.cmd)
        .on_submit(|st: &mut State, _: &mut Tx| {
            let t = std::mem::take(&mut st.cmd.text);
            if !t.trim().is_empty() {
                let _ = shared().jobs.try_send(t.trim().to_string());
            }
            st.cmd = TextEdit::default();
        });
    let mut brain_box = col()
        .w_full()
        .gap(8.0)
        .padding(12.0)
        .radius(14.0)
        .fill(rgb(14, 16, 26))
        .child(text("COMMAND").font(TextStyle::new(11.0, 700.0)).color(dim))
        .child(row().w_full().gap(6.0).child(field));
    if let Some(q) = &st.confirm {
        brain_box = brain_box.child(
            col()
                .gap(8.0)
                .padding(10.0)
                .radius(10.0)
                .fill(rgb(40, 30, 10))
                .child(text(q.clone()).font(type_::BODY).color(fg))
                .child(
                    row()
                        .gap(8.0)
                        .child(
                            button(
                                "yes",
                                "\u{1f44d} Do it",
                                12.0,
                                rgb(27, 18, 0),
                                rgb(255, 181, 71),
                                28.0,
                            )
                            .on_press(|_: &mut State| {
                                answer_confirm(true);
                            }),
                        )
                        .child(
                            button("no", "\u{1f44e} Cancel", 12.0, fg, rgb(30, 34, 50), 28.0)
                                .on_press(|_: &mut State| {
                                    answer_confirm(false);
                                }),
                        ),
                ),
        );
    }
    let mut lines = col().gap(4.0);
    for (i, (k, t)) in st.log.iter().enumerate() {
        let c = match *k {
            "you" => accent,
            "says" => rgb(255, 181, 71),
            "note" => rgb(255, 77, 122),
            "system 0" | "system 1" => violet,
            _ => rgb(62, 229, 143),
        };
        lines = lines.child(
            row()
                .key(format!("log-{}-{i}", st.log.len()))
                .gap(8.0)
                .padding(6.0)
                .radius(8.0)
                .fill(rgb(10, 12, 20))
                .child(el().w(2.0).h(16.0).fill(c))
                .child(
                    text(k.to_string())
                        .w(58.0)
                        .font(TextStyle::new(11.0, 600.0))
                        .color(dim),
                )
                .child(
                    text(t.clone())
                        .grow(1.0)
                        .shrink()
                        .min_w(0.0)
                        .max_lines(2)
                        .font(TextStyle::new(12.0, 400.0))
                        .color(fg),
                ),
        );
    }
    brain_box = brain_box.child(
        lines
            .scroll(rune::ScrollSpec::default())
            .shrink()
            .min_h(0.0)
            .max_h(220.0),
    );

    let m = &st.metrics;
    let metric = |k: &str, v: String| {
        row()
            .gap(4.0)
            .child(
                text(k.to_string())
                    .font(TextStyle::new(11.0, 400.0))
                    .color(dim),
            )
            .child(
                text(if v.is_empty() { "\u{2013}".into() } else { v })
                    .font(TextStyle::new(11.0, 700.0))
                    .color(fg),
            )
    };
    let footer = row()
        .gap(12.0)
        .child(metric(
            "hands",
            if m.hands_ms > 0.0 {
                format!("{:.1} ms", m.hands_ms)
            } else {
                String::new()
            },
        ))
        .child(metric(
            "camera",
            if m.fps > 0.0 {
                format!("{:.0} fps", m.fps)
            } else {
                String::new()
            },
        ))
        .child(metric("model", m.ttft.clone()))
        .child(metric("decode", m.decode.clone()));
    let resources = row()
        .gap(12.0)
        .child(metric("CPU \u{b7} app RAM", m.cpu.clone()))
        .child(metric("GPU", m.gpu.clone()));

    let main = col()
        .w_full()
        .grow(1.0)
        .shrink()
        .min_h(0.0)
        .padding(14.0)
        .gap(10.0)
        .child(header)
        .child(window_row)
        .child(pills)
        .child(toggles)
        .child(assist_row)
        // Ava (3D) replaces the small face when she is shown.
        .child(if ava_shown() { el() } else { face })
        // The camera preview only takes room while the camera is on.
        .child(if st.camera { stage } else { el() })
        .child(if st.show_legend { legend_grid } else { el() })
        .child(brain_box.grow(1.0).shrink().min_h(0.0))
        .child(footer)
        .child(resources);
    // Ava's 3D window sits over this reserved strip at the top of the window.
    col()
        .w_full()
        .h_full()
        .fill(rgb(7, 9, 16))
        .child(if ava_shown() {
            el().key("ava-panel").w_full().h(AVA_H).fill(rgb(0, 0, 0))
        } else {
            el()
        })
        .child(main)
}

fn on_key(_: &mut State, k: &rune::KeyEvent, _: &mut Tx) -> bool {
    let _ = (tok::theme(true), k);
    false
}

pub fn run() {
    rune::run(AppSpec::<State> {
        setup: Some(setup),
        poll: Some(poll),
        on_key: Some(on_key),
        min_size: Some((400.0, 640.0)),
        ..AppSpec::new("HandDive", (440.0, 800.0), init, view)
    });
    shared().brain.stop();
    laya::stop();
    close_ava();
    crate::memory::stop();
}
