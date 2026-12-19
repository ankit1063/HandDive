//! HandDive: control your computer with hand gestures and your voice.
//!
//! One native Rust app (rune UI). Hand tracking runs on ONNX Runtime
//! (DirectML GPU), speech + screen understanding run on LFM3-Omni-2B through
//! llama.cpp on CUDA, and nothing leaves your machine.

#![windows_subsystem = "windows"]

mod agent;
mod app;
mod assist;
mod ava;
mod avatar;
mod bench;
mod brain;
mod camera;
mod face;
mod gestures;
mod hands;
mod input;
mod launch;
mod laya;
mod memory;
mod observe;
mod overlay;
mod platform;
mod setup;
mod snap;
mod speech;
mod sysinfo;
mod voice;

use std::sync::atomic::AtomicBool;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub static DRY_RUN: AtomicBool = AtomicBool::new(false);
/// `--camera`: start the camera with the window.
pub static AUTOSTART: AtomicBool = AtomicBool::new(false);
/// `--ava`: open Ava, the 3D avatar, with the window.
pub static WITH_AVA: AtomicBool = AtomicBool::new(false);
/// `--demo <wav>`: scripted demo for the README video.
pub static DEMO: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

const HELP: &str = "\
HandDive - hand gestures + voice, on-device computer control

USAGE:
    handdive [COMMAND] [OPTIONS]

COMMANDS:
    run          Open the HandDive window (default)
    setup        Download the runtimes and models (~2.4 GB with CUDA, once)
    bench        Measure this machine (capture, OCR, hands, LFM3-Omni)
    hands-test   Run hand tracking on an image: --image <file> [--out <prefix>]
    ask <text>   Run one command or question through the agent (add --dry-run to only log,
                 --show-me to only point at each step, --fast to snap instead of glide)
    say <text>   Speak a line with the voice-reply engine
    laya-setup   Install laya-browser + laya-cua (the app also does this by itself)
    memory       Show what Ava and HandDive remember (PostgreSQL in Docker)
    doctor       Print what HandDive can see (JSON)
    help         Show this text

OPTIONS:
    --dry-run       Log actions instead of performing them
    --camera        Start the camera as soon as the window opens
    --ava           Open Ava (3D talking avatar, hands-free voice) with the window
    --demo <wav>    Scripted demo (synthetic hand + recorded command)
    --iters <n>     Iterations for `bench` (default 50)
    --json <file>   Write `bench` results to a JSON file
    --wav <file>    16 kHz speech clip for the `bench` speech test
    --hand <file>   Photo of a hand for the `bench` tracking test
    --no-brain      Skip the LFM3-Omni part of `bench`
    --version       Print the version
";

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

/// The exe is a GUI-subsystem binary; reattach to the terminal for CLI output.
fn attach_console() {
    #[cfg(windows)]
    unsafe {
        let _ = windows::Win32::System::Console::AttachConsole(
            windows::Win32::System::Console::ATTACH_PARENT_PROCESS,
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args
        .first()
        .filter(|a| !a.starts_with("--"))
        .map(String::as_str)
        .unwrap_or("run");
    if cmd != "run" || args.iter().any(|a| a.starts_with("--")) {
        attach_console();
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("handdive {VERSION}");
        return;
    }
    platform::init_dpi_awareness();
    DRY_RUN.store(
        args.iter().any(|a| a == "--dry-run"),
        std::sync::atomic::Ordering::Relaxed,
    );
    if let Some(w) = flag(&args, "--demo") {
        let _ = DEMO.set(w.into());
    }
    AUTOSTART.store(
        args.iter().any(|a| a == "--camera"),
        std::sync::atomic::Ordering::Relaxed,
    );
    WITH_AVA.store(
        args.iter().any(|a| a == "--ava"),
        std::sync::atomic::Ordering::Relaxed,
    );

    match cmd {
        "run" => app::run(),
        "setup" => {
            if let Err(e) = setup::run() {
                eprintln!("handdive setup: {e}");
                std::process::exit(1);
            }
        }
        "bench" => bench::run(&bench::Opts {
            iters: flag(&args, "--iters")
                .and_then(|n| n.parse().ok())
                .unwrap_or(50),
            json: flag(&args, "--json"),
            wav: flag(&args, "--wav"),
            hand: flag(&args, "--hand"),
            brain: !args.iter().any(|a| a == "--no-brain"),
        }),
        "hands-test" => hands_test(&args),
        "ask" => ask(&args),
        "say" => {
            speech::say(args[1..].join(" "));
            std::thread::sleep(std::time::Duration::from_millis(300));
            while speech::speaking() {
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        }
        "face-test" => {
            // Run the face detector on a photo: prints where the face is.
            let img = image::open(flag(&args, "--image").expect("--image <file>"))
                .expect("read image")
                .to_rgb8();
            let f = hands::Frame {
                rgb: img.as_raw(),
                w: img.width() as usize,
                h: img.height() as usize,
            };
            match face::Detector::new().and_then(|mut d| d.find(&f)) {
                Ok(Some(face)) => println!(
                    "face at {:.2}, {:.2} (score {:.2})",
                    face.x, face.y, face.score
                ),
                Ok(None) => println!("no face"),
                Err(e) => println!("error: {e}"),
            }
        }
        "memory" => {
            // What Ava and HandDive remember (PostgreSQL in Docker).
            memory::start();
            for _ in 0..300 {
                if memory::ready() || memory::failed() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            match memory::counts() {
                Some((m, l)) => {
                    println!("{m} messages, {l} lessons");
                    for line in memory::recent(10).unwrap_or_default() {
                        println!("  {line}");
                    }
                }
                None => println!("memory is not available (is Docker running?)"),
            }
        }
        "elements" => {
            // What the agent reads from the window in front (for debugging plans).
            platform::start_watchers();
            std::thread::sleep(std::time::Duration::from_millis(400));
            let t = observe::elements(platform::target(), 600, 250);
            println!(
                "{} ({} elements)",
                platform::target_title(),
                t.elements.len()
            );
            for e in &t.elements {
                println!(
                    "#{} {} {} @{},{} {}x{} {:?}",
                    e.id, e.role, e.kind, e.x, e.y, e.w, e.h, e.label
                );
            }
        }
        "overlay-test" => {
            // Each reticle state for 3 s, with a ring and a caption (for checking the overlay).
            overlay::start();
            let sleep = |ms| std::thread::sleep(std::time::Duration::from_millis(ms));
            for (k, label) in [
                (overlay::Reticle::Glide, ""),
                (overlay::Reticle::Pinch, "SNAP: Images"),
                (overlay::Reticle::Agent, "CLICK \u{b7} laya 82%"),
                (overlay::Reticle::Gate, "HOLD FOR \u{1f44d}"),
            ] {
                overlay::annotate(
                    vec![(1640, 150, 90, 40, "CLICK \u{b7} laya".into())],
                    "Clicking \u{201c}Images\u{201d}",
                    3.0,
                );
                overlay::reticle(1685, 170, k, label);
                sleep(3000);
            }
            overlay::amber(true);
            sleep(2000);
        }
        "laya-setup" => {
            if let Err(e) = laya::install(&|l| println!("{l}")) {
                eprintln!("laya setup: {e}");
                std::process::exit(1);
            }
        }
        "doctor" => println!(
            "{}",
            serde_json::to_string_pretty(&platform::doctor()).unwrap()
        ),
        "help" | "-h" | "--help" => print!("{HELP}"),
        other => {
            eprintln!("handdive: unknown command `{other}`\n");
            eprint!("{HELP}");
            std::process::exit(2);
        }
    }
}

struct CliHost;

impl agent::Host for CliHost {
    fn event(&self, e: agent::Event) {
        match e {
            agent::Event::Log(k, t) => println!("[{k}] {t}"),
            agent::Event::Model(t) => println!(
                "  model: {:.0} ms ({} prompt tokens, {:.0} tok/s)",
                t.total_ms, t.prompt_tokens, t.decode_tps
            ),
        }
    }
    fn confirm(&self, q: String) -> bool {
        println!("[confirm] {q} -> no (CLI)");
        false
    }
    fn cancelled(&self) -> bool {
        false
    }
}

/// `handdive ask "<text>"`: one agent run from the terminal.
fn ask(args: &[String]) {
    let text: Vec<&str> = args[1..]
        .iter()
        .filter(|a| !a.starts_with("--"))
        .map(String::as_str)
        .collect();
    let text = text.join(" ");
    platform::start_watchers();
    overlay::start();
    memory::start();
    for _ in 0..150 {
        if memory::ready() || memory::failed() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    if args.iter().any(|a| a == "--show-me") {
        assist::set_mode(assist::Mode::ShowMe);
    }
    if args.iter().any(|a| a == "--fast") {
        assist::set_fast(true);
    }
    std::thread::sleep(std::time::Duration::from_millis(300));
    let exec = input::Executor::new(DRY_RUN.load(std::sync::atomic::Ordering::Relaxed));
    let brain = brain::Brain::new();
    let use_laya = laya::installed() && !args.iter().any(|a| a == "--no-laya");
    if use_laya {
        if let Err(e) = laya::ensure() {
            println!("laya: {e}");
        }
    }
    let t0 = std::time::Instant::now();
    if let Err(e) = agent::run(&text, &exec, &brain, use_laya, &CliHost) {
        println!("[error] {e}");
    }
    println!("total {} ms", t0.elapsed().as_millis());
    std::thread::sleep(std::time::Duration::from_millis(300));
    while speech::speaking() {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    brain.stop();
    laya::stop();
    memory::stop();
}

/// Run the hand tracker on an image file: draws landmarks into `<out>-cpu.png`
/// / `<out>-gpu.png` and times the palm detector and landmark model.
fn hands_test(args: &[String]) {
    let img = image::open(flag(args, "--image").expect("--image <file>"))
        .expect("read image")
        .to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let frame = hands::Frame {
        rgb: img.as_raw(),
        w,
        h,
    };
    let dir = hands::data_dir().join("models");
    for gpu in [false, true] {
        let t0 = std::time::Instant::now();
        let mut tr = match hands::Tracker::new(&dir, gpu) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("tracker: {e}");
                continue;
            }
        };
        let load = t0.elapsed().as_secs_f64() * 1000.0;
        let (hand, t) = tr.step(&frame).expect("step");
        let Some(hand) = hand else {
            println!("{}: no hand found (palm {:.1} ms)", tr.device, t.palm_ms);
            continue;
        };
        let (mut det, mut trk) = (vec![], vec![]);
        for _ in 0..100 {
            trk.push(tr.step(&frame).unwrap().1.landmark_ms);
        }
        for _ in 0..50 {
            det.push(tr.detect_only(&frame).unwrap().1);
        }
        let p50 = |v: &mut Vec<f32>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        println!(
            "{}: load {load:.0} ms | palm detect p50 {:.2} ms | landmarks p50 {:.2} ms | pose {:?}",
            tr.device,
            p50(&mut det),
            p50(&mut trk),
            gestures::classify(&hand)
        );
        if let Some(out) = flag(args, "--out") {
            let mut canvas = img.clone();
            for p in hand.iter() {
                let (cx, cy) = ((p.x * w as f32) as i32, (p.y * h as f32) as i32);
                for dy in -4..=4 {
                    for dx in -4..=4 {
                        let (x, y) = (cx + dx, cy + dy);
                        if x >= 0
                            && y >= 0
                            && (x as usize) < w
                            && (y as usize) < h
                            && dx * dx + dy * dy <= 16
                        {
                            canvas.put_pixel(x as u32, y as u32, image::Rgb([20, 220, 255]));
                        }
                    }
                }
            }
            canvas
                .save(format!("{out}-{}.png", if gpu { "gpu" } else { "cpu" }))
                .unwrap();
        }
    }
}
