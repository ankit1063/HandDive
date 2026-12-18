//! `handdive bench`: measures the native half on this machine. Every number
//! comes from a timer around a real call; nothing is estimated.

use crate::{brain, camera, hands, observe, platform, voice};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

fn stats(mut v: Vec<f64>) -> Value {
    if v.is_empty() {
        return Value::Null;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let r = |x: f64| (x * 1000.0).round() / 1000.0;
    json!({ "n": v.len(), "mean_ms": r(mean), "p50_ms": r(pct(0.5)), "p95_ms": r(pct(0.95)), "min_ms": r(v[0]), "max_ms": r(v[v.len() - 1]) })
}

fn time<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed().as_secs_f64() * 1000.0)
}

pub struct Opts<'a> {
    pub iters: usize,
    pub json: Option<&'a str>,
    pub wav: Option<&'a str>,
    pub hand: Option<&'a str>,
    pub brain: bool,
}

fn gpu_mem_mb() -> Option<u64> {
    let o = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&o.stdout)
        .trim()
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

fn hand_bench(out: &mut serde_json::Map<String, Value>, opts: &Opts) {
    let dir = hands::data_dir().join("models");
    // Tracked path on a still photo of a hand (detector once, then landmarks only).
    if let Some(path) = opts.hand {
        if let Ok(img) = image::open(path) {
            let img = img.to_rgb8();
            let f = hands::Frame {
                rgb: img.as_raw(),
                w: img.width() as usize,
                h: img.height() as usize,
            };
            for gpu in [true, false] {
                let Ok(mut tr) = hands::Tracker::new(&dir, gpu) else {
                    continue;
                };
                let (mut det, mut lm) = (vec![], vec![]);
                for _ in 0..5 {
                    let _ = tr.step(&f);
                }
                for _ in 0..100 {
                    if let Ok((_, t)) = tr.step(&f) {
                        lm.push(t.landmark_ms as f64);
                    }
                }
                for _ in 0..100 {
                    if let Ok((_, ms)) = tr.detect_only(&f) {
                        det.push(ms as f64);
                    }
                }
                out.insert(
                    format!("hands_photo_{}", if gpu { "gpu" } else { "cpu" }),
                    json!({ "device": tr.device, "palm_detector": stats(det), "landmarks": stats(lm), "hand_found": tr.tracking() }),
                );
            }
        }
    }
    // Live webcam: the real input, with whatever is in front of the camera.
    let mail = Arc::new(camera::Mailbox::default());
    let run = Arc::new(AtomicBool::new(true));
    let cam_stats = Arc::new(std::sync::Mutex::new(None));
    camera::spawn(mail.clone(), run.clone(), cam_stats.clone());
    let Ok(mut tr) = hands::Tracker::new(&dir, false) else {
        return;
    };
    let (mut seq, mut per, mut found, mut lat) = (0, vec![], 0, vec![]);
    let t0 = Instant::now();
    while per.len() < 300 && t0.elapsed() < Duration::from_secs(40) {
        let Some(img) = mail.next(seq, Duration::from_millis(500)) else {
            continue;
        };
        seq = img.seq;
        let t = Instant::now();
        if let Ok((h, _)) = tr.step(&hands::Frame {
            rgb: &img.rgb,
            w: img.w,
            h: img.h,
        }) {
            per.push(t.elapsed().as_secs_f64() * 1000.0);
            found += h.is_some() as usize;
            // camera timestamp -> result: capture-to-decision latency
            lat.push(img.at.elapsed().as_secs_f64() * 1000.0);
        }
    }
    run.store(false, Ordering::Relaxed);
    let wall = t0.elapsed().as_secs_f64();
    let cam = cam_stats.lock().unwrap().as_ref().map(|c| c.format.clone());
    out.insert(
        "hands_webcam".into(),
        json!({ "device": tr.device, "camera": cam, "frames": per.len(), "frames_with_hand": found,
                "fps": per.len() as f64 / wall, "per_frame": stats(per), "frame_to_result": stats(lat) }),
    );
}

fn brain_bench(out: &mut serde_json::Map<String, Value>, opts: &Opts) {
    if !brain::Brain::installed() {
        out.insert(
            "lfm3".into(),
            json!({ "error": "not installed; run `handdive setup`" }),
        );
        return;
    }
    let b = brain::Brain::new();
    let vram0 = gpu_mem_mb();
    let (r, load_ms) = time(|| b.ensure());
    if let Err(e) = r {
        out.insert("lfm3".into(), json!({ "error": e }));
        return;
    }
    let vram1 = gpu_mem_mb();
    let mut asr = vec![];
    if let Some(samples) = opts
        .wav
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| voice::read_wav(&b))
    {
        for _ in 0..3 {
            if let Ok((text, t)) = b.transcribe(&samples) {
                asr.push(json!({ "text": text, "total_ms": t.total_ms, "prompt_tokens": t.prompt_tokens, "prompt_ms": t.prompt_ms, "tokens": t.tokens }));
            }
        }
        out.insert(
            "speech_clip_s".into(),
            json!(samples.len() as f64 / 16000.0),
        );
    }
    // Plan on a known, private-free window: Windows Calculator.
    let calc = std::process::Command::new("calc.exe").spawn();
    std::thread::sleep(Duration::from_millis(2500));
    let mut plans = vec![];
    for _ in 0..3 {
        let Ok(frame) = observe::capture(1024, 70) else {
            break;
        };
        let tree = observe::elements(platform::target(), 400, 150);
        let list: Vec<String> = tree
            .elements
            .iter()
            .take(90)
            .map(|e| format!("#{} {} \"{}\"", e.id, e.role, e.label))
            .collect();
        match b.plan("Calculate 7 plus 8", &frame.jpeg, &platform::target_title(), &list.join("\n"), &[]) {
            Ok((call, t)) => plans.push(json!({ "elements": tree.elements.len(), "total_ms": t.total_ms, "prompt_tokens": t.prompt_tokens,
                "prompt_ms": t.prompt_ms, "tokens": t.tokens, "decode_tps": t.decode_tps, "call": { "name": call.name, "args": call.args } })),
            Err(e) => plans.push(json!({ "error": e })),
        }
    }
    if calc.is_ok() {
        let _ = std::process::Command::new("taskkill")
            .args(["/IM", "CalculatorApp.exe", "/F"])
            .output();
    }
    let vram2 = gpu_mem_mb();
    let server_mb = b.server_memory_mb();
    b.stop();
    std::thread::sleep(Duration::from_millis(800));
    out.insert(
        "lfm3".into(),
        json!({ "backend": "llama.cpp b13465 CUDA 12.4, Q4_K_M + mmproj Q8_0", "load_ms": load_ms,
                "vram_mb": { "before": vram0, "after_load": vram1, "after_requests": vram2, "after_stop": gpu_mem_mb() },
                "server_ram_mb": server_mb, "asr": asr, "plan": plans }),
    );
}

pub fn run(opts: &Opts) {
    let (iters, json_out) = (opts.iters, opts.json);
    let iters = iters.max(5);
    let mut out = serde_json::Map::new();
    let exe = std::env::current_exe().ok();
    out.insert("version".into(), json!(crate::VERSION));
    out.insert(
        "binary_bytes".into(),
        json!(
            exe.as_ref()
                .and_then(|p| std::fs::metadata(p).ok())
                .map(|m| m.len())
        ),
    );
    out.insert("iterations".into(), json!(iters));

    eprintln!("[1/6] screen capture + JPEG encode ({iters}x)");
    let (mut cap, mut enc, mut size) = (vec![], vec![], 0usize);
    let mut dims = (0, 0);
    for _ in 0..iters {
        match observe::capture(1280, 72) {
            Ok(f) => {
                cap.push(f.capture_ms);
                enc.push(f.encode_ms);
                size = f.jpeg.len();
                dims = (f.width, f.height);
            }
            Err(e) => {
                eprintln!("  capture failed: {e}");
                break;
            }
        }
    }
    out.insert(
        "display".into(),
        json!({ "width": dims.0, "height": dims.1 }),
    );
    out.insert("capture".into(), stats(cap));
    out.insert("encode_1280w_jpeg".into(), stats(enc));
    out.insert("jpeg_bytes".into(), json!(size));

    eprintln!("[1b] on-device OCR of the full-resolution screenshot (10x)");
    if let Ok(f) = observe::capture(640, 60) {
        let (mut ms, mut lines) = (vec![], 0);
        for _ in 0..10 {
            if let Ok((els, t)) = observe::ocr(&f.full, 1, 500) {
                ms.push(t);
                lines = els.len();
            }
        }
        out.insert("ocr".into(), json!({ "lines": lines, "timing": stats(ms) }));
    }

    eprintln!("[2/6] accessibility tree of the foreground window (10x)");
    platform::start_watchers();
    std::thread::sleep(Duration::from_millis(300));
    let hwnd = platform::target();
    let (mut uia, mut n_el, mut n_nodes) = (vec![], 0, 0);
    for _ in 0..10 {
        let t = observe::elements(hwnd, 2000, 150);
        uia.push(t.ms);
        n_el = t.elements.len();
        n_nodes = t.visited;
    }
    out.insert(
        "uia_tree".into(),
        json!({ "window": platform::target_title(), "elements": n_el, "nodes_visited": n_nodes, "timing": stats(uia) }),
    );

    eprintln!("[3/6] input injection: cursor moves in place (200x)");
    let exec = crate::input::Executor::new(false);
    let mut moves = vec![];
    if let (Ok((w, h)), Ok((cx, cy))) = (exec.display(), exec.cursor()) {
        let (nx, ny) = (
            cx as f64 / (w - 1).max(1) as f64,
            cy as f64 / (h - 1).max(1) as f64,
        );
        let mv = crate::input::Action::Move { x: nx, y: ny };
        for _ in 0..200 {
            let (_, ms) = time(|| exec.run(&mv, &[]));
            moves.push(ms);
        }
    }
    out.insert("input_move".into(), stats(moves));

    eprintln!("[4/6] hand tracking on the live webcam (300 frames, palm detector + landmarks)");
    hand_bench(&mut out, opts);

    eprintln!("[5/6] LFM3-Omni on CUDA via llama.cpp (load, speech, planning)");
    if opts.brain {
        brain_bench(&mut out, opts);
    }

    eprintln!("[6/6] memory");
    let (ws, peak) = platform::memory();
    out.insert("memory".into(), json!({ "working_set_mb": ws as f64 / 1048576.0, "peak_working_set_mb": peak as f64 / 1048576.0 }));

    let v = Value::Object(out);
    let text = serde_json::to_string_pretty(&v).unwrap();
    println!("{text}");
    if let Some(path) = json_out {
        std::fs::write(path, &text).expect("write bench json");
        eprintln!("wrote {path}");
    }
}
