//! Ava: the 3D talking avatar (TalkingHead + HeadAudio lip-sync, Silero VAD),
//! from the townbox/ava Space, as HandDive's face and hands-free ears.
//!
//! * `install()` fetches the Space's static files at a pinned revision into
//!   %LOCALAPPDATA%\HandDive\ava (about 45 MB, once).
//! * `serve()` serves them on 127.0.0.1 with two changes: its WebGPU model
//!   worker is replaced by HandDive's bridge (assets/ava/model-worker.js), and
//!   the web-font links are dropped, so the page makes no outside requests.
//! * Each turn Ava hears is POSTed to /api/respond; HandDive hears it with
//!   LFM3-Omni, answers or acts, and sends back the spoken reply as samples.
//! * `open()` starts her in an app window of Chrome or Edge with a private
//!   profile; the app then puts that window inside its own, at the top.

use crate::hands::data_dir;
use serde_json::json;
use std::io::Read;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub const PORT: u16 = 8790;
pub const TITLE: &str = "Ava";
const SPACE: &str =
    "https://huggingface.co/spaces/townbox/ava/resolve/768dea901ec22548a9b7054506e3ce8aeb026133";
const BRIDGE: &str = include_str!("../assets/ava/model-worker.js");
/// What the page needs. Not taken: the in-browser model (replaced by the
/// bridge), the CC BY-NC sample avatar and the Space's thumbnails.
const FILES: &[&str] = &[
    "index.html",
    "chunk-4rz616bb.js",
    "chunk-4t726cmy.css",
    "avatars/ava-hd.glb",
    "avatars/ava-hd-mobile.glb",
    "avatars/ava-eye-spec.webp",
    "avatars/ava-lids.webp",
    "avatars/ava-skin-grain.webp",
    "vendor/headworklet.min.mjs",
    "vendor/model-en-mixed.bin",
    "vendor/ort-wasm-simd-threaded.mjs",
    "vendor/ort-wasm-simd-threaded.wasm",
    "vendor/ort.wasm.min.mjs",
    "vendor/silero_vad_v5.onnx",
    "workers/conversation.js",
    "workers/vad-segmenter.js",
    "workers/vad-worker.js",
    "worklets/audio-playback.js",
    "worklets/mic-capture.js",
    "loading/02.mp3",
    "loading/03.mp3",
    "loading/04.mp3",
    "loading/05.mp3",
    "loading/06.mp3",
    "loading/07.mp3",
    "loading/08.mp3",
    "loading/09.mp3",
    "loading/10.mp3",
];

/// Called with each heard turn (16 kHz mono). It calls `say` for every line
/// Ava should speak, as soon as it is known ("Opening YouTube." before the
/// action, "Done, it is open." once it is verified), so speech and action stay in step.
pub type Handler = fn(&[f32], &(dyn Fn(String) + Sync));

/// Commands for Ava's face and body, picked up by her page (assets/ava/control.js).
static CTL: std::sync::Mutex<Vec<serde_json::Value>> = std::sync::Mutex::new(Vec::new());
/// Where your face is in the camera (selfie view, 0..1) and when it was seen.
static FACE: std::sync::Mutex<Option<(f32, f32, std::time::Instant)>> = std::sync::Mutex::new(None);
const CONTROL: &str = include_str!("../assets/ava/control.js");

/// Queue a command for Ava: {"mood":"happy"}, {"gesture":"thumbup"},
/// {"emoji":"\u{1f914}"}, {"glasses":false}.
pub fn cmd(v: serde_json::Value) {
    let mut q = CTL.lock().unwrap();
    if q.len() < 32 {
        q.push(v);
    }
}

/// Ava says `text` out loud (outside a turn she heard herself), lip-synced.
pub fn speak(text: String) {
    if let Some(pcm) = crate::speech::synthesize(&text, 24_000) {
        let bytes: Vec<u8> = pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
        cmd(json!({ "say": b64(&bytes), "text": format!("{text} ") }));
    }
}

/// Your face, for Ava's eyes.
pub fn face(x: f32, y: f32) {
    *FACE.lock().unwrap() = Some((x, y, std::time::Instant::now()));
}

/// Reads a channel of byte chunks as one stream (a chunked HTTP body).
struct ChanReader {
    rx: crossbeam_channel::Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
}

impl Read for ChanReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.pos >= self.buf.len() {
            match self.rx.recv() {
                Ok(b) => {
                    self.buf = b;
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let n = out.len().min(self.buf.len() - self.pos);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

static HANDLER: OnceLock<Handler> = OnceLock::new();
static SERVING: AtomicBool = AtomicBool::new(false);
static ABORT: AtomicBool = AtomicBool::new(false);

pub fn dir() -> PathBuf {
    data_dir().join("ava")
}

pub fn installed() -> bool {
    FILES.iter().all(|f| dir().join(f).exists())
}

pub fn install(say: &dyn Fn(String)) -> Result<(), String> {
    let d = dir();
    for (i, f) in FILES.iter().enumerate() {
        let to = d.join(f);
        if to.exists() {
            continue;
        }
        if let Some(p) = to.parent() {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        if f.ends_with(".glb") {
            say(format!("Ava {}/{}: {f}", i + 1, FILES.len()));
        }
        crate::setup::download(&format!("{SPACE}/{f}"), &to)?;
    }
    Ok(())
}

/// Was the current Ava turn cancelled (she was talked over)?
pub fn aborted() -> bool {
    ABORT.load(Ordering::Relaxed)
}

fn mime(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "wasm" => "application/wasm",
        "json" => "application/json",
        "webp" => "image/webp",
        "mp3" => "audio/mpeg",
        "glb" => "model/gltf-binary",
        _ => "application/octet-stream",
    }
}

fn b64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            s.push(if i <= c.len() {
                T[(n >> (18 - 6 * i) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    s
}

/// index.html without its Google Fonts links (the page falls back to system fonts).
fn page() -> Option<Vec<u8>> {
    let html = std::fs::read_to_string(dir().join("index.html")).ok()?;
    let kept: Vec<&str> = html
        .lines()
        .filter(|l| !l.contains("fonts.googleapis.com") && !l.contains("fonts.gstatic.com"))
        .collect();
    let out = remove_font_link(&kept.join("\n")).replace(
        "</body>",
        "<script type=\"module\" src=\"./handdive-control.js\"></script>\n</body>",
    );
    Some(out.into_bytes())
}

fn remove_font_link(html: &str) -> String {
    // A multi-line `<link ... rel="stylesheet" />` whose href line was dropped above.
    let mut s = html.to_string();
    while let Some(i) = s.find("<link\n      rel=\"stylesheet\"\n    />") {
        s.replace_range(i..i + "<link\n      rel=\"stylesheet\"\n    />".len(), "");
    }
    s
}

/// Start the local server once. `handler` answers each heard turn.
pub fn serve(handler: Handler) -> Result<(), String> {
    let _ = HANDLER.set(handler);
    if SERVING.swap(true, Ordering::SeqCst) {
        return Ok(());
    }
    let server = tiny_http::Server::http(("127.0.0.1", PORT)).map_err(|e| {
        SERVING.store(false, Ordering::SeqCst);
        format!("Ava server: {e}")
    })?;
    std::thread::Builder::new()
        .name("ava-http".into())
        .spawn(move || {
            for req in server.incoming_requests() {
                std::thread::spawn(move || handle(req));
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn respond(req: tiny_http::Request, code: u16, ctype: &str, body: Vec<u8>) {
    let h = |k: &str, v: &str| tiny_http::Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap();
    let resp = tiny_http::Response::from_data(body)
        .with_status_code(code)
        .with_header(h("Content-Type", ctype))
        .with_header(h("Cache-Control", "no-cache"))
        // Ava's audio worklets and wasm threads need cross-origin isolation.
        .with_header(h("Cross-Origin-Opener-Policy", "same-origin"))
        .with_header(h("Cross-Origin-Embedder-Policy", "require-corp"));
    let _ = req.respond(resp);
}

fn handle(mut req: tiny_http::Request) {
    let url = req.url().split('?').next().unwrap_or("/").to_string();
    let path = url.trim_start_matches('/');
    let path = if path.is_empty() { "index.html" } else { path };
    match (req.method().as_str(), path) {
        ("GET", "api/ready") => respond(
            req,
            200,
            "application/json",
            json!({ "device": "HandDive \u{b7} LFM3 on your GPU" })
                .to_string()
                .into_bytes(),
        ),
        ("POST", "api/abort") => {
            ABORT.store(true, Ordering::Relaxed);
            crate::platform::trigger_stop(300);
            respond(req, 200, "application/json", b"{}".to_vec())
        }
        ("POST", "api/respond") => {
            let mut raw = vec![];
            if req
                .as_reader()
                .take(16 << 20)
                .read_to_end(&mut raw)
                .is_err()
            {
                return respond(req, 400, "text/plain", b"bad body".to_vec());
            }
            let pcm: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            ABORT.store(false, Ordering::Relaxed);
            // One JSON line per spoken line, streamed as the agent works.
            let (tx, rx) = crossbeam_channel::unbounded::<Vec<u8>>();
            std::thread::spawn(move || {
                let say = move |line: String| {
                    if line.trim().is_empty() || aborted() {
                        return;
                    }
                    let audio = crate::speech::synthesize(&line, 24_000)
                        .map(|s| b64(&s.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()))
                        .unwrap_or_default();
                    let _ = tx.send(
                        format!(
                            "{}\n",
                            json!({ "text": format!("{line} "), "audio": audio })
                        )
                        .into_bytes(),
                    );
                };
                if let Some(h) = HANDLER.get() {
                    h(&pcm, &say);
                }
            });
            let h = |k: &str, v: &str| {
                tiny_http::Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap()
            };
            let resp = tiny_http::Response::new(
                tiny_http::StatusCode(200),
                vec![
                    h("Content-Type", "application/x-ndjson"),
                    h("Cache-Control", "no-cache"),
                ],
                ChanReader {
                    rx,
                    buf: vec![],
                    pos: 0,
                },
                None,
                None,
            );
            let _ = req.respond(resp);
        }
        ("GET", "api/ctl") => {
            let cmds: Vec<serde_json::Value> = std::mem::take(&mut *CTL.lock().unwrap());
            let face = FACE
                .lock()
                .unwrap()
                .filter(|f| f.2.elapsed().as_millis() < 1500)
                .map(|f| json!({ "x": f.0, "y": f.1 }));
            respond(
                req,
                200,
                "application/json",
                json!({ "cmds": cmds, "face": face })
                    .to_string()
                    .into_bytes(),
            )
        }
        ("GET", "handdive-control.js") => {
            respond(req, 200, mime(path), CONTROL.as_bytes().to_vec())
        }
        ("GET", "workers/model-worker.js") => {
            respond(req, 200, mime(path), BRIDGE.as_bytes().to_vec())
        }
        ("GET", "index.html") => match page() {
            Some(b) => respond(req, 200, mime(path), b),
            None => respond(req, 404, "text/plain", b"Ava is not installed".to_vec()),
        },
        ("GET", p) if !p.contains("..") && !p.contains(':') => match std::fs::read(dir().join(p)) {
            Ok(b) => respond(req, 200, mime(p), b),
            Err(_) => respond(req, 404, "text/plain", b"not found".to_vec()),
        },
        _ => respond(req, 404, "text/plain", b"not found".to_vec()),
    }
}

fn browser() -> Option<PathBuf> {
    crate::launch::chrome().or_else(|| {
        let p = PathBuf::from(format!(
            r"{}\Microsoft\Edge\Application\msedge.exe",
            std::env::var("ProgramFiles(x86)").unwrap_or_default()
        ));
        p.exists().then_some(p)
    })
}

/// Let Ava's page (and only it) use the microphone without asking: the
/// permission bubble would be hidden inside the HandDive window and she would
/// stay on "Connecting" forever. Written into her private profile before start.
fn grant_mic(profile: &std::path::Path) {
    let dir = profile.join("Default");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("Preferences");
    let mut prefs: serde_json::Value = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_else(|| json!({}));
    let origin = format!("http://127.0.0.1:{PORT},*");
    let allow = json!({ "setting": 1, "last_modified": "13400000000000000" });
    for kind in ["media_stream_mic", "sound", "autoplay"] {
        prefs["profile"]["content_settings"]["exceptions"][kind][&origin] = allow.clone();
    }
    if let Ok(t) = serde_json::to_string(&prefs) {
        let _ = std::fs::write(&path, t);
    }
}

/// Show Ava in her own small window (an app window of Chrome or Edge with a
/// private profile in HandDive's folder).
pub fn open() -> Result<(), String> {
    CTL.lock().unwrap().clear();
    if let Some(h) = crate::platform::find_window_titled(TITLE) {
        crate::platform::focus_window(h);
        return Ok(());
    }
    let exe = browser().ok_or("Chrome or Edge is needed to show Ava")?;
    let profile = data_dir().join("ava-browser");
    grant_mic(&profile);
    let mut cmd = std::process::Command::new(exe);
    // Testing and demos: feed Ava a recorded clip instead of the microphone.
    if let Ok(wav) = std::env::var("HANDDIVE_AVA_TEST_MIC") {
        cmd.arg("--use-fake-ui-for-media-stream")
            .arg("--use-fake-device-for-media-stream")
            .arg(format!("--use-file-for-fake-audio-capture={wav}%noloop"));
    }
    let child = cmd
        .arg(format!("--app=http://127.0.0.1:{PORT}/index.html"))
        .arg(format!("--user-data-dir={}", profile.display()))
        .args([
            "--window-size=460,620",
            "--window-position=-2000,120", // off screen until it is inside HandDive
            "--no-first-run",
            "--no-default-browser-check",
            "--autoplay-policy=no-user-gesture-required",
            "--disable-background-timer-throttling",
        ])
        .spawn()
        .map_err(|e| e.to_string())?;
    // Her browser ends with HandDive, even after a crash.
    crate::brain::tie_to_us(&child);
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn strips_font_links() {
        let html = "<head>\n    <link rel=\"preconnect\" href=\"https://fonts.googleapis.com\" />\n    <link\n      href=\"https://fonts.googleapis.com/css2?family=Inter\"\n      rel=\"stylesheet\"\n    />\n  <link rel=\"stylesheet\" href=\"./a.css\"></head>";
        let kept: Vec<&str> = html
            .lines()
            .filter(|l| !l.contains("fonts.googleapis.com"))
            .collect();
        let out = super::remove_font_link(&kept.join("\n"));
        assert!(!out.contains("googleapis"));
        assert!(out.contains("./a.css"));
        assert!(!out.contains("<link\n"));
    }
}
