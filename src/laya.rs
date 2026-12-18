//! laya System 1, set up and run by the app itself (no manual pip steps).
//!
//! * `install()` fetches uv (one exe), lets uv fetch a private Python 3.12,
//!   installs CUDA PyTorch + the worker's packages into
//!   %LOCALAPPDATA%\HandDive\py, and pre-downloads laya-browser and laya-cua.
//! * The worker (engine/laya_worker.py, embedded in this exe) is a sidecar
//!   like llama-server: started on first use, tied to HandDive's lifetime,
//!   stopped after idle minutes, and offline at runtime.

use crate::hands::data_dir;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const PORT: u16 = 8791;
const UV: &str =
    "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip";
const TORCH_CUDA: &str = "https://download.pytorch.org/whl/cu126";
const TORCH_CPU: &str = "https://download.pytorch.org/whl/cpu";
const WORKER: &str = include_str!("../engine/laya_worker.py");
const REQS: &str = include_str!("../engine/requirements.txt");
const IDLE_STOP: Duration = Duration::from_secs(8 * 60);

static INSTALLING: AtomicBool = AtomicBool::new(false);

struct Worker {
    child: Child,
    last_used: Instant,
}

static WORKER_PROC: Mutex<Option<Worker>> = Mutex::new(None);

fn root() -> PathBuf {
    data_dir()
}

fn python() -> PathBuf {
    root().join("py").join("Scripts").join("python.exe")
}

fn ready_marker() -> PathBuf {
    root().join("py").join(".handdive-ready")
}

pub fn installed() -> bool {
    ready_marker().exists() && python().exists()
}

pub fn installing() -> bool {
    INSTALLING.load(Ordering::Relaxed)
}

pub fn running() -> bool {
    WORKER_PROC.lock().unwrap().is_some()
}

fn quiet(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd.env("UV_PYTHON_INSTALL_DIR", root().join("uv").join("python"))
        .env("UV_CACHE_DIR", root().join("uv").join("cache"))
        .env("HF_HOME", root().join("hf"))
        .env("PYTHONIOENCODING", "utf-8")
}

fn run(cmd: &mut Command, what: &str) -> Result<(), String> {
    let out = quiet(cmd)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("{what}: {e}"))?;
    if out.status.success() {
        return Ok(());
    }
    let err = String::from_utf8_lossy(&out.stderr);
    let tail: Vec<&str> = err.lines().rev().take(4).collect();
    Err(format!(
        "{what} failed: {}",
        tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
    ))
}

fn write_worker() -> Result<PathBuf, String> {
    let dir = root().join("engine");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let p = dir.join("laya_worker.py");
    if std::fs::read_to_string(&p).ok().as_deref() != Some(WORKER) {
        std::fs::write(&p, WORKER).map_err(|e| e.to_string())?;
    }
    Ok(p)
}

/// Install everything laya needs. `say` gets one line per step.
/// Safe to call again: finished steps are skipped.
pub fn install(say: &dyn Fn(String)) -> Result<(), String> {
    if INSTALLING.swap(true, Ordering::SeqCst) {
        return Err("already installing".into());
    }
    let r = install_inner(say);
    INSTALLING.store(false, Ordering::SeqCst);
    r
}

fn install_inner(say: &dyn Fn(String)) -> Result<(), String> {
    if installed() {
        return Ok(());
    }
    let d = root();
    let uv_dir = d.join("uv");
    let uv = uv_dir.join("uv.exe");
    std::fs::create_dir_all(&uv_dir).map_err(|e| e.to_string())?;
    if !uv.exists() {
        say("laya setup 1/4: fetching uv (Python installer, 20 MB)".into());
        let zip = uv_dir.join("uv.zip");
        crate::setup::download(UV, &zip)?;
        crate::setup::unzip(&zip, &uv_dir, &[])?;
        let _ = std::fs::remove_file(&zip);
        if !uv.exists() {
            return Err("uv.exe missing after unzip".into());
        }
    }
    let venv = d.join("py");
    if !python().exists() {
        say("laya setup 2/4: private Python 3.12".into());
        run(
            Command::new(&uv)
                .args(["venv", "--python", "3.12"])
                .arg(&venv),
            "uv venv",
        )?;
    }
    let gpu = crate::setup::has_nvidia();
    say(format!(
        "laya setup 3/4: PyTorch ({}) + laya packages, a few minutes",
        if gpu { "CUDA, ~2.5 GB" } else { "CPU, ~200 MB" }
    ));
    run(
        Command::new(&uv)
            .args(["pip", "install", "--python"])
            .arg(python())
            .args([
                "torch",
                "--index-url",
                if gpu { TORCH_CUDA } else { TORCH_CPU },
            ]),
        "install torch",
    )?;
    let reqs = d.join("engine").join("requirements.txt");
    write_worker()?;
    std::fs::write(&reqs, REQS).map_err(|e| e.to_string())?;
    run(
        Command::new(&uv)
            .args(["pip", "install", "--python"])
            .arg(python())
            .arg("-r")
            .arg(&reqs),
        "install laya packages",
    )?;
    say("laya setup 4/4: laya-browser + laya-cua weights (~1.5 GB)".into());
    run(
        Command::new(python())
            .arg(write_worker()?)
            .arg("--download"),
        "download laya models",
    )?;
    std::fs::write(ready_marker(), "ok").map_err(|e| e.to_string())?;
    say("laya is ready (laya-browser + laya-cua on your GPU)".into());
    Ok(())
}

fn http() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(3)))
        .http_status_as_error(false)
        .build()
        .new_agent()
}

fn healthy() -> bool {
    http()
        .get(&format!("http://127.0.0.1:{PORT}/health"))
        .call()
        .is_ok_and(|r| r.status().is_success())
}

/// Start the worker if needed and wait until it serves.
pub fn ensure() -> Result<(), String> {
    if !installed() {
        return Err("laya is not installed yet".into());
    }
    {
        let mut g = WORKER_PROC.lock().unwrap();
        if let Some(w) = g.as_mut() {
            if w.child.try_wait().ok().flatten().is_none() {
                w.last_used = Instant::now();
                drop(g);
                return wait_ready(Instant::now(), Duration::from_secs(90));
            }
            *g = None;
        }
        if healthy() {
            return Ok(()); // a worker someone started by hand
        }
        let script = write_worker()?;
        let mut cmd = Command::new(python());
        cmd.arg(&script)
            .args(["--port", &PORT.to_string()])
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let child = quiet(&mut cmd).spawn().map_err(|e| e.to_string())?;
        crate::brain::tie_to_us(&child);
        *g = Some(Worker {
            child,
            last_used: Instant::now(),
        });
    }
    wait_ready(Instant::now(), Duration::from_secs(90))
}

fn wait_ready(t0: Instant, limit: Duration) -> Result<(), String> {
    while t0.elapsed() < limit {
        if healthy() {
            return Ok(());
        }
        let dead = WORKER_PROC
            .lock()
            .unwrap()
            .as_mut()
            .is_none_or(|w| w.child.try_wait().ok().flatten().is_some());
        if dead {
            stop();
            return Err("the laya worker exited while loading".into());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    stop();
    Err("laya did not start in time".into())
}

pub fn stop() {
    if let Some(mut w) = WORKER_PROC.lock().unwrap().take() {
        let _ = w.child.kill();
        let _ = w.child.wait();
    }
}

pub fn reap_idle() {
    let idle = WORKER_PROC
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|w| w.last_used.elapsed() > IDLE_STOP);
    if idle {
        stop();
    }
}

fn post(path: &str, body: Value) -> Option<Value> {
    if let Some(w) = WORKER_PROC.lock().unwrap().as_mut() {
        w.last_used = Instant::now();
    }
    let _gpu = crate::brain::GPU.acquire();
    let mut r = http()
        .post(&format!("http://127.0.0.1:{PORT}{path}"))
        .header("Content-Type", "application/json")
        .send(body.to_string())
        .ok()?;
    let v: Value = serde_json::from_str(&r.body_mut().read_to_string().ok()?).ok()?;
    v.get("error").is_none().then_some(v)
}

/// laya-browser: next operation and target on a page.
pub fn decide(page: &Value, goal: &str, history: &[Value]) -> Option<Value> {
    post(
        "/decide",
        json!({ "page": page, "goal": goal, "history": history }),
    )
}

/// laya-cua's verdict on the next step.
#[derive(Debug, Clone, Default)]
pub struct Route {
    pub action_type: String,
    pub task_done: f64,
    pub ms: f64,
}

pub fn route(task: &str, screen: &str, history: &[String]) -> Option<Route> {
    let v = post(
        "/route",
        json!({ "task": task, "screen": screen, "history": history }),
    )?;
    Some(Route {
        action_type: v["action_type"].as_str()?.to_string(),
        task_done: v["task_done"].as_f64().unwrap_or(0.0),
        ms: v["latency_ms"].as_f64().unwrap_or(0.0),
    })
}
