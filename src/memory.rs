//! Long-term memory for Ava and HandDive, in PostgreSQL.
//!
//! HandDive runs its own container, `handdive-postgres` (postgres:16-alpine,
//! bound to 127.0.0.1:5434, data in the `handdive-pgdata` volume), starting it
//! with Docker when the app needs it. One store, shared by everything that
//! talks to you, so Ava and the fist have one memory:
//!
//! * `messages`: what you said and what was answered, from voice, Ava or typing.
//! * `actions`: every step tried, and whether it worked.
//! * `lessons`: what went wrong on a task, given to the brain the next time a
//!   similar task comes up, so the same mistake is not repeated.
//!
//! If Docker is not available, HandDive keeps working with in-memory context.

use postgres::{Client, NoTls};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const CONTAINER: &str = "handdive-postgres";
const PORT: u16 = 5434;
const IMAGE: &str = "postgres:16-alpine";

static CLIENT: Mutex<Option<Client>> = Mutex::new(None);
static STARTING: AtomicBool = AtomicBool::new(false);
static FAILED: AtomicBool = AtomicBool::new(false);

fn docker(args: &[&str]) -> Result<String, String> {
    let mut c = std::process::Command::new("docker");
    c.args(args);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    let out = c.output().map_err(|e| format!("docker: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        Err(String::from_utf8_lossy(&out.stderr)
            .trim()
            .chars()
            .take(200)
            .collect())
    }
}

/// The container's password: made once, kept in %LOCALAPPDATA%\HandDive.
fn password() -> String {
    let p = crate::hands::data_dir().join("memory.key");
    if let Ok(k) = std::fs::read_to_string(&p) {
        if k.trim().len() >= 16 {
            return k.trim().to_string();
        }
    }
    let mut seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(7) as u64
        ^ std::process::id() as u64;
    let k: String = (0..24)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            b"abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"[(seed % 56) as usize]
                as char
        })
        .collect();
    let _ = std::fs::create_dir_all(crate::hands::data_dir());
    let _ = std::fs::write(&p, &k);
    k
}

fn url() -> String {
    format!(
        "host=127.0.0.1 port={PORT} user=postgres password={} dbname=handdive connect_timeout=3",
        password()
    )
}

/// Make sure Docker is up and the container runs (starting Docker Desktop if needed).
fn ensure_container() -> Result<(), String> {
    if docker(&["info", "--format", "{{.ServerVersion}}"]).is_err() {
        let exe = std::path::Path::new(r"C:\Program Files\Docker\Docker\Docker Desktop.exe");
        if !exe.exists() {
            return Err("Docker is not installed".into());
        }
        let _ = std::process::Command::new(exe).spawn();
        let t0 = Instant::now();
        while docker(&["info", "--format", "{{.ServerVersion}}"]).is_err() {
            if t0.elapsed() > Duration::from_secs(120) {
                return Err("Docker did not start".into());
            }
            std::thread::sleep(Duration::from_secs(3));
        }
    }
    match docker(&["inspect", "-f", "{{.State.Running}}", CONTAINER]) {
        Ok(r) if r == "true" => Ok(()),
        Ok(_) => docker(&["start", CONTAINER]).map(|_| ()),
        Err(_) => docker(&[
            "run",
            "-d",
            "--name",
            CONTAINER,
            "--restart",
            "no",
            "-p",
            &format!("127.0.0.1:{PORT}:5432"),
            "-e",
            &format!("POSTGRES_PASSWORD={}", password()),
            "-e",
            "POSTGRES_DB=handdive",
            "-v",
            "handdive-pgdata:/var/lib/postgresql/data",
            IMAGE,
        ])
        .map(|_| ()),
    }
}

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS messages (
  id BIGSERIAL PRIMARY KEY, at TIMESTAMPTZ NOT NULL DEFAULT now(),
  source TEXT NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS actions (
  id BIGSERIAL PRIMARY KEY, at TIMESTAMPTZ NOT NULL DEFAULT now(),
  goal TEXT NOT NULL, action TEXT NOT NULL, ok BOOLEAN NOT NULL, detail TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS lessons (
  id BIGSERIAL PRIMARY KEY, at TIMESTAMPTZ NOT NULL DEFAULT now(),
  goal TEXT NOT NULL, lesson TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS messages_at ON messages (at DESC);
";

/// Connect in the background (Docker can take a while); calls before that
/// simply do nothing.
pub fn start() {
    if STARTING.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(|| {
        let r = (|| -> Result<Client, String> {
            ensure_container()?;
            let t0 = Instant::now();
            loop {
                match Client::connect(&url(), NoTls) {
                    Ok(mut c) => {
                        c.batch_execute(SCHEMA).map_err(|e| e.to_string())?;
                        return Ok(c);
                    }
                    Err(e) if t0.elapsed() > Duration::from_secs(40) => return Err(e.to_string()),
                    Err(_) => std::thread::sleep(Duration::from_secs(1)),
                }
            }
        })();
        match r {
            Ok(c) => *CLIENT.lock().unwrap() = Some(c),
            Err(e) => {
                FAILED.store(true, Ordering::SeqCst);
                eprintln!("handdive: memory: {e}");
            }
        }
    });
}

/// Stop the container when HandDive closes (its data stays in the volume).
pub fn stop() {
    if CLIENT.lock().unwrap().take().is_some() {
        let _ = docker(&["stop", "-t", "5", CONTAINER]);
    }
}

pub fn ready() -> bool {
    CLIENT.lock().unwrap().is_some()
}

pub fn failed() -> bool {
    FAILED.load(Ordering::SeqCst)
}

fn with<T>(f: impl FnOnce(&mut Client) -> Result<T, postgres::Error>) -> Option<T> {
    let mut g = CLIENT.lock().unwrap();
    let c = g.as_mut()?;
    match f(c) {
        Ok(v) => Some(v),
        Err(e) => {
            if c.is_closed() {
                *g = None;
                drop(g);
                STARTING.store(false, Ordering::SeqCst);
                start(); // reconnect in the background
            }
            eprintln!("handdive: memory: {e}");
            None
        }
    }
}

/// Remember a line of the conversation.
pub fn message(source: &str, role: &str, text: &str) {
    with(|c| {
        c.execute(
            "INSERT INTO messages (source, role, text) VALUES ($1, $2, $3)",
            &[&source, &role, &text],
        )
    });
}

/// Remember a step and whether it worked.
pub fn action(goal: &str, action: &str, ok: bool, detail: &str) {
    with(|c| {
        c.execute(
            "INSERT INTO actions (goal, action, ok, detail) VALUES ($1, $2, $3, $4)",
            &[&goal, &action, &ok, &detail],
        )
    });
}

/// Learn from a mistake on `goal`.
pub fn lesson(goal: &str, lesson: &str) {
    with(|c| {
        c.execute(
            "INSERT INTO lessons (goal, lesson) VALUES ($1, $2)",
            &[&goal, &lesson],
        )
    });
}

/// The last `n` lines of conversation, oldest first.
pub fn recent(n: i64) -> Option<Vec<String>> {
    with(|c| {
        let rows = c.query(
            "SELECT role, text FROM (SELECT at, role, text FROM messages ORDER BY at DESC LIMIT $1) t ORDER BY at",
            &[&n],
        )?;
        Ok(rows
            .iter()
            .map(|r| format!("{}: {}", r.get::<_, String>(0), r.get::<_, String>(1)))
            .collect())
    })
}

/// Lessons from earlier tasks that share words with this one.
pub fn lessons_for(goal: &str) -> Vec<String> {
    let words: Vec<String> = goal
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 3)
        .map(|w| format!("%{w}%"))
        .collect();
    if words.is_empty() {
        return vec![];
    }
    with(|c| {
        let rows = c.query(
            "SELECT lesson FROM lessons WHERE lower(goal) LIKE ANY($1) ORDER BY at DESC LIMIT 4",
            &[&words],
        )?;
        Ok(rows.iter().map(|r| r.get::<_, String>(0)).collect())
    })
    .unwrap_or_default()
}

/// How much is remembered, for the status line.
pub fn counts() -> Option<(i64, i64)> {
    with(|c| {
        let r = c.query_one(
            "SELECT (SELECT count(*) FROM messages), (SELECT count(*) FROM lessons)",
            &[],
        )?;
        Ok((r.get(0), r.get(1)))
    })
}
