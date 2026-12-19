//! How the agent shares the screen with you:
//!
//! * **Do it / Show me**: act, or only point (ring + caption + voice) so you
//!   learn the workflow and click yourself.
//! * **Speed profiles**: SAFE glides the cursor visibly to its target
//!   (`cursor_glide_ms`), FAST snaps (best for exact UI Automation clicks).
//! * **Human always wins**: if you move the mouse while the agent glides, it
//!   stops, yields for 1.5 s and the reticle turns amber.
//! * **Audit log** (opt-in, off by default, metadata only): held, cancelled,
//!   blocked and failed actions, to debug bad plans.

use std::collections::VecDeque;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    DoIt,
    ShowMe,
}

static MODE: AtomicU8 = AtomicU8::new(0);
static FAST: AtomicBool = AtomicBool::new(false);
static AUDIT_ON: AtomicBool = AtomicBool::new(false);
static YIELD_UNTIL_MS: AtomicU64 = AtomicU64::new(0);
static AUDIT: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());
/// What the agent is about to do, shown on its reticle ("CLICK \u{b7} laya 82%").
static INTENT: Mutex<String> = Mutex::new(String::new());

pub fn set_intent(s: impl Into<String>) {
    *INTENT.lock().unwrap() = s.into();
}

pub fn intent() -> String {
    INTENT.lock().unwrap().clone()
}

pub fn mode() -> Mode {
    if MODE.load(Ordering::Relaxed) == 1 {
        Mode::ShowMe
    } else {
        Mode::DoIt
    }
}

pub fn set_mode(m: Mode) {
    MODE.store(matches!(m, Mode::ShowMe) as u8, Ordering::Relaxed);
}

pub fn fast() -> bool {
    FAST.load(Ordering::Relaxed)
}

pub fn set_fast(on: bool) {
    FAST.store(on, Ordering::Relaxed);
}

/// Cursor glide time for agent moves (SAFE 420 ms, FAST 0).
pub fn cursor_glide_ms() -> u64 {
    if fast() { 0 } else { 420 }
}

/// You took over: the agent yields for 1.5 s.
pub fn human_took_over() {
    YIELD_UNTIL_MS.store(crate::platform::now_ms() + 1500, Ordering::Relaxed);
    crate::overlay::amber(true);
    audit(
        "takeover",
        "you moved the mouse while the agent was moving it",
    );
    std::thread::spawn(|| {
        std::thread::sleep(std::time::Duration::from_millis(1600));
        crate::overlay::amber(false);
    });
}

pub fn yielding() -> bool {
    crate::platform::now_ms() < YIELD_UNTIL_MS.load(Ordering::Relaxed)
}

pub fn set_audit(on: bool) {
    AUDIT_ON.store(on, Ordering::Relaxed);
}

pub fn audit_on() -> bool {
    AUDIT_ON.load(Ordering::Relaxed)
}

pub fn audit_count() -> usize {
    AUDIT.lock().unwrap().len()
}

/// Record a held / cancelled / blocked / failed action (only when the log is on).
pub fn audit(kind: &str, detail: &str) {
    if !audit_on() {
        return;
    }
    let line = format!(
        "{}\t{kind}\t{}",
        crate::platform::now_ms(),
        detail.replace(['\n', '\t'], " ")
    );
    {
        let mut q = AUDIT.lock().unwrap();
        if q.len() >= 200 {
            q.pop_front();
        }
        q.push_back(line.clone());
    }
    let p = crate::hands::data_dir().join("audit.log");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(p)
    {
        let _ = writeln!(f, "{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audit_is_off_by_default_and_bounded() {
        assert!(!audit_on());
        audit("x", "y");
        assert_eq!(audit_count(), 0);
        assert_eq!(cursor_glide_ms(), 420);
        set_fast(true);
        assert_eq!(cursor_glide_ms(), 0);
        set_fast(false);
    }
}
