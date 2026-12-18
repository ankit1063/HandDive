//! Voice replies: Windows' built-in speech synthesizer (SAPI), so answers are
//! spoken with no extra download and no GPU. One thread owns the COM voice;
//! a new line interrupts the old one, and `speaking()` drives the avatar's mouth.

use crossbeam_channel::{Sender, bounded};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static SPEAKING: AtomicBool = AtomicBool::new(false);
static MUTED: AtomicBool = AtomicBool::new(false);

fn tx() -> &'static Sender<String> {
    static TX: OnceLock<Sender<String>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = bounded::<String>(8);
        std::thread::Builder::new()
            .name("speech".into())
            .spawn(move || imp::run(rx))
            .expect("spawn speech");
        tx
    })
}

/// Say `text` out loud, cutting off whatever is being said now.
pub fn say(text: impl Into<String>) {
    let t: String = text.into();
    if MUTED.load(Ordering::Relaxed) || t.trim().is_empty() {
        return;
    }
    let _ = tx().try_send(clean(&t));
}

/// Stop talking now.
pub fn hush() {
    let _ = tx().try_send(String::new());
}

pub fn speaking() -> bool {
    SPEAKING.load(Ordering::Relaxed)
}

pub fn set_muted(m: bool) {
    MUTED.store(m, Ordering::Relaxed);
    if m {
        hush();
    }
}

pub fn muted() -> bool {
    MUTED.load(Ordering::Relaxed)
}

/// Strip markdown and symbols a voice would read out literally.
fn clean(t: &str) -> String {
    let s: String = t
        .chars()
        .filter(|c| !matches!(c, '*' | '#' | '`' | '_' | '\u{201c}' | '\u{201d}'))
        .collect();
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(600)
        .collect()
}

#[cfg(windows)]
mod imp {
    use super::SPEAKING;
    use crossbeam_channel::{Receiver, RecvTimeoutError};
    use std::sync::atomic::Ordering;
    use std::time::Duration;
    use windows::Win32::Media::Speech::{
        ISpVoice, SPF_ASYNC, SPF_PURGEBEFORESPEAK, SPRS_IS_SPEAKING, SPVOICESTATUS, SpVoice,
    };
    use windows::Win32::System::Com::{
        CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
    };
    use windows::core::{HSTRING, PCWSTR};

    pub fn run(rx: Receiver<String>) {
        let voice: Option<ISpVoice> = unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            CoCreateInstance(&SpVoice, None, CLSCTX_ALL).ok()
        };
        let Some(voice) = voice else {
            eprintln!("handdive: no speech voice available");
            for _ in rx.iter() {}
            return;
        };
        unsafe {
            let _ = voice.SetRate(1);
        }
        let flags = (SPF_ASYNC.0 | SPF_PURGEBEFORESPEAK.0) as u32;
        loop {
            match rx.recv_timeout(Duration::from_millis(60)) {
                Ok(text) => unsafe {
                    let _ = if text.is_empty() {
                        voice.Speak(PCWSTR::null(), flags, None)
                    } else {
                        voice.Speak(&HSTRING::from(text), flags, None)
                    };
                },
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
            let mut st = SPVOICESTATUS::default();
            let on = unsafe { voice.GetStatus(&mut st, std::ptr::null_mut()) }.is_ok()
                && st.dwRunningState == SPRS_IS_SPEAKING.0 as u32;
            SPEAKING.store(on, Ordering::Relaxed);
        }
    }
}

#[cfg(not(windows))]
mod imp {
    pub fn run(rx: crossbeam_channel::Receiver<String>) {
        for _ in rx.iter() {}
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn cleans_markdown() {
        assert_eq!(
            super::clean("**Done.**  Opened `Chrome`"),
            "Done. Opened Chrome"
        );
    }
}
