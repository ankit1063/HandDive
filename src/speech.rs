//! Voice replies: Windows' built-in speech synthesizer (SAPI), so answers are
//! spoken with no extra download and no GPU. One thread owns the COM voice;
//! a new line interrupts the old one, and `speaking()` drives the avatar's mouth.

use crossbeam_channel::{Sender, bounded};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static SPEAKING: AtomicBool = AtomicBool::new(false);
static MUTED: AtomicBool = AtomicBool::new(false);
/// While Ava handles a turn, replies are collected for her to speak instead.
static CAPTURE: std::sync::Mutex<Option<crossbeam_channel::Sender<String>>> =
    std::sync::Mutex::new(None);

/// When set, every spoken line goes here instead of the speakers (Ava says
/// it, lip-synced), so there is only ever one voice.
static ROUTE: std::sync::Mutex<Option<fn(String)>> = std::sync::Mutex::new(None);

pub fn set_route(r: Option<fn(String)>) {
    *ROUTE.lock().unwrap() = r;
}

/// Send what would be said to `tx` instead (Ava speaks it, lip-synced).
pub fn begin_capture(tx: crossbeam_channel::Sender<String>) {
    *CAPTURE.lock().unwrap() = Some(tx);
}

/// Back to the speakers; closes the channel.
pub fn end_capture() {
    CAPTURE.lock().unwrap().take();
}

/// Windows' voice rendered to mono samples at `rate` Hz (for Ava's lip-sync).
pub fn synthesize(text: &str, rate: u32) -> Option<Vec<f32>> {
    let (pcm, from) = imp::synthesize(&clean(text))?;
    Some(crate::voice::resample(&pcm, from, rate))
}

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
    if t.trim().is_empty() {
        return;
    }
    if let Some(c) = CAPTURE.lock().unwrap().as_ref() {
        let _ = c.send(clean(&t));
        return;
    }
    let route = *ROUTE.lock().unwrap();
    if let Some(r) = route {
        if !MUTED.load(Ordering::Relaxed) {
            r(clean(&t));
        }
        return;
    }
    if MUTED.load(Ordering::Relaxed) {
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

/// SAPI markup asking for a female voice (Ava's), falling back to any voice.
fn female_xml(text: &str) -> String {
    let esc = text
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    format!("<voice optional=\"Gender=Female\">{esc}</voice>")
}

/// PCM16 WAV (any channel count) -> mono f32 and its sample rate.
fn parse_wav(b: &[u8]) -> Option<(Vec<f32>, u32)> {
    if b.len() < 44 || &b[0..4] != b"RIFF" {
        return None;
    }
    let (mut i, mut ch, mut rate, mut bits) = (12usize, 1usize, 16_000u32, 16u16);
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let len = u32::from_le_bytes(b[i + 4..i + 8].try_into().ok()?) as usize;
        let body = b.get(i + 8..(i + 8 + len).min(b.len()))?;
        if id == b"fmt " && body.len() >= 16 {
            ch = u16::from_le_bytes([body[2], body[3]]).max(1) as usize;
            rate = u32::from_le_bytes(body[4..8].try_into().ok()?);
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            if bits != 16 {
                return None;
            }
            let pcm = body
                .chunks_exact(2 * ch)
                .map(|f| {
                    f.chunks_exact(2)
                        .map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0)
                        .sum::<f32>()
                        / ch as f32
                })
                .collect();
            return Some((pcm, rate));
        }
        i += 8 + len + (len & 1);
    }
    None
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

    /// WinRT SpeechSynthesizer -> 16-bit WAV -> mono f32.
    pub fn synthesize(text: &str) -> Option<(Vec<f32>, u32)> {
        use windows::Media::SpeechSynthesis::SpeechSynthesizer;
        use windows::Media::SpeechSynthesis::VoiceGender;
        use windows::Storage::Streams::DataReader;
        let synth = SpeechSynthesizer::new().ok()?;
        // Ava's voice: the first female voice installed, else the default.
        if let Ok(all) = SpeechSynthesizer::AllVoices() {
            if let Some(v) = all
                .into_iter()
                .find(|v| v.Gender().is_ok_and(|g| g == VoiceGender::Female))
            {
                let _ = synth.SetVoice(&v);
            }
        }
        let stream = synth
            .SynthesizeTextToStreamAsync(&HSTRING::from(text))
            .ok()?
            .join()
            .ok()?;
        let size = stream.Size().ok()? as u32;
        let reader = DataReader::CreateDataReader(&stream.GetInputStreamAt(0).ok()?).ok()?;
        reader.LoadAsync(size).ok()?.join().ok()?;
        let mut wav = vec![0u8; size as usize];
        reader.ReadBytes(&mut wav).ok()?;
        super::parse_wav(&wav)
    }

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
                        voice.Speak(&HSTRING::from(super::female_xml(&text)), flags | 8, None) // SPF_IS_XML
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
    pub fn synthesize(_: &str) -> Option<(Vec<f32>, u32)> {
        None
    }
    pub fn run(rx: crossbeam_channel::Receiver<String>) {
        for _ in rx.iter() {}
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn parses_wav() {
        let w = crate::voice::wav(&[0.0, 0.5, -0.5], 22_050);
        let (pcm, rate) = super::parse_wav(&w).unwrap();
        assert_eq!(rate, 22_050);
        assert_eq!(pcm.len(), 3);
        assert!((pcm[1] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn cleans_markdown() {
        assert_eq!(
            super::clean("**Done.**  Opened `Chrome`"),
            "Done. Opened Chrome"
        );
    }
}
