//! Finger-snap ("chutki") detector. A snap is a short, sharp, high-pitched
//! click: a loud 10 ms block, mostly high-frequency energy, that dies away
//! within ~60 ms. Speech is lower-pitched and longer, so it does not trigger.
//! The microphone stream exists only while the Snap switch is on.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossbeam_channel::Sender;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Snap {
    Single,
    Double,
}

/// Pure detector over mono blocks of ~10 ms (testable without a microphone).
pub struct Detector {
    floor: f32,
    peak: Option<(f32, u32)>,
    refractory: u32,
    pending: Option<u32>,
    pub block_ms: u32,
}

impl Detector {
    pub fn new(block_ms: u32) -> Self {
        Self {
            floor: 1e-4,
            peak: None,
            refractory: 0,
            pending: None,
            block_ms,
        }
    }

    /// Feed one block; returns a snap once it is certain (a single snap is
    /// reported after a short wait in case a second one follows).
    pub fn block(&mut self, x: &[f32]) -> Option<Snap> {
        if x.len() < 2 {
            return None;
        }
        let e = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let hf = x.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum::<f32>() / (x.len() - 1) as f32;
        let wait_double = 450 / self.block_ms;
        let mut out = None;
        if let Some(age) = self.pending.as_mut() {
            *age += 1;
            if *age > wait_double {
                self.pending = None;
                out = Some(Snap::Single);
            }
        }
        self.refractory = self.refractory.saturating_sub(1);
        match self.peak.as_mut() {
            Some((pk, n)) => {
                *n += 1;
                if e < *pk * 0.12 {
                    // Died away fast: a snap, not a voice or a thud.
                    self.peak = None;
                    self.refractory = 200 / self.block_ms;
                    if self.pending.take().is_some() {
                        return Some(Snap::Double);
                    }
                    self.pending = Some(0);
                } else if *n > 70 / self.block_ms {
                    self.peak = None; // too long: speech, music, a knock
                    self.refractory = 150 / self.block_ms;
                }
            }
            None => {
                let loud = e > (self.floor * 30.0).max(0.004);
                let sharp = hf > e * 0.7;
                if loud && sharp && self.refractory == 0 {
                    self.peak = Some((e, 0));
                } else if !loud {
                    self.floor += 0.02 * (e - self.floor);
                }
            }
        }
        out
    }
}

pub struct Listener {
    _stream: cpal::Stream,
}

/// Open the default microphone and report snaps on `tx`.
pub fn listen(tx: Sender<Snap>) -> Result<Listener, String> {
    let dev = cpal::default_host()
        .default_input_device()
        .ok_or("no microphone found")?;
    let cfg = dev.default_input_config().map_err(|e| e.to_string())?;
    let rate = cfg.sample_rate();
    let ch = cfg.channels() as usize;
    let block = (rate as usize / 100).max(16);
    let mut det = Detector::new(10);
    let mut buf: Vec<f32> = Vec::with_capacity(block * 2);
    let mut push = move |mono: &mut dyn Iterator<Item = f32>| {
        for v in mono {
            buf.push(v);
            if buf.len() == block {
                if let Some(s) = det.block(&buf) {
                    let _ = tx.try_send(s);
                }
                buf.clear();
            }
        }
    };
    let err = |e| eprintln!("handdive: snap microphone: {e}");
    let stream = match cfg.sample_format() {
        cpal::SampleFormat::F32 => dev.build_input_stream(
            cfg.config(),
            move |d: &[f32], _: &_| {
                push(&mut d.chunks(ch).map(|c| c.iter().sum::<f32>() / ch as f32))
            },
            err,
            None,
        ),
        cpal::SampleFormat::I16 => dev.build_input_stream(
            cfg.config(),
            move |d: &[i16], _: &_| {
                push(
                    &mut d
                        .chunks(ch)
                        .map(|c| c.iter().map(|&v| v as f32 / 32768.0).sum::<f32>() / ch as f32),
                )
            },
            err,
            None,
        ),
        other => return Err(format!("unsupported microphone format {other:?}")),
    }
    .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok(Listener { _stream: stream })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u32, amp: f32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((*seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0 * amp
            })
            .collect()
    }

    fn run(det: &mut Detector, blocks: &[Vec<f32>]) -> Vec<Snap> {
        blocks.iter().filter_map(|b| det.block(b)).collect()
    }

    #[test]
    fn snap_single_and_double() {
        let mut s = 7;
        let quiet = || noise(&mut 1, 0.002, 160);
        let mut blocks: Vec<Vec<f32>> = (0..30).map(|_| quiet()).collect();
        blocks.push(noise(&mut s, 0.6, 160)); // the click
        blocks.extend((0..60).map(|_| quiet()));
        let mut d = Detector::new(10);
        assert_eq!(run(&mut d, &blocks), vec![Snap::Single]);

        let mut two: Vec<Vec<f32>> = (0..30).map(|_| quiet()).collect();
        two.push(noise(&mut s, 0.6, 160));
        two.extend((0..25).map(|_| quiet()));
        two.push(noise(&mut s, 0.6, 160));
        two.extend((0..60).map(|_| quiet()));
        let mut d = Detector::new(10);
        assert_eq!(run(&mut d, &two), vec![Snap::Double]);
    }

    #[test]
    fn speech_like_tone_is_ignored() {
        // A loud 200 Hz vowel for 400 ms: low-pitched and long.
        let mut blocks: Vec<Vec<f32>> = (0..30).map(|_| noise(&mut 1, 0.002, 160)).collect();
        for k in 0..40 {
            blocks.push(
                (0..160)
                    .map(|i| {
                        ((k * 160 + i) as f32 * 2.0 * std::f32::consts::PI * 200.0 / 16000.0).sin()
                            * 0.5
                    })
                    .collect(),
            );
        }
        blocks.extend((0..60).map(|_| noise(&mut 1, 0.002, 160)));
        let mut d = Detector::new(10);
        assert!(run(&mut d, &blocks).is_empty());
    }
}
