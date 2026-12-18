//! Push-to-talk microphone capture. The input stream only exists while you
//! hold the fist, so the mic is released the rest of the time.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{Arc, Mutex};

pub struct Recording {
    _stream: cpal::Stream,
    samples: Arc<Mutex<Vec<f32>>>,
    rate: u32,
}

pub fn start() -> Result<Recording, String> {
    let dev = cpal::default_host()
        .default_input_device()
        .ok_or("no microphone found")?;
    let cfg = dev.default_input_config().map_err(|e| e.to_string())?;
    let rate = cfg.sample_rate();
    let channels = cfg.channels() as usize;
    let samples = Arc::new(Mutex::new(Vec::with_capacity(rate as usize * 10)));
    let sink = samples.clone();
    let err = |e| eprintln!("handdive: microphone: {e}");
    let push = move |mono: &mut dyn Iterator<Item = f32>| {
        if let Ok(mut s) = sink.lock() {
            if s.len() < rate as usize * 30 {
                s.extend(mono);
            }
        }
    };
    let stream =
        match cfg.sample_format() {
            cpal::SampleFormat::F32 => dev.build_input_stream(
                cfg.config(),
                move |d: &[f32], _: &_| {
                    push(
                        &mut d
                            .chunks(channels)
                            .map(|c| c.iter().sum::<f32>() / channels as f32),
                    )
                },
                err,
                None,
            ),
            cpal::SampleFormat::I16 => dev.build_input_stream(
                cfg.config(),
                move |d: &[i16], _: &_| {
                    push(&mut d.chunks(channels).map(|c| {
                        c.iter().map(|&v| v as f32 / 32768.0).sum::<f32>() / channels as f32
                    }))
                },
                err,
                None,
            ),
            other => return Err(format!("unsupported microphone format {other:?}")),
        }
        .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok(Recording {
        _stream: stream,
        samples,
        rate,
    })
}

impl Recording {
    /// Stop and return 16 kHz mono samples.
    pub fn finish(self) -> Vec<f32> {
        let s = std::mem::take(&mut *self.samples.lock().unwrap());
        resample(&s, self.rate, 16_000)
    }
}

pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let n = (x.len() as u64 * to as u64 / from as u64) as usize;
    let step = from as f64 / to as f64;
    (0..n)
        .map(|i| {
            let p = i as f64 * step;
            let j = p as usize;
            let f = (p - j as f64) as f32;
            let a = x[j.min(x.len() - 1)];
            let b = x[(j + 1).min(x.len() - 1)];
            a + (b - a) * f
        })
        .collect()
}

/// 16-bit PCM WAV bytes.
pub fn wav(samples: &[f32], rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

/// Read a 16 kHz mono 16-bit WAV (for tests and benchmarks).
pub fn read_wav(bytes: &[u8]) -> Option<Vec<f32>> {
    let data = bytes.windows(4).position(|w| w == b"data")?;
    Some(
        bytes[data + 8..]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_round_trip_and_resample() {
        let x: Vec<f32> = (0..480).map(|i| (i as f32 / 10.0).sin() * 0.5).collect();
        let y = resample(&x, 48_000, 16_000);
        assert_eq!(y.len(), 160);
        let back = read_wav(&wav(&y, 16_000)).unwrap();
        assert_eq!(back.len(), 160);
        assert!((back[10] - y[10]).abs() < 1e-3);
    }
}
