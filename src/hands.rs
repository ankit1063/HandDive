//! Native hand tracking: MediaPipe's palm detector + hand landmark model
//! (ONNX exports from opencv_zoo, Apache-2.0) on ONNX Runtime.
//!
//! Like MediaPipe, the palm detector only runs when no hand is being tracked;
//! while a hand is visible the next crop is predicted from the last landmarks,
//! so a tracked frame costs one 224x224 landmark pass.

use crate::gestures::{Hand, Pt};
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;
use std::time::Instant;

const PALM_IN: usize = 192;
const HAND_IN: usize = 224;

pub struct Frame<'a> {
    pub rgb: &'a [u8],
    pub w: usize,
    pub h: usize,
}

#[derive(Debug, Clone, Copy)]
struct Roi {
    cx: f32,
    cy: f32,
    size: f32,
    /// Radians; rotates the crop so the hand points up.
    angle: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Timing {
    pub palm_ms: f32,
    pub landmark_ms: f32,
    pub detected: bool,
}

pub struct Tracker {
    palm: Session,
    landmark: Session,
    anchors: Vec<[f32; 2]>,
    roi: Option<Roi>,
    searched: u64,
    palm_buf: Vec<f32>,
    hand_buf: Vec<f32>,
    pub device: &'static str,
}

fn anchors() -> Vec<[f32; 2]> {
    // SSD anchors for the 192x192 palm model: 24x24 grid x2, 12x12 grid x6.
    let mut a = Vec::with_capacity(2016);
    for (grid, n) in [(24, 2), (12, 6)] {
        for y in 0..grid {
            for x in 0..grid {
                for _ in 0..n {
                    a.push([
                        (x as f32 + 0.5) / grid as f32,
                        (y as f32 + 0.5) / grid as f32,
                    ]);
                }
            }
        }
    }
    a
}

/// Where HandDive keeps downloaded runtimes and models.
pub fn data_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(
        std::env::var("LOCALAPPDATA")
            .or_else(|_| std::env::var("HOME"))
            .unwrap_or_else(|_| ".".into()),
    )
    .join("HandDive")
}

/// ONNX Runtime (DirectML build) is loaded at runtime from `<data>/ort`, so the
/// executable stays small and links with any MSVC toolset.
fn env() -> Result<&'static ort::environment::Environment, String> {
    static ENV: std::sync::OnceLock<Result<ort::environment::Environment, String>> =
        std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        let dir = data_dir().join("ort");
        #[cfg(windows)]
        {
            // DirectML.dll sits next to onnxruntime.dll; let the loader find it.
            let wide: Vec<u16> = dir
                .as_os_str()
                .to_string_lossy()
                .encode_utf16()
                .chain(Some(0))
                .collect();
            unsafe {
                let _ = windows::Win32::System::LibraryLoader::SetDllDirectoryW(
                    windows::core::PCWSTR(wide.as_ptr()),
                );
            }
        }
        let lib = dir.join(if cfg!(windows) {
            "onnxruntime.dll"
        } else {
            "libonnxruntime.so"
        });
        ort::init_from(&lib)
            .map_err(|e| format!("{}: {e}", lib.display()))?
            .with_name("handdive")
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|e| e.clone())
}

pub fn session(path: &Path, gpu: bool) -> Result<Session, String> {
    let mut b = Session::builder(env()?).map_err(|e| e.to_string())?;
    // Two threads, and no busy-spinning between frames: idle threads sleep.
    b = b.with_intra_threads(2).map_err(|e| e.to_string())?;
    b = b.with_intra_op_spinning(false).map_err(|e| e.to_string())?;
    b = b.with_inter_op_spinning(false).map_err(|e| e.to_string())?;
    if gpu {
        b = b
            .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])
            .map_err(|e| e.to_string())?;
    }
    b.commit_from_file(path)
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Bilinear sample of an RGB frame at (x, y), black outside.
#[inline]
fn sample(f: &Frame, x: f32, y: f32, out: &mut [f32]) {
    if x < 0.0 || y < 0.0 || x > (f.w - 1) as f32 || y > (f.h - 1) as f32 {
        out.fill(0.0);
        return;
    }
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(f.w - 1), (y0 + 1).min(f.h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let px = |xx: usize, yy: usize, c: usize| f.rgb[(yy * f.w + xx) * 3 + c] as f32;
    for (c, o) in out.iter_mut().enumerate() {
        let top = px(x0, y0, c) * (1.0 - fx) + px(x1, y0, c) * fx;
        let bot = px(x0, y1, c) * (1.0 - fx) + px(x1, y1, c) * fx;
        *o = (top * (1.0 - fy) + bot * fy) / 255.0;
    }
}

/// Fill `buf` (n*n*3, NHWC, 0..1) with the rotated square `roi` of the frame.
fn crop(f: &Frame, roi: Roi, n: usize, buf: &mut [f32]) {
    let (s, c) = roi.angle.sin_cos();
    for v in 0..n {
        let ly = ((v as f32 + 0.5) / n as f32 - 0.5) * roi.size;
        for u in 0..n {
            let lx = ((u as f32 + 0.5) / n as f32 - 0.5) * roi.size;
            let x = roi.cx + c * lx - s * ly;
            let y = roi.cy + s * lx + c * ly;
            let i = (v * n + u) * 3;
            sample(f, x, y, &mut buf[i..i + 3]);
        }
    }
}

/// Rotation that makes the wrist -> middle-knuckle vector point straight up.
fn upright(wrist: (f32, f32), middle: (f32, f32)) -> f32 {
    let a = std::f32::consts::FRAC_PI_2 + (middle.1 - wrist.1).atan2(middle.0 - wrist.0);
    // normalize to (-pi, pi]
    a - std::f32::consts::TAU * ((a + std::f32::consts::PI) / std::f32::consts::TAU).floor()
}

impl Tracker {
    /// `gpu`: run on DirectML (any DX12 GPU). Falls back to CPU if that fails.
    pub fn new(dir: &Path, gpu: bool) -> Result<Self, String> {
        let p = dir.join("palm_detection_mediapipe_2023feb.onnx");
        let l = dir.join("handpose_estimation_mediapipe_2023feb.onnx");
        let (palm, landmark, device) = match (gpu, session(&p, true), session(&l, true)) {
            (true, Ok(a), Ok(b)) => (a, b, "DirectML GPU"),
            _ => (session(&p, false)?, session(&l, false)?, "CPU"),
        };
        Ok(Self {
            palm,
            landmark,
            anchors: anchors(),
            roi: None,
            searched: 0,
            palm_buf: vec![0.0; PALM_IN * PALM_IN * 3],
            hand_buf: vec![0.0; HAND_IN * HAND_IN * 3],
            device,
        })
    }

    /// Palm detector alone (for benchmarks): returns its time in ms.
    pub fn detect_only(&mut self, f: &Frame) -> Result<(bool, f32), String> {
        let t0 = Instant::now();
        let r = self.detect(f)?;
        Ok((r.is_some(), t0.elapsed().as_secs_f32() * 1000.0))
    }

    pub fn tracking(&self) -> bool {
        self.roi.is_some()
    }

    /// Detect the most confident palm and turn it into a hand crop.
    fn detect(&mut self, f: &Frame) -> Result<Option<Roi>, String> {
        // Letterbox the frame into a square of side S, then sample to 192x192.
        let side = f.w.max(f.h) as f32;
        let (padx, pady) = ((side - f.w as f32) / 2.0, (side - f.h as f32) / 2.0);
        let letter = Roi {
            cx: side / 2.0 - padx,
            cy: side / 2.0 - pady,
            size: side,
            angle: 0.0,
        };
        crop(f, letter, PALM_IN, &mut self.palm_buf);
        let input = Tensor::from_array(([1usize, PALM_IN, PALM_IN, 3], self.palm_buf.clone()))
            .map_err(|e| e.to_string())?;
        let out = self
            .palm
            .run(ort::inputs!["input_1" => input])
            .map_err(|e| e.to_string())?;
        let (_, boxes) = out["Identity"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (_, scores) = out["Identity_1"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (best, score) = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, s)| (i, sigmoid(*s)))
            .ok_or("palm model returned nothing")?;
        if score < 0.5 {
            return Ok(None);
        }
        let r = &boxes[best * 18..best * 18 + 18];
        let a = self.anchors[best];
        let to_px = |nx: f32, ny: f32| (nx * side - padx, ny * side - pady);
        let (cx, cy) = to_px(r[0] / PALM_IN as f32 + a[0], r[1] / PALM_IN as f32 + a[1]);
        let (bw, bh) = (r[2] / PALM_IN as f32 * side, r[3] / PALM_IN as f32 * side);
        let kp = |k: usize| {
            to_px(
                r[4 + 2 * k] / PALM_IN as f32 + a[0],
                r[5 + 2 * k] / PALM_IN as f32 + a[1],
            )
        };
        let angle = upright(kp(0), kp(2));
        // MediaPipe's palm -> hand rect: shift half a box toward the fingers, enlarge 2.6x.
        let size = bw.max(bh) * 2.6;
        let (s, c) = angle.sin_cos();
        let (sx, sy) = (0.0, -0.5 * bh);
        Ok(Some(Roi {
            cx: cx + c * sx - s * sy,
            cy: cy + s * sx + c * sy,
            size,
            angle,
        }))
    }

    /// Run landmarks in `roi`; returns the hand in pixel coords and its confidence.
    fn landmarks(&mut self, f: &Frame, roi: Roi) -> Result<(Vec<(f32, f32)>, f32), String> {
        crop(f, roi, HAND_IN, &mut self.hand_buf);
        let input = Tensor::from_array(([1usize, HAND_IN, HAND_IN, 3], self.hand_buf.clone()))
            .map_err(|e| e.to_string())?;
        let out = self
            .landmark
            .run(ort::inputs!["input_1" => input])
            .map_err(|e| e.to_string())?;
        let (_, lm) = out["Identity"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (_, conf) = out["Identity_1"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (s, c) = roi.angle.sin_cos();
        let pts = (0..21)
            .map(|k| {
                let lx = (lm[k * 3] / HAND_IN as f32 - 0.5) * roi.size;
                let ly = (lm[k * 3 + 1] / HAND_IN as f32 - 0.5) * roi.size;
                (roi.cx + c * lx - s * ly, roi.cy + s * lx + c * ly)
            })
            .collect();
        Ok((pts, conf[0]))
    }

    /// Next crop from this frame's landmarks (MediaPipe: palm points, 2x, shift -0.1).
    fn roi_from(pts: &[(f32, f32)]) -> Roi {
        let angle = upright(pts[0], pts[9]);
        let (s, c) = angle.sin_cos();
        let ids = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18];
        // Bounding box in the hand's upright frame.
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for &i in &ids {
            let (x, y) = pts[i];
            let (rx, ry) = (c * x + s * y, -s * x + c * y);
            x0 = x0.min(rx);
            x1 = x1.max(rx);
            y0 = y0.min(ry);
            y1 = y1.max(ry);
        }
        let (w, h) = (x1 - x0, y1 - y0);
        let (rcx, rcy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0 - 0.1 * h);
        Roi {
            cx: c * rcx - s * rcy,
            cy: s * rcx + c * rcy,
            size: w.max(h) * 2.0,
            angle,
        }
    }

    /// Process one frame. Returns normalized landmarks when a hand is visible.
    pub fn step(&mut self, f: &Frame) -> Result<(Option<Hand>, Timing), String> {
        let mut t = Timing::default();
        let roi = match self.roi {
            Some(r) => r,
            None => {
                // No hand yet: look for one on every third frame (10 Hz at 30 fps).
                self.searched += 1;
                if self.searched % 3 != 1 {
                    return Ok((None, t));
                }
                let t0 = Instant::now();
                let r = self.detect(f)?;
                t.palm_ms = t0.elapsed().as_secs_f32() * 1000.0;
                t.detected = true;
                match r {
                    Some(r) => r,
                    None => return Ok((None, t)),
                }
            }
        };
        let t0 = Instant::now();
        let (pts, conf) = self.landmarks(f, roi)?;
        t.landmark_ms = t0.elapsed().as_secs_f32() * 1000.0;
        if conf < 0.8 {
            self.roi = None;
            return Ok((None, t));
        }
        self.roi = Some(Self::roi_from(&pts));
        let mut hand = [Pt::default(); 21];
        for (k, (x, y)) in pts.iter().enumerate() {
            hand[k] = Pt {
                x: x / f.w as f32,
                y: y / f.h as f32,
            };
        }
        Ok((Some(hand), t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_grid_matches_the_model() {
        let a = anchors();
        assert_eq!(a.len(), 2016);
        assert!((a[0][0] - 0.020_833_33).abs() < 1e-6);
    }

    #[test]
    fn upright_angles() {
        // Middle knuckle straight above the wrist: no rotation.
        assert!(upright((0.0, 0.0), (0.0, -1.0)).abs() < 1e-6);
        // Pointing right: rotate by +90 degrees.
        assert!((upright((0.0, 0.0), (1.0, 0.0)) - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
    }
}
