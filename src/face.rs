//! Where your face is in the camera, so Ava can look at you. YuNet
//! (opencv_zoo, 230 KB ONNX) on a letterboxed copy of the frame, a few times a
//! second, only while Ava is shown and the camera is on.

use crate::hands::{self, Frame};
use ort::session::Session;
use ort::value::Tensor;

pub const MODEL: &str = "face_detection_yunet_2023mar.onnx";
/// The model's input is fixed at 640x640; the frame is letterboxed into it.
const W: usize = 640;
const H: usize = 640;

pub struct Face {
    /// Centre of the face, 0..1 of the mirrored (selfie) frame.
    pub x: f32,
    pub y: f32,
    pub score: f32,
}

pub struct Detector {
    s: Session,
    buf: Vec<f32>,
}

impl Detector {
    pub fn new() -> Result<Self, String> {
        let p = hands::data_dir().join("models").join(MODEL);
        if !p.exists() {
            crate::setup::download(
                &format!(
                    "https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/{MODEL}"
                ),
                &p,
            )?;
        }
        Ok(Self {
            s: hands::session(&p, false)?,
            buf: vec![0.0; 3 * W * H],
        })
    }

    pub fn find(&mut self, f: &Frame) -> Result<Option<Face>, String> {
        // NCHW, BGR, 0..255: the frame scaled to fit, top-left, black padding.
        let scale = W as f32 / f.w.max(f.h) as f32;
        let (sw, sh) = (
            ((f.w as f32 * scale) as usize).min(W),
            ((f.h as f32 * scale) as usize).min(H),
        );
        self.buf.fill(0.0);
        for y in 0..sh {
            let sy = (y as f32 / scale) as usize;
            for x in 0..sw {
                let sx = (x as f32 / scale) as usize;
                let p = (sy.min(f.h - 1) * f.w + sx.min(f.w - 1)) * 3;
                let o = y * W + x;
                self.buf[o] = f.rgb[p + 2] as f32;
                self.buf[W * H + o] = f.rgb[p + 1] as f32;
                self.buf[2 * W * H + o] = f.rgb[p] as f32;
            }
        }
        let input =
            Tensor::from_array(([1usize, 3, H, W], self.buf.clone())).map_err(|e| e.to_string())?;
        let out = self
            .s
            .run(ort::inputs!["input" => input])
            .map_err(|e| e.to_string())?;
        let mut best: Option<Face> = None;
        for stride in [8usize, 16, 32] {
            let get = |n: &str| -> Result<Vec<f32>, String> {
                let (_, v) = out[format!("{n}_{stride}").as_str()]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                Ok(v.to_vec())
            };
            let (cls, obj, bbox) = (get("cls")?, get("obj")?, get("bbox")?);
            let cols = W / stride;
            for i in 0..cls.len() {
                let score = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
                if score < 0.6 || best.as_ref().is_some_and(|b| b.score >= score) {
                    continue;
                }
                let (r, c) = ((i / cols) as f32, (i % cols) as f32);
                let cx = (c + bbox[i * 4]) * stride as f32 / sw as f32;
                let cy = (r + bbox[i * 4 + 1]) * stride as f32 / sh as f32;
                best = Some(Face {
                    x: 1.0 - cx, // mirror: you see yourself as in a mirror
                    y: cy,
                    score,
                });
            }
        }
        Ok(best)
    }
}
