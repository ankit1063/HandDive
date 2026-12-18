//! Webcam capture on its own thread into a single-slot mailbox.
//!
//! The camera never queues: each new frame replaces the previous one, so if
//! inference is ever slower than the camera we drop frames instead of piling
//! up latency and memory.

use nokhwa::Camera;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct Image {
    pub rgb: Arc<Vec<u8>>,
    pub w: usize,
    pub h: usize,
    pub seq: u64,
    pub at: Instant,
}

/// Latest-frame slot shared between the camera thread and its readers.
#[derive(Default)]
pub struct Mailbox {
    slot: Mutex<Option<Image>>,
    cv: Condvar,
}

impl Mailbox {
    pub fn put(&self, img: Image) {
        *self.slot.lock().unwrap() = Some(img);
        self.cv.notify_all();
    }

    /// Wait for a frame newer than `after` (or time out).
    pub fn next(&self, after: u64, timeout: Duration) -> Option<Image> {
        let g = self.slot.lock().unwrap();
        let (g, _) = self
            .cv
            .wait_timeout_while(g, timeout, |s| s.as_ref().is_none_or(|i| i.seq <= after))
            .unwrap();
        g.as_ref().filter(|i| i.seq > after).cloned()
    }
}

pub struct CameraStats {
    pub fps: f32,
    pub format: String,
}

/// Open camera 0 at the cheapest format that still tracks well: about 640 px
/// wide at 30 fps or more, preferring formats that decode fast.
fn open() -> Result<Camera, String> {
    let any = RequestedFormat::new::<RgbFormat>(RequestedFormatType::None);
    let mut cam = Camera::new(CameraIndex::Index(0), any).map_err(|e| e.to_string())?;
    if let Ok(list) = cam.compatible_camera_formats() {
        let rank = |f: &CameraFormat| {
            let w = f.resolution().width() as i64;
            let fps_pen = if f.frame_rate() >= 30 { 0 } else { 10_000 };
            let fmt_pen = match f.format() {
                FrameFormat::YUYV | FrameFormat::NV12 => 0,
                FrameFormat::MJPEG => 50,
                _ => 500,
            };
            (w - 640).abs() + fps_pen + fmt_pen
        };
        if let Some(best) = list.iter().min_by_key(|f| rank(f)) {
            let _ = cam.set_camera_requset(RequestedFormat::new::<RgbFormat>(
                RequestedFormatType::Exact(*best),
            ));
        }
    }
    cam.open_stream().map_err(|e| e.to_string())?;
    Ok(cam)
}

/// Capture until `run` goes false. Opens the camera lazily and releases it
/// (light off, USB idle) whenever `run` is false.
pub fn spawn(mail: Arc<Mailbox>, run: Arc<AtomicBool>, stats: Arc<Mutex<Option<CameraStats>>>) {
    std::thread::Builder::new()
        .name("camera".into())
        .spawn(move || {
            let mut seq = 0u64;
            loop {
                while !run.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(100));
                }
                let mut cam = match open() {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("handdive: camera: {e}");
                        *stats.lock().unwrap() = Some(CameraStats {
                            fps: 0.0,
                            format: format!("error: {e}"),
                        });
                        std::thread::sleep(Duration::from_secs(2));
                        continue;
                    }
                };
                let fmt = cam.camera_format();
                let (w, h) = (
                    fmt.resolution().width() as usize,
                    fmt.resolution().height() as usize,
                );
                let mut window = Instant::now();
                let mut frames = 0;
                while run.load(Ordering::Relaxed) {
                    let Ok(buf) = cam.frame() else { continue };
                    let mut rgb = vec![0u8; w * h * 3];
                    if buf.decode_image_to_buffer::<RgbFormat>(&mut rgb).is_err() {
                        continue;
                    }
                    seq += 1;
                    mail.put(Image {
                        rgb: Arc::new(rgb),
                        w,
                        h,
                        seq,
                        at: Instant::now(),
                    });
                    frames += 1;
                    if window.elapsed() > Duration::from_secs(1) {
                        *stats.lock().unwrap() = Some(CameraStats {
                            fps: frames as f32 / window.elapsed().as_secs_f32(),
                            format: format!("{w}x{h} {:?} @{}", fmt.format(), fmt.frame_rate()),
                        });
                        window = Instant::now();
                        frames = 0;
                    }
                }
                let _ = cam.stop_stream();
            }
        })
        .expect("camera thread");
}
