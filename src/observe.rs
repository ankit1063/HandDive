//! Observation: a downscaled JPEG of the primary display plus the actionable
//! elements of the target window, read from the OS accessibility tree, and
//! (when that tree is thin) text lines read from the screenshot with the
//! on-device Windows OCR engine.
//! The element list lets the planner click "#12 Search" instead of guessing
//! pixels, and it is exactly the page shape laya-browser was trained on.

use image::codecs::jpeg::JpegEncoder;
use serde::Serialize;
use serde_json::{Value, json};
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct Element {
    pub id: usize,
    pub label: String,
    pub role: String,
    /// "click" or "fill" (laya-browser's action kinds).
    pub kind: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

pub struct Frame {
    pub jpeg: Vec<u8>,
    /// Full-resolution capture, kept for OCR.
    pub full: image::RgbaImage,
    /// Physical size of the captured display.
    pub width: u32,
    pub height: u32,
    pub capture_ms: f64,
    pub encode_ms: f64,
}

/// A tiny grey thumbnail (32x18) used to tell whether the screen changed.
pub fn fingerprint(img: &image::RgbaImage) -> Vec<u8> {
    let (w, h) = (img.width().max(1), img.height().max(1));
    let (gw, gh) = (32u32, 18u32);
    let mut out = Vec::with_capacity((gw * gh) as usize);
    for gy in 0..gh {
        for gx in 0..gw {
            let mut sum = 0u32;
            let mut n = 0u32;
            for k in 0..4 {
                for j in 0..4 {
                    let x = ((gx * 4 + j) * w / (gw * 4)).min(w - 1);
                    let y = ((gy * 4 + k) * h / (gh * 4)).min(h - 1);
                    let p = img.get_pixel(x, y).0;
                    sum += (p[0] as u32 * 3 + p[1] as u32 * 6 + p[2] as u32) / 10;
                    n += 1;
                }
            }
            out.push((sum / n) as u8);
        }
    }
    out
}

/// Fraction of thumbnail cells that changed noticeably (0..1).
pub fn changed(a: &[u8], b: &[u8]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 1.0;
    }
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.abs_diff(**y) > 10)
        .count() as f32
        / a.len() as f32
}

/// Capture the primary display and encode it as a JPEG at most `max_w` wide.
pub fn capture(max_w: u32, quality: u8) -> Result<Frame, String> {
    let t0 = Instant::now();
    let monitors = xcap::Monitor::all().map_err(|e| e.to_string())?;
    let mon = monitors
        .iter()
        .find(|m| m.is_primary().unwrap_or(false))
        .or(monitors.first())
        .ok_or("no display found")?;
    let img = mon.capture_image().map_err(|e| e.to_string())?;
    let capture_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let (w, h) = (img.width(), img.height());
    // Downscale first (fast box filter), then drop alpha on the small image.
    let small = if w > max_w {
        let nh = (h as f64 * max_w as f64 / w as f64).round() as u32;
        image::imageops::thumbnail(&img, max_w, nh)
    } else {
        img.clone()
    };
    let rgb = image::DynamicImage::ImageRgba8(small).to_rgb8();
    let mut jpeg = Vec::with_capacity(256 * 1024);
    JpegEncoder::new_with_quality(&mut jpeg, quality)
        .encode_image(&rgb)
        .map_err(|e| e.to_string())?;
    Ok(Frame {
        jpeg,
        full: img,
        width: w,
        height: h,
        capture_ms,
        encode_ms: t1.elapsed().as_secs_f64() * 1000.0,
    })
}

#[derive(Clone, Default)]
pub struct Tree {
    pub elements: Vec<Element>,
    /// Visible static text, for the planner's and laya's page text.
    pub text: String,
    pub visited: usize,
    pub ms: f64,
}

/// Walk the accessibility tree of `hwnd` within a time and node budget.
pub fn elements(hwnd: isize, budget_ms: u64, max_elements: usize) -> Tree {
    let t0 = Instant::now();
    let mut tree = imp::walk(hwnd, budget_ms, max_elements);
    tree.ms = t0.elapsed().as_secs_f64() * 1000.0;
    tree
}

/// Read text lines from a screenshot with the Windows OCR engine (offline,
/// ships with Windows 10+). Returns clickable "text" elements numbered from
/// `first_id`, in physical screen pixels.
pub fn ocr(
    img: &image::RgbaImage,
    first_id: usize,
    max: usize,
) -> Result<(Vec<Element>, f64), String> {
    let t0 = Instant::now();
    let els = imp::ocr(img, first_id, max)?;
    Ok((els, t0.elapsed().as_secs_f64() * 1000.0))
}

/// laya-browser's page format: {url, title, text, actions:[{id, kind, node, label, role}]}.
pub fn laya_page(title: &str, tree: &Tree) -> Value {
    let mut actions: Vec<Value> = tree
        .elements
        .iter()
        .map(|e| json!({ "id": format!("e{}", e.id), "kind": e.kind, "node": e.id, "label": e.label, "role": e.role }))
        .collect();
    actions.push(json!({ "id": "scroll_down", "kind": "scroll", "label": "Scroll down" }));
    actions.push(json!({ "id": "scroll_up", "kind": "scroll", "label": "Scroll up" }));
    actions.push(json!({ "id": "press_enter", "kind": "key", "label": "Press Enter" }));
    json!({ "url": format!("app://{}", title), "title": title, "text": tree.text, "actions": actions })
}

#[cfg(windows)]
mod imp {
    use super::{Element, Tree};
    use std::time::{Duration, Instant};
    use uiautomation::UIAutomation;
    use uiautomation::types::{ControlType, Handle};
    use windows::Win32::Foundation::HWND;

    fn role(ct: ControlType) -> Option<(&'static str, &'static str)> {
        Some(match ct {
            ControlType::Button | ControlType::SplitButton => ("button", "click"),
            ControlType::Hyperlink => ("link", "click"),
            ControlType::MenuItem => ("menuitem", "click"),
            ControlType::ListItem => ("option", "click"),
            ControlType::TabItem => ("tab", "click"),
            ControlType::TreeItem => ("treeitem", "click"),
            ControlType::CheckBox => ("checkbox", "click"),
            ControlType::RadioButton => ("radio", "click"),
            ControlType::ComboBox => ("combobox", "click"),
            ControlType::Edit | ControlType::Document => ("textbox", "fill"),
            _ => return None,
        })
    }

    pub fn ocr(
        img: &image::RgbaImage,
        first_id: usize,
        max: usize,
    ) -> Result<Vec<Element>, String> {
        use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
        use windows::Media::Ocr::OcrEngine;
        use windows::Storage::Streams::DataWriter;
        let e = |e: windows::core::Error| e.message();
        let mut bgra = img.as_raw().clone();
        for px in bgra.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        let writer = DataWriter::new().map_err(e)?;
        writer.WriteBytes(&bgra).map_err(e)?;
        let buf = writer.DetachBuffer().map_err(e)?;
        let bmp = SoftwareBitmap::CreateCopyFromBuffer(
            &buf,
            BitmapPixelFormat::Bgra8,
            img.width() as i32,
            img.height() as i32,
        )
        .map_err(e)?;
        let engine = OcrEngine::TryCreateFromUserProfileLanguages().map_err(e)?;
        let result = engine.RecognizeAsync(&bmp).map_err(e)?.join().map_err(e)?;
        let mut out = vec![];
        for line in result.Lines().map_err(e)? {
            let text = String::from_utf16_lossy(&line.Text().map_err(e)?);
            let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for w in line.Words().map_err(e)? {
                let r = w.BoundingRect().map_err(e)?;
                x0 = x0.min(r.X);
                y0 = y0.min(r.Y);
                x1 = x1.max(r.X + r.Width);
                y1 = y1.max(r.Y + r.Height);
            }
            if text.trim().chars().count() < 2 || x1 <= x0 {
                continue;
            }
            out.push(Element {
                id: first_id + out.len(),
                label: text.trim().chars().take(80).collect(),
                role: "text".into(),
                kind: "click".into(),
                x: x0 as i32,
                y: y0 as i32,
                w: (x1 - x0) as i32,
                h: (y1 - y0) as i32,
            });
            if out.len() >= max {
                break;
            }
        }
        Ok(out)
    }

    pub fn walk(hwnd: isize, budget_ms: u64, max_elements: usize) -> Tree {
        let mut tree = Tree {
            elements: vec![],
            text: String::new(),
            visited: 0,
            ms: 0.0,
        };
        if hwnd == 0 {
            return tree;
        }
        let Ok(auto) = UIAutomation::new() else {
            return tree;
        };
        let Ok(walker) = auto.get_control_view_walker() else {
            return tree;
        };
        let Ok(root) = auto.element_from_handle(Handle::from(HWND(hwnd as *mut core::ffi::c_void)))
        else {
            return tree;
        };
        let win = root.get_bounding_rectangle().ok();
        let deadline = Instant::now() + Duration::from_millis(budget_ms);
        let mut stack = vec![(root, 0u32)];
        while let Some((el, depth)) = stack.pop() {
            if Instant::now() > deadline
                || tree.visited > 4000
                || tree.elements.len() >= max_elements
            {
                break;
            }
            tree.visited += 1;
            let ct = el.get_control_type().ok();
            let name = el.get_name().unwrap_or_default();
            let name = name.trim();
            if let (Some(ct), false) = (ct, name.is_empty()) {
                if let Ok(r) = el.get_bounding_rectangle() {
                    let (x, y, w, h) = (r.get_left(), r.get_top(), r.get_width(), r.get_height());
                    let inside = win.as_ref().is_none_or(|wr| {
                        x + w > wr.get_left()
                            && y + h > wr.get_top()
                            && x < wr.get_right()
                            && y < wr.get_bottom()
                    });
                    if w > 2 && h > 2 && inside && !el.is_offscreen().unwrap_or(false) {
                        // Links often wrap a same-named child; keep the outer one.
                        let (cx, cy) = (x + w / 2, y + h / 2);
                        let dup = tree.elements.iter().any(|e| {
                            e.label == name
                                && cx >= e.x
                                && cx <= e.x + e.w
                                && cy >= e.y
                                && cy <= e.y + e.h
                        });
                        if dup {
                            // already listed
                        } else if let Some((role, kind)) = role(ct) {
                            tree.elements.push(Element {
                                id: tree.elements.len() + 1,
                                label: name.chars().take(80).collect(),
                                role: role.into(),
                                kind: kind.into(),
                                x,
                                y,
                                w,
                                h,
                            });
                        } else if ct == ControlType::Text && tree.text.len() < 1200 {
                            tree.text.push_str(name);
                            tree.text.push(' ');
                        }
                    }
                }
            }
            if depth < 30 {
                // Push children in reverse so the DFS visits them in reading order.
                let mut kids = vec![];
                let mut next = walker.get_first_child(&el).ok();
                while let Some(k) = next {
                    next = walker.get_next_sibling(&k).ok();
                    kids.push(k);
                    if kids.len() > 400 {
                        break;
                    }
                }
                stack.extend(kids.into_iter().rev().map(|k| (k, depth + 1)));
            }
        }
        tree
    }
}

#[cfg(not(windows))]
mod imp {
    use super::{Element, Tree};
    pub fn ocr(_: &image::RgbaImage, _: usize, _: usize) -> Result<Vec<Element>, String> {
        Err("OCR is only available on Windows".into())
    }
    pub fn walk(_: isize, _: u64, _: usize) -> Tree {
        Tree {
            elements: vec![],
            text: String::new(),
            visited: 0,
            ms: 0.0,
        }
    }
}
