//! The on-screen overlay: two click-through, always-on-top layered windows
//! that never take focus.
//!
//! * The **reticle** (136 px) follows your hand cursor or the agent's target,
//!   drawn from the HandDive reticle set: glide, pinch target, agent drive,
//!   safety gate. It turns amber when you take over from the agent.
//! * The **annotation** layer (whole screen) draws rings around the element
//!   the agent is about to use, and a short caption: "Show me" mode teaches
//!   instead of clicking.
//!
//! Both redraw only when something changes; the reticle window is tiny, so
//! following the hand at camera rate costs well under a millisecond a frame.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reticle {
    /// Open hand moving the cursor.
    Glide,
    /// Thumb and index close in: locked on a target.
    Pinch,
    /// The agent is driving.
    Agent,
    /// Waiting for your thumbs-up.
    Gate,
}

#[derive(Debug, Clone, Default)]
struct State {
    /// Reticle centre in screen pixels, its kind, its label, amber tint.
    reticle: Option<(i32, i32, Option<Reticle>, String, bool)>,
    /// Rings around elements: (x, y, w, h, label).
    rings: Vec<(i32, i32, i32, i32, String)>,
    caption: Option<String>,
    until: Option<Instant>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static DIRTY: AtomicBool = AtomicBool::new(false);
static ENABLED: AtomicBool = AtomicBool::new(true);
static STARTED: AtomicBool = AtomicBool::new(false);

fn edit(f: impl FnOnce(&mut State)) {
    let mut g = STATE.lock().unwrap();
    f(g.get_or_insert_with(State::default));
    DIRTY.store(true, Ordering::Release);
}

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    DIRTY.store(true, Ordering::Release);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Start the overlay thread once.
pub fn start() {
    if STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("overlay".into())
        .spawn(imp::run);
}

/// Show the reticle at screen pixel (x, y).
pub fn reticle(x: i32, y: i32, kind: Reticle, label: impl Into<String>) {
    let label = label.into();
    edit(|s| {
        let amber = s.reticle.as_ref().is_some_and(|r| r.4);
        s.reticle = Some((x, y, Some(kind), label, amber));
    });
}

/// Tint the reticle amber (you took over) or back.
pub fn amber(on: bool) {
    edit(|s| {
        if let Some(r) = s.reticle.as_mut() {
            r.4 = on;
        }
    });
}

pub fn hide_reticle() {
    edit(|s| s.reticle = None);
}

/// Ring an element and caption what is about to happen, for `secs`.
pub fn annotate(rings: Vec<(i32, i32, i32, i32, String)>, caption: impl Into<String>, secs: f32) {
    let c = caption.into();
    edit(|s| {
        s.rings = rings;
        s.caption = (!c.is_empty()).then_some(c);
        s.until = Some(Instant::now() + Duration::from_secs_f32(secs));
    });
}

/// A caption alone (status line at the bottom of the screen).
pub fn caption(text: impl Into<String>, secs: f32) {
    let c = text.into();
    edit(|s| {
        s.caption = Some(c);
        s.until = Some(Instant::now() + Duration::from_secs_f32(secs));
    });
}

pub fn clear_annotations() {
    edit(|s| {
        s.rings.clear();
        s.caption = None;
        s.until = None;
    });
}

/// A premultiplied BGRA sprite.
struct Sprite {
    w: usize,
    h: usize,
    px: Vec<u8>,
}

fn sprite(png: &[u8]) -> Sprite {
    let img = image::load_from_memory(png)
        .expect("embedded png")
        .to_rgba8();
    // 104 px: big enough to read, small enough not to hide the button.
    let img = image::imageops::resize(&img, 104, 104, image::imageops::FilterType::Triangle);
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut px = Vec::with_capacity(w * h * 4);
    for p in img.pixels() {
        let [r, g, b, a] = p.0;
        let m = |c: u8| (c as u16 * a as u16 / 255) as u8;
        px.extend_from_slice(&[m(b), m(g), m(r), a]);
    }
    Sprite { w, h, px }
}

/// Amber version of a sprite (keeps its shape and glow).
fn tint_amber(s: &Sprite) -> Sprite {
    let mut px = s.px.clone();
    for p in px.chunks_exact_mut(4) {
        let l = p[0].max(p[1]).max(p[2]) as u16;
        p[0] = (l * 40 / 255) as u8; // b
        p[1] = (l * 181 / 255) as u8; // g
        p[2] = l as u8; // r
    }
    Sprite { w: s.w, h: s.h, px }
}

/// Premultiplied "over" blend of a solid colour with coverage `a` (0..1).
fn put(buf: &mut [u8], w: usize, h: usize, x: i32, y: i32, rgb: [u8; 3], a: f32) {
    if x < 0 || y < 0 || x as usize >= w || y as usize >= h || a <= 0.0 {
        return;
    }
    let i = (y as usize * w + x as usize) * 4;
    let a = a.min(1.0);
    let inv = 1.0 - a;
    buf[i] = (rgb[2] as f32 * a + buf[i] as f32 * inv) as u8;
    buf[i + 1] = (rgb[1] as f32 * a + buf[i + 1] as f32 * inv) as u8;
    buf[i + 2] = (rgb[0] as f32 * a + buf[i + 2] as f32 * inv) as u8;
    buf[i + 3] = (255.0 * a + buf[i + 3] as f32 * inv) as u8;
}

/// A rounded-rectangle outline with a soft glow.
#[allow(clippy::too_many_arguments)]
fn ring(buf: &mut [u8], w: usize, h: usize, rx: i32, ry: i32, rw: i32, rh: i32, rgb: [u8; 3]) {
    let r = 8.0f32;
    for y in (ry - 8)..(ry + rh + 8) {
        for x in (rx - 8)..(rx + rw + 8) {
            // distance to the rounded rectangle's edge
            let cx = (x as f32).clamp(rx as f32 + r, (rx + rw) as f32 - r);
            let cy = (y as f32).clamp(ry as f32 + r, (ry + rh) as f32 - r);
            let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt() - r;
            let edge = (1.5 - d.abs()).clamp(0.0, 1.0);
            let glow = if d > 0.0 {
                (1.0 - d / 8.0).max(0.0) * 0.35
            } else {
                0.0
            };
            put(buf, w, h, x, y, rgb, edge.max(glow));
        }
    }
}

#[cfg(windows)]
mod imp {
    use super::*;
    use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
    use windows::Win32::Graphics::Gdi::{
        AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
        CLEARTYPE_QUALITY, CreateCompatibleDC, CreateDIBSection, CreateFontW, DIB_RGB_COLORS,
        DT_CENTER, DT_NOPREFIX, DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject, DrawTextW,
        FW_SEMIBOLD, GetDC, HGDIOBJ, ReleaseDC, SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::{
        CS_HREDRAW, CreateWindowExW, DefWindowProcW, DispatchMessageW, GetSystemMetrics, MSG,
        PM_REMOVE, PeekMessageW, RegisterClassW, SM_CXSCREEN, SM_CYSCREEN, SW_HIDE,
        SW_SHOWNOACTIVATE, ShowWindow, TranslateMessage, ULW_ALPHA, UpdateLayeredWindow, WNDCLASSW,
        WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT,
        WS_POPUP,
    };
    use windows::core::{PCWSTR, w};

    unsafe extern "system" fn proc_(h: HWND, m: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        unsafe { DefWindowProcW(h, m, wp, lp) }
    }

    fn window(class: PCWSTR) -> Option<HWND> {
        unsafe {
            CreateWindowExW(
                WS_EX_LAYERED
                    | WS_EX_TRANSPARENT
                    | WS_EX_TOPMOST
                    | WS_EX_TOOLWINDOW
                    | WS_EX_NOACTIVATE,
                class,
                w!("HandDive overlay"),
                WS_POPUP,
                0,
                0,
                1,
                1,
                None,
                None,
                GetModuleHandleW(None).ok().map(|m| m.into()),
                None,
            )
            .ok()
        }
    }

    /// Push a premultiplied BGRA buffer to a layered window at (x, y).
    fn present(
        hwnd: HWND,
        x: i32,
        y: i32,
        w: usize,
        h: usize,
        px: &[u8],
        text: &[(RECT, String, u32)],
    ) {
        unsafe {
            let screen = GetDC(None);
            let mem = CreateCompatibleDC(Some(screen));
            let bi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w as i32,
                    biHeight: -(h as i32),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
            let Ok(bmp) = CreateDIBSection(Some(mem), &bi, DIB_RGB_COLORS, &mut bits, None, 0)
            else {
                let _ = DeleteDC(mem);
                ReleaseDC(None, screen);
                return;
            };
            let old = SelectObject(mem, HGDIOBJ(bmp.0));
            let dst = std::slice::from_raw_parts_mut(bits as *mut u8, w * h * 4);
            // Text first, white on transparent: GDI leaves alpha at 0, so
            // its coverage becomes the alpha of the label.
            dst.fill(0);
            if !text.is_empty() {
                let font = CreateFontW(
                    -18,
                    0,
                    0,
                    0,
                    FW_SEMIBOLD.0 as i32,
                    0,
                    0,
                    0,
                    Default::default(),
                    Default::default(),
                    Default::default(),
                    CLEARTYPE_QUALITY,
                    Default::default(),
                    w!("Segoe UI"),
                );
                let of = SelectObject(mem, HGDIOBJ(font.0));
                SetBkMode(mem, TRANSPARENT);
                SetTextColor(mem, COLORREF(0x00FF_FFFF));
                for (r, s, _) in text {
                    let mut wide: Vec<u16> = s.encode_utf16().collect();
                    let mut rc = *r;
                    DrawTextW(
                        mem,
                        &mut wide,
                        &mut rc,
                        DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                    );
                }
                SelectObject(mem, of);
                let _ = DeleteObject(HGDIOBJ(font.0));
            }
            // Text coverage -> premultiplied colour, then the drawing under it.
            for i in 0..w * h {
                let k = i * 4;
                let cov = dst[k].max(dst[k + 1]).max(dst[k + 2]);
                let (pb, pg, pr, pa) = (px[k], px[k + 1], px[k + 2], px[k + 3]);
                if cov > 0 {
                    // find this pixel's label colour
                    let (x, y) = ((i % w) as i32, (i / w) as i32);
                    let col = text
                        .iter()
                        .find(|(r, _, _)| x >= r.left && x < r.right && y >= r.top && y < r.bottom)
                        .map(|t| t.2)
                        .unwrap_or(0xFFFFFF);
                    let (cr, cg, cb) = ((col >> 16) as u8, (col >> 8) as u8, col as u8);
                    let a = cov as u16;
                    let inv = 255 - a;
                    dst[k] = ((cb as u16 * a + pb as u16 * inv) / 255) as u8;
                    dst[k + 1] = ((cg as u16 * a + pg as u16 * inv) / 255) as u8;
                    dst[k + 2] = ((cr as u16 * a + pr as u16 * inv) / 255) as u8;
                    dst[k + 3] = (a + pa as u16 * inv / 255).min(255) as u8;
                } else {
                    dst[k..k + 4].copy_from_slice(&[pb, pg, pr, pa]);
                }
            }
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };
            let pos = POINT { x, y };
            let size = SIZE {
                cx: w as i32,
                cy: h as i32,
            };
            let src = POINT { x: 0, y: 0 };
            let _ = UpdateLayeredWindow(
                hwnd,
                Some(screen),
                Some(&pos),
                Some(&size),
                Some(mem),
                Some(&src),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            );
            SelectObject(mem, old);
            let _ = DeleteObject(HGDIOBJ(bmp.0));
            let _ = DeleteDC(mem);
            ReleaseDC(None, screen);
        }
    }

    /// A dark pill behind a label.
    fn pill(buf: &mut [u8], w: usize, h: usize, r: RECT, rgb: [u8; 3]) {
        let rad = ((r.bottom - r.top) / 2) as f32;
        for y in r.top..r.bottom {
            for x in r.left..r.right {
                let cx = (x as f32).clamp(r.left as f32 + rad, r.right as f32 - rad);
                let cy = (r.top + r.bottom) as f32 / 2.0;
                let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                let inside = (rad - d + 0.5).clamp(0.0, 1.0);
                put(buf, w, h, x, y, [8, 11, 18], inside * 0.86);
                let edge = (1.2 - (rad - 0.6 - d).abs()).clamp(0.0, 1.0);
                put(buf, w, h, x, y, rgb, edge * 0.9);
            }
        }
    }

    pub fn run() {
        let class = w!("HandDiveOverlay");
        unsafe {
            let wc = WNDCLASSW {
                style: CS_HREDRAW,
                lpfnWndProc: Some(proc_),
                hInstance: GetModuleHandleW(None).map(|m| m.into()).unwrap_or_default(),
                lpszClassName: class,
                ..Default::default()
            };
            RegisterClassW(&wc);
        }
        let (Some(rwin), Some(awin)) = (window(class), window(class)) else {
            return;
        };
        let sprites = [
            sprite(include_bytes!("../assets/reticle-glide.png")),
            sprite(include_bytes!("../assets/reticle-pinch.png")),
            sprite(include_bytes!("../assets/reticle-agent.png")),
            sprite(include_bytes!("../assets/reticle-gate.png")),
        ];
        let amber: Vec<Sprite> = sprites.iter().map(tint_amber).collect();
        let (sw, sh) = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
        let (mut r_shown, mut a_shown) = (false, false);
        let mut abuf: Vec<u8> = vec![];
        loop {
            unsafe {
                let mut msg = MSG::default();
                while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            std::thread::sleep(Duration::from_millis(16));
            // Expire captions.
            let expired = STATE
                .lock()
                .unwrap()
                .as_ref()
                .and_then(|s| s.until)
                .is_some_and(|u| Instant::now() > u);
            if expired {
                clear_annotations();
            }
            if !DIRTY.swap(false, Ordering::AcqRel) {
                continue;
            }
            let st = STATE.lock().unwrap().clone().unwrap_or_default();
            let on = ENABLED.load(Ordering::Relaxed);
            // --- reticle
            match (&st.reticle, on) {
                (Some((x, y, Some(kind), label, am)), true) => {
                    let idx = match kind {
                        Reticle::Glide => 0,
                        Reticle::Pinch => 1,
                        Reticle::Agent => 2,
                        Reticle::Gate => 3,
                    };
                    let s = if *am { &amber[idx] } else { &sprites[idx] };
                    // Sprite plus room for a label below it.
                    let (w, h) = (s.w.max(260), s.h + 34);
                    let mut buf = vec![0u8; w * h * 4];
                    let ox = (w - s.w) / 2;
                    for row in 0..s.h {
                        let src = &s.px[row * s.w * 4..(row + 1) * s.w * 4];
                        let d0 = (row * w + ox) * 4;
                        buf[d0..d0 + s.w * 4].copy_from_slice(src);
                    }
                    let mut text = vec![];
                    if !label.is_empty() {
                        let tw = (label.chars().count() as i32 * 10 + 40).min(w as i32);
                        let r = RECT {
                            left: (w as i32 - tw) / 2,
                            top: s.h as i32 + 2,
                            right: (w as i32 + tw) / 2,
                            bottom: s.h as i32 + 30,
                        };
                        let col: [u8; 3] = if *am {
                            [255, 181, 71]
                        } else {
                            match kind {
                                Reticle::Agent => [61, 180, 255],
                                Reticle::Gate => [255, 181, 71],
                                _ => [34, 228, 200],
                            }
                        };
                        pill(&mut buf, w, h, r, col);
                        text.push((r, label.clone(), 0xEEF1FF));
                    }
                    present(
                        rwin,
                        x - w as i32 / 2,
                        y - s.h as i32 / 2,
                        w,
                        h,
                        &buf,
                        &text,
                    );
                    if !r_shown {
                        unsafe {
                            let _ = ShowWindow(rwin, SW_SHOWNOACTIVATE);
                        }
                        r_shown = true;
                    }
                }
                _ => {
                    if r_shown {
                        unsafe {
                            let _ = ShowWindow(rwin, SW_HIDE);
                        }
                        r_shown = false;
                    }
                }
            }
            // --- annotations (whole screen)
            if on && (!st.rings.is_empty() || st.caption.is_some()) {
                let (w, h) = (sw as usize, sh as usize);
                abuf.clear();
                abuf.resize(w * h * 4, 0);
                let mut text = vec![];
                for (x, y, rw, rh, label) in &st.rings {
                    ring(&mut abuf, w, h, *x, *y, *rw, *rh, [61, 180, 255]);
                    if !label.is_empty() {
                        let tw = label.chars().count() as i32 * 10 + 40;
                        let top = if *y > 40 { y - 36 } else { y + rh + 6 };
                        let r = RECT {
                            left: *x,
                            top,
                            right: x + tw,
                            bottom: top + 28,
                        };
                        pill(&mut abuf, w, h, r, [61, 180, 255]);
                        text.push((r, label.clone(), 0xEEF1FF));
                    }
                }
                if let Some(c) = &st.caption {
                    let tw = (c.chars().count() as i32 * 10 + 48).min(w as i32 - 40);
                    let r = RECT {
                        left: (w as i32 - tw) / 2,
                        top: h as i32 - 120,
                        right: (w as i32 + tw) / 2,
                        bottom: h as i32 - 86,
                    };
                    pill(&mut abuf, w, h, r, [34, 228, 255]);
                    text.push((r, c.clone(), 0xFFFFFF));
                }
                present(awin, 0, 0, w, h, &abuf, &text);
                if !a_shown {
                    unsafe {
                        let _ = ShowWindow(awin, SW_SHOWNOACTIVATE);
                    }
                    a_shown = true;
                }
            } else if a_shown {
                unsafe {
                    let _ = ShowWindow(awin, SW_HIDE);
                }
                a_shown = false;
                abuf = vec![]; // give the 8 MB back while idle
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    pub fn run() {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sprites_load_premultiplied() {
        let s = sprite(include_bytes!("../assets/reticle-agent.png"));
        assert_eq!((s.w, s.h), (104, 104));
        assert!(
            s.px.chunks_exact(4)
                .all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3])
        );
        let a = tint_amber(&s);
        assert_eq!(a.px.len(), s.px.len());
    }
}
