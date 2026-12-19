//! Gesture state machine: 21 hand landmarks in, a handful of intents out.
//! Classification is geometric (finger extension + pinch distance), so it
//! costs microseconds and needs no second network.

use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

/// One landmark in normalized camera coordinates (0..1, not mirrored).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Pt {
    pub x: f32,
    pub y: f32,
}

pub type Hand = [Pt; 21];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pose {
    Open,
    Fist,
    Victory,
    ThumbUp,
    ThumbDown,
    Rock,
    /// Index finger only.
    Point,
    Other,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Intent {
    /// Cursor target, 0..1 of the screen.
    Move(f32, f32),
    Click,
    DoubleClick,
    RightClick,
    DragStart,
    DragEnd,
    Scroll(i32),
    TalkStart,
    TalkEnd,
    Confirm,
    Cancel,
    Toggle,
}

// Thresholds are relative to hand size (wrist -> middle knuckle).
const PINCH_ON: f32 = 0.30;
const PINCH_OFF: f32 = 0.42;
const DRAG_AFTER_S: f32 = 0.38;
/// Active zones of the mirrored camera frame that map onto the whole screen.
/// A smaller zone means a smaller hand movement crosses the whole screen.
const ZONES: [(f32, f32, f32, f32); 4] = [
    (0.15, 0.85, 0.15, 0.80), // normal
    (0.25, 0.75, 0.22, 0.68), // wide reach
    (0.32, 0.68, 0.28, 0.60), // max reach: small wrist moves (default)
    (0.38, 0.62, 0.33, 0.55), // ultra: a finger's worth of movement crosses the screen
];
pub const RANGE_NAMES: [&str; 4] = ["Normal", "Wide", "Max", "Ultra"];
pub const DEFAULT_RANGE: usize = 2;
static RANGE: AtomicU8 = AtomicU8::new(DEFAULT_RANGE as u8);

pub fn range() -> usize {
    RANGE.load(Ordering::Relaxed) as usize % ZONES.len()
}

pub fn set_range(r: usize) {
    RANGE.store((r % ZONES.len()) as u8, Ordering::Relaxed);
}

fn zone() -> (f32, f32, f32, f32) {
    ZONES[range()]
}

fn d(a: Pt, b: Pt) -> f32 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt()
}

/// A finger is extended when its tip is clearly farther from the wrist than its middle joint.
fn extended(h: &Hand, pip: usize, tip: usize) -> bool {
    d(h[0], h[tip]) > d(h[0], h[pip]) * 1.15
}

pub fn classify(h: &Hand) -> Pose {
    let scale = d(h[0], h[9]).max(1e-4);
    let (i, m, r, p) = (
        extended(h, 6, 8),
        extended(h, 10, 12),
        extended(h, 14, 16),
        extended(h, 18, 20),
    );
    let thumb_out = d(h[4], h[9]) / scale > 0.9 && d(h[4], h[5]) / scale > 0.55;
    match (i, m, r, p) {
        (true, true, true, true) => Pose::Open,
        (true, true, false, false) => Pose::Victory,
        (true, false, false, true) => Pose::Rock,
        (true, false, false, false) => Pose::Point,
        (false, false, false, false) if thumb_out => {
            // Thumb tip above / below the knuckles (image y grows downward).
            if h[4].y < h[5].y - 0.3 * scale {
                Pose::ThumbUp
            } else if h[4].y > h[17].y + 0.3 * scale {
                Pose::ThumbDown
            } else {
                Pose::Fist
            }
        }
        (false, false, false, false) => Pose::Fist,
        _ => Pose::Other,
    }
}

/// One-Euro filter: smooth when still, responsive when moving.
#[derive(Debug, Clone)]
pub struct OneEuro {
    min_cutoff: f32,
    beta: f32,
    x: Option<f32>,
    dx: f32,
}

impl OneEuro {
    pub fn new(min_cutoff: f32, beta: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            x: None,
            dx: 0.0,
        }
    }
    fn alpha(cutoff: f32, dt: f32) -> f32 {
        let r = 2.0 * std::f32::consts::PI * cutoff * dt;
        r / (r + 1.0)
    }
    pub fn filter(&mut self, x: f32, dt: f32) -> f32 {
        let dt = dt.max(1e-3);
        let Some(prev) = self.x else {
            self.x = Some(x);
            return x;
        };
        let dx = (x - prev) / dt;
        self.dx += Self::alpha(1.0, dt) * (dx - self.dx);
        let cutoff = self.min_cutoff + self.beta * self.dx.abs();
        let v = prev + Self::alpha(cutoff, dt) * (x - prev);
        self.x = Some(v);
        v
    }
    pub fn reset(&mut self) {
        self.x = None;
        self.dx = 0.0;
    }
}

struct Pinch {
    since: f32,
    dragging: bool,
}

pub struct Engine {
    fx: OneEuro,
    fy: OneEuro,
    t: f32,
    pinch: Option<Pinch>,
    pinch_frames: u32,
    last_click: f32,
    middle: bool,
    ring: bool,
    scroll_y: Option<f32>,
    hold: (Pose, f32, bool),
    start: Instant,
    pub cursor: (f32, f32),
    /// Thumb and index are closing in (not yet a pinch): lock onto a target.
    pub armed: bool,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    pub fn new() -> Self {
        Self {
            fx: OneEuro::new(1.0, 4.0),
            fy: OneEuro::new(1.0, 4.0),
            t: 0.0,
            pinch: None,
            pinch_frames: 0,
            last_click: -1.0,
            middle: false,
            ring: false,
            scroll_y: None,
            hold: (Pose::Other, 0.0, false),
            start: Instant::now(),
            cursor: (0.5, 0.5),
            armed: false,
        }
    }

    pub fn pinching(&self) -> bool {
        self.pinch.is_some()
    }

    pub fn now(&self) -> f32 {
        self.start.elapsed().as_secs_f32()
    }

    /// Feed one frame (or `None` when no hand is visible) at time `t` seconds.
    pub fn step(&mut self, hand: Option<&Hand>, t: f32, out: &mut Vec<Intent>) -> Option<Pose> {
        let dt = (t - self.t).clamp(1e-3, 0.25);
        self.t = t;
        let Some(h) = hand else {
            if self.pinch.as_ref().is_some_and(|p| p.dragging) {
                out.push(Intent::DragEnd);
            }
            if self.hold.0 == Pose::Fist && self.hold.2 {
                out.push(Intent::TalkEnd);
            }
            self.pinch = None;
            self.middle = false;
            self.ring = false;
            self.armed = false;
            self.scroll_y = None;
            self.hold = (Pose::Other, t, false);
            self.fx.reset();
            self.fy.reset();
            return None;
        };
        let pose = classify(h);
        let scale = d(h[0], h[9]).max(1e-4);
        let pinch_i = d(h[4], h[8]) / scale;
        let pinch_m = d(h[4], h[12]) / scale;
        let pinch_r = d(h[4], h[16]) / scale;
        let zone = zone();

        // Palm centre: stays still while the fingers pinch. Mirror x for a selfie view.
        let px = 1.0 - (h[0].x + h[5].x + h[9].x + h[17].x) / 4.0;
        let py = (h[0].y + h[5].y + h[9].y + h[17].y) / 4.0;
        let sx = ((px - zone.0) / (zone.1 - zone.0)).clamp(0.0, 1.0);
        let sy = ((py - zone.2) / (zone.3 - zone.2)).clamp(0.0, 1.0);
        // A hand at the very edge of the frame (an arm, a hand resting on the desk)
        // is not steering: ignore it instead of pinning the cursor to a corner.
        // Anything between the zone and that border still steers (clamped), so
        // the reach is the whole frame, not just the zone.
        let inside = px > 0.04 && px < 0.96 && py > 0.04 && py < 0.97;
        if !inside {
            self.pinch = None;
            self.pinch_frames = 0;
            self.scroll_y = None;
            return Some(pose);
        }

        self.holds(pose, t, out);

        if pose == Pose::Victory {
            let y0 = *self.scroll_y.get_or_insert(py);
            let notches = (py - y0) / 0.04;
            if notches.abs() >= 1.0 {
                out.push(Intent::Scroll(-(notches.trunc() as i32)));
                self.scroll_y = Some(py);
            }
            return Some(pose);
        }
        self.scroll_y = None;
        if matches!(
            pose,
            Pose::Fist | Pose::ThumbUp | Pose::ThumbDown | Pose::Rock
        ) && self.pinch.is_none()
        {
            return Some(pose);
        }

        let (x, y) = (self.fx.filter(sx, dt), self.fy.filter(sy, dt));
        self.cursor = (x, y);
        self.armed = self.pinch.is_none() && pinch_i < PINCH_ON * 1.7;
        out.push(Intent::Move(x, y));

        // Debounce: a pinch must hold for two frames, and clicks are at least 250 ms apart.
        self.pinch_frames = if pinch_i < PINCH_ON {
            self.pinch_frames + 1
        } else {
            0
        };
        match &mut self.pinch {
            None if self.pinch_frames >= 2 && t - self.last_click > 0.25 => {
                self.pinch = Some(Pinch {
                    since: t,
                    dragging: false,
                })
            }
            Some(p) if pinch_i > PINCH_OFF => {
                out.push(if p.dragging {
                    Intent::DragEnd
                } else {
                    Intent::Click
                });
                self.pinch = None;
                self.last_click = t;
            }
            Some(p) if !p.dragging && t - p.since > DRAG_AFTER_S => {
                p.dragging = true;
                out.push(Intent::DragStart);
            }
            _ => {}
        }
        if self.pinch.is_none() && !self.middle && pinch_m < PINCH_ON {
            self.middle = true;
            out.push(Intent::RightClick);
        } else if self.middle && pinch_m > PINCH_OFF {
            self.middle = false;
        }
        // Thumb + ring finger: double click.
        if self.pinch.is_none() && !self.middle && !self.ring && pinch_r < PINCH_ON {
            self.ring = true;
            out.push(Intent::DoubleClick);
        } else if self.ring && pinch_r > PINCH_OFF {
            self.ring = false;
        }
        Some(pose)
    }

    fn holds(&mut self, pose: Pose, t: f32, out: &mut Vec<Intent>) {
        let (cur, since, fired) = self.hold;
        if cur != pose {
            if cur == Pose::Fist && fired {
                out.push(Intent::TalkEnd);
            }
            self.hold = (pose, t, false);
            return;
        }
        let need = match pose {
            Pose::Fist => 0.26,
            Pose::ThumbUp | Pose::ThumbDown => 0.45,
            Pose::Rock => 0.6,
            _ => return,
        };
        if fired || t - since < need {
            return;
        }
        self.hold.2 = true;
        out.push(match pose {
            Pose::Fist => Intent::TalkStart,
            Pose::ThumbUp => Intent::Confirm,
            Pose::ThumbDown => Intent::Cancel,
            _ => Intent::Toggle,
        });
    }
}

/// Synthetic right hand (for tests and the scripted demo): palm centre at
/// (cx, cy) of the active zone in screen space, optional pinch and curled joints.
const OPEN: [(f32, f32); 21] = [
    (0.0, 0.0),
    (-0.35, -0.15),
    (-0.6, -0.35),
    (-0.8, -0.55),
    (-0.95, -0.72),
    (-0.3, -0.95),
    (-0.33, -1.35),
    (-0.35, -1.6),
    (-0.37, -1.85),
    (0.0, -1.0),
    (0.0, -1.45),
    (0.0, -1.72),
    (0.0, -1.98),
    (0.27, -0.93),
    (0.3, -1.33),
    (0.32, -1.58),
    (0.33, -1.8),
    (0.5, -0.8),
    (0.58, -1.1),
    (0.62, -1.3),
    (0.65, -1.48),
];

pub fn hand(cx: f32, cy: f32, pinch: bool, curl: &[usize]) -> Hand {
    let s = 0.2;
    // zone coordinates -> mirrored camera coordinates of the palm centre
    let z = zone();
    let (cx, cy) = (z.0 + cx * (z.1 - z.0), z.2 + cy * (z.3 - z.2));
    let mut pts = OPEN;
    if pinch {
        pts[8] = (pts[4].0 + 0.03, pts[4].1 - 0.02);
        pts[7] = (pts[4].0 + 0.05, pts[4].1 - 0.25);
    }
    for &i in curl {
        pts[i] = (pts[i].0 * 0.9, -0.75);
    }
    let mut h = [Pt::default(); 21];
    for (k, (dx, dy)) in pts.iter().enumerate() {
        h[k] = Pt {
            x: 1.0 - (cx - 0.05 * s + dx * s),
            y: cy + 0.69 * s + dy * s,
        };
    }
    h
}

/// Joints curled in a fist.
pub const FIST: [usize; 12] = [6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poses() {
        assert_eq!(classify(&hand(0.5, 0.5, false, &[])), Pose::Open);
        assert_eq!(
            classify(&hand(0.5, 0.5, false, &[14, 15, 16, 18, 19, 20])),
            Pose::Victory
        );
        assert_eq!(
            classify(&hand(
                0.5,
                0.5,
                false,
                &[6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]
            )),
            Pose::Fist
        );
    }

    #[test]
    fn pinch_clicks_and_hold_drags() {
        let mut e = Engine::new();
        let mut out = vec![];
        let mut t = 0.0;
        for _ in 0..5 {
            t += 0.033;
            e.step(Some(&hand(0.5, 0.5, false, &[])), t, &mut out);
        }
        for _ in 0..3 {
            t += 0.033;
            e.step(Some(&hand(0.5, 0.5, true, &[])), t, &mut out);
        }
        t += 0.033;
        e.step(Some(&hand(0.5, 0.5, false, &[])), t, &mut out);
        assert!(out.contains(&Intent::Click));
        out.clear();
        for _ in 0..20 {
            t += 0.033;
            e.step(Some(&hand(0.5, 0.5, true, &[])), t, &mut out);
        }
        e.step(Some(&hand(0.5, 0.5, false, &[])), t + 0.033, &mut out);
        assert!(out.contains(&Intent::DragStart) && out.contains(&Intent::DragEnd));
    }

    #[test]
    fn ring_pinch_double_clicks() {
        let mut e = Engine::new();
        let mut out = vec![];
        let mut h = hand(0.5, 0.5, false, &[]);
        for k in 0..5 {
            e.step(Some(&h), k as f32 * 0.033, &mut out);
        }
        h[16] = Pt {
            x: h[4].x + 0.004,
            y: h[4].y + 0.004,
        };
        e.step(Some(&h), 0.2, &mut out);
        assert!(out.contains(&Intent::DoubleClick));
        assert!(!out.contains(&Intent::Click));
    }

    #[test]
    fn wider_range_reaches_corners_sooner() {
        set_range(2);
        let mut e = Engine::new();
        let mut out = vec![];
        // A palm at 0.62 of the frame (mirrored) is past the max zone's edge.
        let mut h = hand(0.5, 0.5, false, &[]);
        let dx = 0.30;
        for p in h.iter_mut() {
            p.x -= dx;
        }
        for k in 0..10 {
            e.step(Some(&h), k as f32 * 0.033, &mut out);
        }
        set_range(DEFAULT_RANGE);
        assert!(e.cursor.0 > 0.95, "cursor {:?}", e.cursor);
    }

    #[test]
    fn fist_talks() {
        let mut e = Engine::new();
        let mut out = vec![];
        let fist = hand(
            0.5,
            0.5,
            false,
            &[6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20],
        );
        for k in 0..20 {
            e.step(Some(&fist), k as f32 * 0.033, &mut out);
        }
        assert!(out.contains(&Intent::TalkStart));
        e.step(None, 1.0, &mut out);
        assert!(out.contains(&Intent::TalkEnd));
    }
}
