//! The animated assistant face drawn into a small RGBA buffer (no assets, no
//! GPU work): it bobs, blinks, looks toward the cursor, opens its mouth while
//! speaking, and its glow shows what it is doing.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mood {
    #[default]
    Idle,
    Listening,
    Thinking,
    Acting,
    Speaking,
}

impl Mood {
    fn color(self) -> [f32; 3] {
        match self {
            Mood::Idle => [34.0, 228.0, 255.0],
            Mood::Listening => [255.0, 77.0, 122.0],
            Mood::Thinking => [163.0, 91.0, 255.0],
            Mood::Acting => [62.0, 229.0, 143.0],
            Mood::Speaking => [255.0, 181.0, 71.0],
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Mood::Idle => "Ready",
            Mood::Listening => "Listening",
            Mood::Thinking => "Thinking",
            Mood::Acting => "Working",
            Mood::Speaking => "Speaking",
        }
    }
}

pub const SIZE: usize = 132;

fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Render one frame. `t` seconds, `look` = cursor 0..1 of the screen.
pub fn draw(t: f32, mood: Mood, look: (f32, f32), out: &mut [u8]) {
    let n = SIZE as f32;
    let c = mood.color();
    let bob = (t * 2.1).sin() * 2.5;
    let (cx, cy) = (n / 2.0, n / 2.0 + bob);
    let r = n * 0.36;
    // Pulse faster while busy.
    let pulse = match mood {
        Mood::Idle => 0.5 + 0.5 * (t * 1.5).sin(),
        Mood::Speaking => 0.5 + 0.5 * (t * 9.0).sin(),
        _ => 0.5 + 0.5 * (t * 5.0).sin(),
    };
    let blink = {
        let p = (t + 0.7) % 4.2;
        if p < 0.12 {
            1.0 - (p / 0.06 - 1.0).abs()
        } else {
            0.0
        }
    };
    let eye_open = (1.0 - blink).max(0.08);
    let (lx, ly) = ((look.0 - 0.5) * 2.0, (look.1 - 0.5) * 2.0);
    let ex = [cx - r * 0.38, cx + r * 0.38];
    let ey = cy - r * 0.12;
    let mouth_open = match mood {
        Mood::Speaking => 0.25 + 0.75 * ((t * 13.0).sin() * (t * 7.3).sin()).abs(),
        Mood::Listening => 0.35,
        Mood::Thinking => 0.0,
        _ => 0.08,
    };
    for y in 0..SIZE {
        for x in 0..SIZE {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let d = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
            let i = (y * SIZE + x) * 4;
            // Outer glow (premultiplied-looking alpha fade).
            let glow = (1.0 - smooth(r, r + 14.0 + 6.0 * pulse, d)) * (0.35 + 0.25 * pulse);
            let mut col = [c[0] * glow, c[1] * glow, c[2] * glow];
            let mut a = glow;
            // Head: dark glassy disc with a coloured rim and a top highlight.
            let inside = 1.0 - smooth(r - 1.0, r + 0.5, d);
            if inside > 0.0 {
                let shade = 0.10 + 0.10 * (1.0 - (py - (cy - r)) / (2.0 * r));
                let rim = smooth(r - 6.0, r - 0.5, d);
                let hl =
                    (1.0 - smooth(
                        0.0,
                        r * 0.55,
                        ((px - cx + r * 0.3).powi(2) + (py - cy + r * 0.55).powi(2)).sqrt(),
                    )) * 0.18;
                let base = [
                    10.0 + c[0] * (shade + rim * 0.8 + hl),
                    12.0 + c[1] * (shade + rim * 0.8 + hl),
                    22.0 + c[2] * (shade + rim * 0.8 + hl),
                ];
                for k in 0..3 {
                    col[k] = col[k] * (1.0 - inside) + base[k].min(255.0) * inside;
                }
                a = a * (1.0 - inside) + inside;
                // Eyes: white ovals with pupils that follow the cursor.
                for &exx in &ex {
                    let (dx, dy) = ((px - exx) / (r * 0.17), (py - ey) / (r * 0.21 * eye_open));
                    let e = (dx * dx + dy * dy).sqrt();
                    if e < 1.05 {
                        let w = 1.0 - smooth(0.92, 1.05, e);
                        for v in col.iter_mut() {
                            *v = *v * (1.0 - w) + 245.0 * w;
                        }
                        let (qx, qy) = (exx + lx * r * 0.07, ey + ly * r * 0.07 * eye_open);
                        let pd = ((px - qx).powi(2) + (py - qy).powi(2)).sqrt() / (r * 0.09);
                        if pd < 1.1 && eye_open > 0.3 {
                            let pw = 1.0 - smooth(0.85, 1.1, pd);
                            col[0] = col[0] * (1.0 - pw) + 8.0 * pw;
                            col[1] = col[1] * (1.0 - pw) + 10.0 * pw;
                            col[2] = col[2] * (1.0 - pw) + 20.0 * pw;
                        }
                    }
                }
                // Mouth: an arc when closed, an open oval while talking.
                let my = cy + r * 0.38;
                let (mw, mh) = (r * 0.30, r * (0.04 + 0.16 * mouth_open));
                let (dx, dy) = ((px - cx) / mw, (py - my) / mh);
                let m = (dx * dx + dy * dy).sqrt();
                if m < 1.1 {
                    let w = 1.0 - smooth(0.85, 1.1, m);
                    col[0] = col[0] * (1.0 - w) + c[0] * 0.9 * w;
                    col[1] = col[1] * (1.0 - w) + c[1] * 0.9 * w;
                    col[2] = col[2] * (1.0 - w) + c[2] * 0.9 * w;
                }
                // Thinking: three dots orbiting above the head.
                if mood == Mood::Thinking {
                    for k in 0..3 {
                        let ang = t * 3.0 + k as f32 * 2.094;
                        let (ox, oy) = (
                            cx + ang.cos() * r * 0.55,
                            cy - r * 0.62 + ang.sin() * r * 0.12,
                        );
                        let dd = ((px - ox).powi(2) + (py - oy).powi(2)).sqrt();
                        let w = 1.0 - smooth(2.0, 3.6, dd);
                        for (v, cc) in col.iter_mut().zip(c) {
                            *v = *v * (1.0 - w) + cc * w;
                        }
                    }
                }
            }
            // The window background is near-black; blend onto it.
            let bg = [5.0, 6.0, 11.0];
            out[i] = (bg[0] * (1.0 - a) + col[0]).clamp(0.0, 255.0) as u8;
            out[i + 1] = (bg[1] * (1.0 - a) + col[1]).clamp(0.0, 255.0) as u8;
            out[i + 2] = (bg[2] * (1.0 - a) + col[2]).clamp(0.0, 255.0) as u8;
            out[i + 3] = 255;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_every_mood() {
        let mut buf = vec![0u8; SIZE * SIZE * 4];
        for m in [
            Mood::Idle,
            Mood::Listening,
            Mood::Thinking,
            Mood::Acting,
            Mood::Speaking,
        ] {
            draw(1.3, m, (0.2, 0.8), &mut buf);
            let centre = (SIZE / 2 * SIZE + SIZE / 2) * 4;
            assert_eq!(buf[centre + 3], 255);
        }
    }
}
