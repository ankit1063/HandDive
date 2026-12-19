//! Actions, the safety gate and the executor.
//!
//! Every action passes the gate before it touches the machine:
//!   * nothing runs while the kill switch (Esc Esc / open palm) is engaged;
//!   * risky actions (closing windows, deleting, paying, sending...) are held
//!     until the user confirms with a thumbs-up or the Confirm button.

use crate::observe::Element;
use crate::platform;
use enigo::{Axis, Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Action {
    /// Does nothing; used to measure round-trip latency.
    Noop,
    /// Move the cursor. `x`, `y` are 0..1 of the primary display.
    Move {
        x: f64,
        y: f64,
    },
    /// Click, optionally after moving to `x`, `y`.
    Click {
        x: Option<f64>,
        y: Option<f64>,
        #[serde(default)]
        button: MouseButton,
        #[serde(default = "one")]
        count: u32,
    },
    Down {
        #[serde(default)]
        button: MouseButton,
    },
    Up {
        #[serde(default)]
        button: MouseButton,
    },
    /// Scroll by wheel notches; positive `dy` scrolls down.
    Scroll {
        #[serde(default)]
        dx: i32,
        #[serde(default)]
        dy: i32,
    },
    Type {
        text: String,
    },
    /// A chord such as "ctrl+t", "alt+tab", "enter".
    Key {
        keys: String,
    },
    /// Click the centre of an element from the last observation.
    ClickElement {
        id: usize,
    },
    /// Click an element and type into it.
    FillElement {
        id: usize,
        text: String,
    },
    /// Bring the window the user was working in back to the front.
    FocusTarget,
    /// Start a program directly (never through a shell), e.g. Chrome with a URL.
    Launch {
        program: String,
        #[serde(default)]
        args: Vec<String>,
    },
}

fn one() -> u32 {
    1
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MouseButton {
    #[default]
    Left,
    Right,
    Middle,
}

impl From<MouseButton> for Button {
    fn from(b: MouseButton) -> Self {
        match b {
            MouseButton::Left => Button::Left,
            MouseButton::Right => Button::Right,
            MouseButton::Middle => Button::Middle,
        }
    }
}

const RISKY_WORDS: &[&str] = &[
    "delete",
    "remove",
    "uninstall",
    "erase",
    "format",
    "discard",
    "empty trash",
    "send",
    "pay",
    "purchase",
    "buy",
    "checkout",
    "place order",
    "transfer",
    "sign out",
    "log out",
    "shut down",
    "restart",
    "factory reset",
];

const RISKY_CHORDS: &[&str] = &[
    "alt+f4",
    "shift+delete",
    "ctrl+shift+delete",
    "ctrl+shift+esc",
    "win+r",
    "win+l",
    "win+x",
];

/// Why an action needs a human yes, if it does.
pub fn risk(action: &Action, elements: &[Element]) -> Option<String> {
    let label_risk = |id: usize| {
        let el = elements.iter().find(|e| e.id == id)?;
        let label = el.label.to_lowercase();
        RISKY_WORDS
            .iter()
            .find(|w| label.contains(*w))
            .map(|w| format!("\"{}\" looks like a {w} action", el.label))
    };
    match action {
        Action::Key { keys } => {
            let k = normalize_chord(keys);
            if RISKY_CHORDS.contains(&k.as_str()) || (k.starts_with("win+") && k.len() > 4) {
                Some(format!("{keys} can close windows or run commands"))
            } else {
                None
            }
        }
        Action::ClickElement { id } | Action::FillElement { id, .. } => label_risk(*id),
        Action::Type { text } if text.len() > 2000 => Some("very long text".into()),
        _ => None,
    }
}

fn normalize_chord(keys: &str) -> String {
    keys.to_lowercase()
        .split('+')
        .map(|p| match p.trim() {
            "control" | "ctl" => "ctrl",
            "meta" | "super" | "cmd" | "windows" => "win",
            "escape" => "esc",
            "del" => "delete",
            "return" => "enter",
            other => other,
        })
        .collect::<Vec<_>>()
        .join("+")
}

fn parse_key(k: &str) -> Result<Key, String> {
    Ok(match k {
        "ctrl" => Key::Control,
        "shift" => Key::Shift,
        "alt" => Key::Alt,
        "win" => Key::Meta,
        "enter" => Key::Return,
        "tab" => Key::Tab,
        "esc" => Key::Escape,
        "space" => Key::Space,
        "backspace" => Key::Backspace,
        "delete" => Key::Delete,
        "up" => Key::UpArrow,
        "down" => Key::DownArrow,
        "left" => Key::LeftArrow,
        "right" => Key::RightArrow,
        "home" => Key::Home,
        "end" => Key::End,
        "pageup" => Key::PageUp,
        "pagedown" => Key::PageDown,
        "f1" => Key::F1,
        "f2" => Key::F2,
        "f3" => Key::F3,
        "f4" => Key::F4,
        "f5" => Key::F5,
        "f6" => Key::F6,
        "f7" => Key::F7,
        "f8" => Key::F8,
        "f9" => Key::F9,
        "f10" => Key::F10,
        "f11" => Key::F11,
        "f12" => Key::F12,
        s if s.chars().count() == 1 => Key::Unicode(s.chars().next().unwrap()),
        other => return Err(format!("unknown key `{other}`")),
    })
}

pub struct Executor {
    enigo: Mutex<Option<Enigo>>,
    pub dry_run: bool,
}

impl Executor {
    pub fn new(dry_run: bool) -> Self {
        Self {
            enigo: Mutex::new(None),
            dry_run,
        }
    }

    fn with<T>(&self, f: impl FnOnce(&mut Enigo) -> Result<T, String>) -> Result<T, String> {
        let mut guard = self.enigo.lock().map_err(|_| "input lock poisoned")?;
        if guard.is_none() {
            *guard = Some(Enigo::new(&Settings::default()).map_err(|e| e.to_string())?);
        }
        f(guard.as_mut().unwrap())
    }

    /// Physical size of the primary display.
    pub fn display(&self) -> Result<(i32, i32), String> {
        self.with(|e| e.main_display().map_err(|e| e.to_string()))
    }

    pub fn cursor(&self) -> Result<(i32, i32), String> {
        self.with(|e| e.location().map_err(|e| e.to_string()))
    }

    fn to_px(&self, x: f64, y: f64) -> Result<(i32, i32), String> {
        let (w, h) = self.display()?;
        Ok((
            (x.clamp(0.0, 1.0) * (w - 1) as f64).round() as i32,
            (y.clamp(0.0, 1.0) * (h - 1) as f64).round() as i32,
        ))
    }

    /// Move the cursor to (px, py) the way the speed profile says: a visible
    /// glide (SAFE) or a snap (FAST). If you move the mouse during the glide,
    /// the agent stops and yields to you.
    fn glide_to(&self, px: i32, py: i32) -> Result<(), String> {
        let ms = crate::assist::cursor_glide_ms();
        let label = crate::assist::intent();
        let reticle = |x: i32, y: i32| {
            crate::overlay::reticle(x, y, crate::overlay::Reticle::Agent, label.clone())
        };
        if ms == 0 {
            reticle(px, py);
            return self.with(|e| {
                e.move_mouse(px, py, Coordinate::Abs)
                    .map_err(|e| e.to_string())
            });
        }
        let (x0, y0) = self.cursor().unwrap_or((px, py));
        let steps = (ms / 12).max(2) as i32;
        let mut last = (x0, y0);
        for k in 1..=steps {
            if let Ok((cx, cy)) = self.cursor() {
                if (cx - last.0).abs() + (cy - last.1).abs() > 24
                    && !platform::hand_moved_within(300)
                {
                    crate::assist::human_took_over();
                    return Err("you took over the mouse, so I stopped".into());
                }
            }
            let t = k as f64 / steps as f64;
            let e = if t < 0.5 {
                2.0 * t * t
            } else {
                1.0 - (-2.0 * t + 2.0).powi(2) / 2.0
            };
            let (x, y) = (
                x0 + ((px - x0) as f64 * e).round() as i32,
                y0 + ((py - y0) as f64 * e).round() as i32,
            );
            self.with(|en| {
                en.move_mouse(x, y, Coordinate::Abs)
                    .map_err(|e| e.to_string())
            })?;
            reticle(x, y);
            last = (x, y);
            std::thread::sleep(std::time::Duration::from_millis(12));
        }
        Ok(())
    }

    /// Run one action. `elements` is the last observation (for *_element ops).
    pub fn run(&self, action: &Action, elements: &[Element]) -> Result<Value, String> {
        if platform::is_stopped() {
            return Err("stopped (Esc Esc or open palm); try again in a moment".into());
        }
        let t0 = Instant::now();
        if self.dry_run {
            eprintln!("handdive [dry-run]: {action:?}");
            return Ok(json!({ "dry_run": true, "ms": 0.0 }));
        }
        let center = |id: usize| {
            elements
                .iter()
                .find(|e| e.id == id)
                .map(|e| (e.x + e.w / 2, e.y + e.h / 2))
                .ok_or_else(|| format!("no element #{id} in the last observation"))
        };
        match action {
            Action::Noop => {}
            Action::Move { x, y } => {
                let (px, py) = self.to_px(*x, *y)?;
                self.with(|e| {
                    e.move_mouse(px, py, Coordinate::Abs)
                        .map_err(|e| e.to_string())
                })?;
            }
            Action::Click {
                x,
                y,
                button,
                count,
            } => {
                if let (Some(x), Some(y)) = (x, y) {
                    let (px, py) = self.to_px(*x, *y)?;
                    self.glide_to(px, py)?;
                }
                for _ in 0..(*count).clamp(1, 3) {
                    self.with(|e| {
                        e.button((*button).into(), Direction::Click)
                            .map_err(|e| e.to_string())
                    })?;
                }
            }
            Action::Down { button } => self.with(|e| {
                e.button((*button).into(), Direction::Press)
                    .map_err(|e| e.to_string())
            })?,
            Action::Up { button } => self.with(|e| {
                e.button((*button).into(), Direction::Release)
                    .map_err(|e| e.to_string())
            })?,
            Action::Scroll { dx, dy } => self.with(|e| {
                if *dy != 0 {
                    e.scroll(*dy, Axis::Vertical).map_err(|e| e.to_string())?;
                }
                if *dx != 0 {
                    e.scroll(*dx, Axis::Horizontal).map_err(|e| e.to_string())?;
                }
                Ok(())
            })?,
            Action::Type { text } => {
                platform::focus_target();
                self.with(|e| e.text(text).map_err(|e| e.to_string()))?;
            }
            Action::Key { keys } => {
                platform::focus_target();
                self.chord(keys)?;
            }
            Action::ClickElement { id } => {
                let (px, py) = center(*id)?;
                self.glide_to(px, py)?;
                self.with(|e| {
                    e.button(Button::Left, Direction::Click)
                        .map_err(|e| e.to_string())
                })?;
            }
            Action::FillElement { id, text } => {
                let (px, py) = center(*id)?;
                self.glide_to(px, py)?;
                self.with(|e| {
                    e.button(Button::Left, Direction::Click)
                        .map_err(|e| e.to_string())
                })?;
                self.chord("ctrl+a")?;
                self.with(|e| e.text(text).map_err(|e| e.to_string()))?;
            }
            Action::FocusTarget => {
                platform::focus_target();
            }
            Action::Launch { program, args } => {
                std::process::Command::new(program)
                    .args(args)
                    .spawn()
                    .map_err(|e| format!("{program}: {e}"))?;
            }
        }
        Ok(json!({ "ms": t0.elapsed().as_secs_f64() * 1000.0 }))
    }

    fn chord(&self, keys: &str) -> Result<(), String> {
        let parts: Vec<Key> = normalize_chord(keys)
            .split('+')
            .filter(|p| !p.is_empty())
            .map(parse_key)
            .collect::<Result<_, _>>()?;
        let (last, mods) = parts.split_last().ok_or("empty key chord")?;
        self.with(|e| {
            for m in mods {
                e.key(*m, Direction::Press).map_err(|e| e.to_string())?;
            }
            let r = e.key(*last, Direction::Click).map_err(|e| e.to_string());
            for m in mods.iter().rev() {
                let _ = e.key(*m, Direction::Release);
            }
            r
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn el(id: usize, label: &str) -> Element {
        Element {
            id,
            label: label.into(),
            role: "button".into(),
            kind: "click".into(),
            x: 0,
            y: 0,
            w: 10,
            h: 10,
        }
    }

    #[test]
    fn chords_normalize() {
        assert_eq!(normalize_chord("Control+Shift+T"), "ctrl+shift+t");
        assert_eq!(normalize_chord("cmd+Return"), "win+enter");
    }

    #[test]
    fn gate_flags_risky_things() {
        let els = [el(1, "Delete account"), el(2, "Search")];
        assert!(risk(&Action::ClickElement { id: 1 }, &els).is_some());
        assert!(risk(&Action::ClickElement { id: 2 }, &els).is_none());
        assert!(
            risk(
                &Action::Key {
                    keys: "Alt+F4".into()
                },
                &els
            )
            .is_some()
        );
        assert!(
            risk(
                &Action::Key {
                    keys: "ctrl+t".into()
                },
                &els
            )
            .is_none()
        );
        assert!(risk(&Action::Key { keys: "win".into() }, &els).is_none());
    }

    #[test]
    fn actions_parse_from_json() {
        let a: Action = serde_json::from_str(r#"{"op":"click","x":0.5,"y":0.25}"#).unwrap();
        assert!(matches!(a, Action::Click { count: 1, .. }));
        let a: Action = serde_json::from_str(r#"{"op":"key","keys":"ctrl+l"}"#).unwrap();
        assert!(matches!(a, Action::Key { .. }));
        assert!(parse_key("pagedown").is_ok() && parse_key("nope").is_err());
    }
}
