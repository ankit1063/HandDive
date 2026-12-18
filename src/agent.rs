//! The agent loop: instant commands -> laya-browser (System 1, optional) ->
//! LFM3-Omni (System 2). Every action goes through the safety gate in input.rs.

use crate::brain::{Brain, Timing};
use crate::input::{self, Action, Executor};
use crate::observe::{self, Element};
use crate::platform;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

/// What the agent reports back to the UI.
pub enum Event {
    Log(&'static str, String),
    Model(Timing),
}

pub trait Host {
    fn event(&self, e: Event);
    /// Block until the user confirms (thumbs up / button) or cancels.
    fn confirm(&self, question: String) -> bool;
    fn cancelled(&self) -> bool;
}

/// Commands that need no model at all.
pub fn instant(text: &str) -> Option<Action> {
    let raw = text.trim().trim_end_matches(['.', '!', '?']);
    let t = raw.to_lowercase();
    let key = |k: &str| Some(Action::Key { keys: k.into() });
    let is = |opts: &[&str]| opts.contains(&t.as_str());
    if let Some(rest) = t.strip_prefix("type ") {
        return Some(Action::Type {
            text: raw[raw.len() - rest.len()..].to_string(),
        });
    }
    if let Some(rest) = t.strip_prefix("press ") {
        let chord = rest
            .replace(" plus ", "+")
            .replace(" and ", "+")
            .replace(' ', "");
        return key(&chord);
    }
    if is(&["scroll down", "page down"]) {
        return Some(Action::Scroll { dx: 0, dy: 5 });
    }
    if is(&["scroll down a lot"]) {
        return Some(Action::Scroll { dx: 0, dy: 15 });
    }
    if is(&["scroll up", "page up"]) {
        return Some(Action::Scroll { dx: 0, dy: -5 });
    }
    if is(&["scroll up a lot"]) {
        return Some(Action::Scroll { dx: 0, dy: -15 });
    }
    let map: &[(&[&str], &str)] = &[
        (&["back", "go back"], "alt+left"),
        (&["forward", "go forward"], "alt+right"),
        (&["new tab", "open new tab", "open a new tab"], "ctrl+t"),
        (&["close tab", "close the tab", "close this tab"], "ctrl+w"),
        (&["next tab", "switch tab"], "ctrl+tab"),
        (&["previous tab", "last tab"], "ctrl+shift+tab"),
        (
            &["refresh", "reload", "reload the page", "refresh the page"],
            "f5",
        ),
        (&["copy", "copy that", "copy this"], "ctrl+c"),
        (&["paste", "paste it", "paste that"], "ctrl+v"),
        (&["undo", "undo that"], "ctrl+z"),
        (&["redo"], "ctrl+y"),
        (&["select all"], "ctrl+a"),
        (&["save", "save it", "save this"], "ctrl+s"),
        (&["zoom in"], "ctrl+="),
        (&["zoom out"], "ctrl+-"),
        (&["switch window", "switch app"], "alt+tab"),
        (
            &["start", "start menu", "open start", "open the start menu"],
            "win",
        ),
    ];
    map.iter()
        .find(|(say, _)| is(say))
        .and_then(|(_, k)| key(k))
}

const STOP: &[&str] = &[
    "a", "an", "the", "to", "of", "on", "in", "for", "and", "or", "my", "me", "it", "this", "that",
    "please", "open", "go", "click", "press", "show", "read", "turn", "tap", "select", "hit",
    "find", "then", "now",
];

fn words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() > 1 && !STOP.contains(w))
        .map(str::to_string)
        .collect()
}

/// laya-browser can be confidently wrong when the goal does not fit the window
/// (we measured 0.81 confidence on a wrong click), so a System 1 click must
/// share a content word with the goal.
pub fn grounded(goal: &str, label: &str) -> bool {
    let g = words(goal);
    words(label).iter().any(|w| {
        g.iter()
            .any(|x| x == w || x.trim_end_matches('s') == w || w.trim_end_matches('s') == x)
    })
}

/// System 0: for a short "open X" style command, if exactly one on-screen
/// element's label is made only of words from the command, click it. Costs
/// microseconds and is right far more often than a 2B model guessing.
pub fn lexical(goal: &str, els: &[Element]) -> Option<usize> {
    let g = words(goal);
    let lower = goal.to_lowercase();
    if g.is_empty() || g.len() > 3 || lower.contains(" and ") || lower.contains(" then ") {
        return None;
    }
    let hits: Vec<&Element> = els
        .iter()
        .filter(|e| {
            let l = words(&e.label);
            !l.is_empty()
                && l.len() <= 3
                && l.iter()
                    .all(|w| g.iter().any(|x| x == w || x.trim_end_matches('s') == w))
        })
        .collect();
    // Same label twice (a link and its heading) still counts as one target.
    let first = hits.first()?;
    hits.iter()
        .all(|e| words(&e.label) == words(&first.label))
        .then_some(first.id)
}

fn describe(a: &Action, els: &[Element]) -> String {
    let label = |id: &usize| {
        els.iter()
            .find(|e| e.id == *id)
            .map(|e| e.label.clone())
            .unwrap_or(format!("#{id}"))
    };
    match a {
        Action::ClickElement { id } => format!("click \u{201c}{}\u{201d}", label(id)),
        Action::FillElement { id, text } => format!(
            "type \u{201c}{text}\u{201d} into \u{201c}{}\u{201d}",
            label(id)
        ),
        Action::Click {
            x: Some(x),
            y: Some(y),
            ..
        } => format!("click at {:.0}%, {:.0}%", x * 100.0, y * 100.0),
        Action::Type { text } => format!("type \u{201c}{text}\u{201d}"),
        Action::Key { keys } => format!("press {keys}"),
        Action::Scroll { dy, .. } => format!(
            "scroll {} {}",
            if *dy > 0 { "down" } else { "up" },
            dy.abs()
        ),
        other => format!("{other:?}"),
    }
}

fn to_action(name: &str, a: &Value) -> Option<Action> {
    let int = |k: &str| {
        a[k].as_i64()
            .or_else(|| a[k].as_str().and_then(|s| s.parse().ok()))
    };
    let s = |k: &str| a[k].as_str().unwrap_or_default().to_string();
    Some(match name {
        "click_element" => Action::ClickElement {
            id: int("id")? as usize,
        },
        "type_into" => Action::FillElement {
            id: int("id")? as usize,
            text: s("text"),
        },
        "click_point" => Action::Click {
            x: Some(int("x")? as f64 / 1000.0),
            y: Some(int("y")? as f64 / 1000.0),
            button: Default::default(),
            count: 1,
        },
        "type_text" => Action::Type { text: s("text") },
        "press_keys" => Action::Key { keys: s("keys") },
        "scroll" => {
            let n = int("amount").unwrap_or(5).clamp(1, 15) as i32;
            Action::Scroll {
                dx: 0,
                dy: if a["direction"] == "up" { -n } else { n },
            }
        }
        _ => return None,
    })
}

fn element_list(els: &[Element], w: u32, h: u32) -> String {
    let lines: Vec<String> = els
        .iter()
        .take(90)
        .map(|e| {
            let (cx, cy) = (
                (e.x + e.w / 2) as f64 / w as f64 * 100.0,
                (e.y + e.h / 2) as f64 / h as f64 * 100.0,
            );
            format!("#{} {} \"{}\" ({cx:.0}%, {cy:.0}%)", e.id, e.role, e.label)
        })
        .collect();
    if lines.is_empty() {
        "(nothing readable: use the screenshot)".into()
    } else {
        lines.join("\n")
    }
}

/// Ask the optional laya-browser worker (engine/laya_worker.py) for one decision.
fn laya(page: &Value, goal: &str, history: &[Value]) -> Option<Value> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(3)))
        .http_status_as_error(false)
        .build()
        .new_agent();
    let mut r = agent
        .post("http://127.0.0.1:8791/decide")
        .header("Content-Type", "application/json")
        .send(json!({ "page": page, "goal": goal, "history": history }).to_string())
        .ok()?;
    serde_json::from_str(&r.body_mut().read_to_string().ok()?).ok()
}

fn perform(exec: &Executor, host: &dyn Host, a: &Action, els: &[Element]) -> Result<bool, String> {
    if let Some(reason) = input::risk(a, els) {
        if !host.confirm(format!("{} \u{2014} {reason}. Go ahead?", describe(a, els))) {
            host.event(Event::Log("note", "Cancelled by you.".into()));
            return Ok(false);
        }
    }
    exec.run(a, els).map(|_| true)
}

pub fn run(
    goal: &str,
    exec: &Executor,
    brain: &Brain,
    use_laya: bool,
    host: &dyn Host,
) -> Result<(), String> {
    let t0 = Instant::now();
    if let Some(a) = instant(goal) {
        perform(exec, host, &a, &[])?;
        host.event(Event::Log(
            "done",
            format!(
                "{} \u{b7} instant, {} ms",
                describe(&a, &[]),
                t0.elapsed().as_millis()
            ),
        ));
        return Ok(());
    }
    let epoch = platform::stop_epoch();
    let (mut history, mut laya_hist) = (vec![], vec![]);
    for _step in 0..8 {
        if host.cancelled() || platform::stop_epoch() != epoch {
            return Err("stopped".into());
        }
        let frame = observe::capture(1024, 70)?;
        let mut tree = observe::elements(platform::target(), 400, 150);
        if tree.elements.len() < 25 {
            // Chromium-based apps build their accessibility tree on the first
            // query; give it a moment and read again.
            std::thread::sleep(Duration::from_millis(400));
            tree = observe::elements(platform::target(), 400, 150);
        }
        if tree.elements.len() < 8 {
            if let Ok((lines, _)) = observe::ocr(&frame.full, tree.elements.len() + 1, 80) {
                tree.elements.extend(lines);
            }
        }
        let title = platform::target_title();
        let mut action = None;
        let mut how = String::new();
        if history.is_empty() {
            if let Some(id) = lexical(goal, &tree.elements) {
                let a = Action::ClickElement { id };
                if perform(exec, host, &a, &tree.elements)? {
                    host.event(Event::Log(
                        "system 0",
                        format!(
                            "{} \u{b7} matched on screen, {} ms",
                            describe(&a, &tree.elements),
                            t0.elapsed().as_millis()
                        ),
                    ));
                }
                return Ok(());
            }
        }
        if use_laya {
            let page = observe::laya_page(&title, &tree);
            if let Some(d) = laya(&page, goal, &laya_hist) {
                let conf = d["confidence"].as_f64().unwrap_or(0.0);
                let label = d["action"]["label"].as_str().unwrap_or_default();
                let id = d["action"]["node"].as_u64().map(|n| n as usize);
                if d["operation"] == "CLICK"
                    && conf >= 0.5
                    && grounded(goal, label)
                    && id.is_some_and(|i| tree.elements.iter().any(|e| e.id == i))
                {
                    action = Some(Action::ClickElement { id: id.unwrap() });
                    how = format!(
                        "laya {} ms \u{b7} {:.0}%",
                        d["latency_ms"].as_f64().unwrap_or(0.0) as u64,
                        conf * 100.0
                    );
                }
                laya_hist.push(json!({ "action": label, "kind": d["action"]["kind"], "text": Value::Null, "page_changed": true }));
            }
        }
        if action.is_none() {
            let list = element_list(&tree.elements, frame.width, frame.height);
            let (call, t) = brain.plan(goal, &frame.jpeg, &title, &list, &history)?;
            how = format!("LFM3 {} ms", t.total_ms as u64);
            host.event(Event::Model(t));
            if call.name == "done" {
                host.event(Event::Log(
                    "done",
                    format!(
                        "\u{2713} {}",
                        call.args["summary"].as_str().unwrap_or("done")
                    ),
                ));
                return Ok(());
            }
            action = to_action(&call.name, &call.args);
            if action.is_none() {
                return Err(format!("unknown tool {}", call.name));
            }
        }
        let a = action.unwrap();
        let what = describe(&a, &tree.elements);
        if history.last() == Some(&what) {
            host.event(Event::Log(
                "note",
                format!("Stopped: the model repeated \u{201c}{what}\u{201d}."),
            ));
            return Ok(());
        }
        if !perform(exec, host, &a, &tree.elements)? {
            return Ok(());
        }
        host.event(Event::Log(
            if how.starts_with("laya") {
                "system 1"
            } else {
                "done"
            },
            format!("{what} \u{b7} {how}"),
        ));
        history.push(what);
        std::thread::sleep(Duration::from_millis(600));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instant_commands() {
        assert!(matches!(
            instant("Scroll down."),
            Some(Action::Scroll { dy: 5, .. })
        ));
        assert!(
            matches!(instant("press ctrl plus t"), Some(Action::Key { ref keys }) if keys == "ctrl+t")
        );
        assert!(
            matches!(instant("Type Hello World."), Some(Action::Type { ref text }) if text == "Hello World")
        );
        assert!(instant("open the rust playground").is_none());
    }

    #[test]
    fn lexical_match() {
        let el = |id, label: &str| Element {
            id,
            label: label.into(),
            role: "link".into(),
            kind: "click".into(),
            x: 0,
            y: 0,
            w: 1,
            h: 1,
        };
        let els = [
            el(1, "New Tab"),
            el(2, "Playground"),
            el(3, "Rust Logo Rust"),
            el(4, "Install"),
        ];
        assert_eq!(lexical("Open the Rust Playground.", &els), Some(2));
        assert_eq!(
            lexical("Open a new tab and search for rust tutorials", &els),
            None
        );
        assert_eq!(lexical("Find the weather", &els), None);
    }

    #[test]
    fn grounding() {
        assert!(grounded("Open the Rust Playground.", "Playground"));
        assert!(!grounded("Open a new browser tab.", "Open Navigation"));
        assert!(grounded("Read the Rust blog", "Blog"));
    }
}
