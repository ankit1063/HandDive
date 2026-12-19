//! The agent loop. Fastest first, every action through the safety gate:
//!   instant keys / open-app-or-site  ->  exact on-screen match  ->
//!   laya-cua (what kind of step? done yet?)  ->  laya-browser (which element?)  ->
//!   LFM3-1.7B brain (answer, open, or act on the element list)  ->
//!   LFM3-Omni eyes (reads the screenshot itself).

use crate::brain::{Brain, Timing};
use crate::input::{self, Action, Executor};
use crate::observe::{self, Element};
use crate::{assist, ava, launch, laya, memory, overlay, platform, speech, sysinfo};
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
        Action::Launch { program, args } => {
            let app = std::path::Path::new(program)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            match args.last() {
                Some(a) => format!("open {a}"),
                None => format!("open {app}"),
            }
        }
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

/// True for a question or chat ("what's on my screen", "who are you") rather
/// than an instruction, so no on-screen word match fires on it.
pub fn is_question(text: &str) -> bool {
    let t = text.trim().to_lowercase();
    const Q: &[&str] = &[
        "what",
        "what's",
        "whats",
        "who",
        "who's",
        "why",
        "how",
        "when",
        "where",
        "which",
        "is ",
        "are ",
        "can you tell",
        "could you tell",
        "do you",
        "does ",
        "tell me",
        "explain",
        "hello",
        "hi ",
        "hey",
        "thank",
        "good morning",
        "good night",
    ];
    t.ends_with('?') || Q.iter().any(|q| t.starts_with(q)) || t == "hi"
}

/// Spoken answers stay short: the first two sentences.
pub fn two_sentences(t: &str) -> String {
    let mut out = String::new();
    let mut n = 0;
    for (i, c) in t.char_indices() {
        if matches!(c, '.' | '!' | '?') && t[i + 1..].starts_with(' ') {
            n += 1;
            if n == 2 {
                out = t[..=i].to_string();
                break;
            }
        }
    }
    if out.is_empty() {
        t.trim().to_string()
    } else {
        out
    }
}

/// A one-click instruction ("click Images", "tap the blue button").
pub fn single_click(goal: &str) -> bool {
    let t = goal.trim().to_lowercase();
    let n = t.split_whitespace().count();
    n <= 12
        && [
            "click ",
            "tap ",
            "select ",
            "press the ",
            "choose ",
            "hit the ",
        ]
        .iter()
        .any(|p| t.starts_with(p))
        && !t.contains(" and ")
        && !t.contains(" then ")
}

/// Worth a plan first: several actions in one request.
pub fn multi_step(goal: &str) -> bool {
    let t = goal.to_lowercase();
    !single_click(goal)
        && (t.contains(" and ") || t.contains(" then ") || t.matches(", ").count() >= 1)
}

/// "open the first result" / "click the second video": which one (0-based).
pub fn ordinal_result(goal: &str) -> Option<usize> {
    let t = goal.to_lowercase();
    if !["result", "link", "video", "search result"]
        .iter()
        .any(|w| t.contains(w))
    {
        return None;
    }
    [
        ("first", 0),
        ("top", 0),
        ("1st", 0),
        ("second", 1),
        ("2nd", 1),
        ("third", 2),
        ("3rd", 2),
    ]
    .iter()
    .find(|(w, _)| t.contains(&format!("{w} ")))
    .map(|(_, n)| *n)
}

/// The nth real result link on a results page: links with a real title,
/// below the page header, not the site's own menus.
pub fn pick_result(els: &[Element], n: usize, screen_h: u32) -> Option<usize> {
    const SKIP: &[&str] = &[
        "about this result",
        "google",
        "images",
        "videos",
        "news",
        "shopping",
        "sign in",
        "settings",
        "tools",
        "all",
        "maps",
        "more",
        "feedback",
        "next",
        "home",
        "shorts",
        "subscriptions",
        "search",
        "filters",
        "clear",
        "voice",
        "people also ask",
    ];
    let links: Vec<&Element> = els
        .iter()
        .filter(|e| e.role == "link" && e.label.chars().count() >= 12)
        .filter(|e| e.label.split_whitespace().count() >= 3)
        .filter(|e| e.y as f32 > screen_h as f32 * 0.22)
        .filter(|e| {
            let l = e.label.to_lowercase();
            !SKIP
                .iter()
                .any(|s| l == *s || (l.starts_with(&format!("{s} ")) && l.len() < 24))
                && !l.ends_with("- google search")
                && !l.contains("filter")
                && !l.contains("selected")
        })
        .collect();
    // Organic results carry their address ("https://site \u{203a} path"): those first.
    let organic: Vec<&Element> = links
        .iter()
        .copied()
        .filter(|e| e.label.contains("http") || e.label.contains(" \u{203a} "))
        .collect();
    let mut pool = if organic.len() > n { organic } else { links };
    pool.sort_by_key(|e| (e.y / 20, e.x));
    pool.get(n).map(|e| e.id)
}

/// A short text view of the screen for laya-cua (trained on <= 1,800 chars).
fn screen_text(title: &str, els: &[Element]) -> String {
    let mut s = format!("{title} window.");
    for e in els.iter().take(60) {
        if s.len() > 1700 {
            break;
        }
        s.push_str(&format!(" {} \"{}\";", e.role, e.label));
    }
    s
}

/// The element an action targets, if it has one.
fn target<'a>(a: &Action, els: &'a [Element]) -> Option<&'a Element> {
    match a {
        Action::ClickElement { id } | Action::FillElement { id, .. } => {
            els.iter().find(|e| e.id == *id)
        }
        _ => None,
    }
}

fn perform(exec: &Executor, host: &dyn Host, a: &Action, els: &[Element]) -> Result<bool, String> {
    if assist::yielding() {
        return Err("you have the mouse; I'm waiting".into());
    }
    if let Some(reason) = input::risk(a, els) {
        let q = format!("{} \u{2014} {reason}. Go ahead?", describe(a, els));
        assist::audit("held", &q);
        if let Some(e) = target(a, els) {
            overlay::reticle(
                e.x + e.w / 2,
                e.y + e.h / 2,
                overlay::Reticle::Gate,
                "HOLD FOR \u{1f44d}",
            );
            overlay::annotate(vec![(e.x, e.y, e.w, e.h, e.label.clone())], &q, 30.0);
        }
        speech::say(format!("Should I {}?", describe(a, els)));
        let yes = host.confirm(q.clone());
        overlay::clear_annotations();
        if !yes {
            assist::audit("cancelled", &q);
            host.event(Event::Log("note", "Cancelled by you.".into()));
            return Ok(false);
        }
    }
    let r = exec.run(a, els).map(|_| true);
    if let Err(e) = &r {
        assist::audit("failed", &format!("{}: {e}", describe(a, els)));
    }
    r
}

/// Before an on-screen step: ring the target and caption it. In "Show me"
/// mode this is all that happens, and the step is spoken instead of done.
/// Returns true when the step should be performed.
fn preview(a: &Action, els: &[Element], how: &str) -> bool {
    let what = describe(a, els);
    let verb = match a {
        Action::FillElement { .. } => "TYPE",
        Action::Key { .. } => "KEYS",
        Action::Scroll { .. } => "SCROLL",
        _ => "CLICK",
    };
    let source = how.split(' ').next().unwrap_or("");
    assist::set_intent(format!("{verb} \u{b7} {source}"));
    if let Some(e) = target(a, els) {
        overlay::annotate(
            vec![(e.x, e.y, e.w, e.h, format!("{verb} \u{b7} {source}"))],
            what.clone(),
            2.5,
        );
        if assist::mode() == assist::Mode::ShowMe {
            overlay::reticle(
                e.x + e.w / 2,
                e.y + e.h / 2,
                overlay::Reticle::Agent,
                "SHOW ME",
            );
            overlay::annotate(
                vec![(e.x, e.y, e.w, e.h, format!("here \u{b7} {source}"))],
                format!("Show me: {what}"),
                8.0,
            );
            speech::say(format!("{what}. It's here, I've circled it."));
            return false;
        }
    } else if assist::mode() == assist::Mode::ShowMe {
        overlay::caption(format!("Show me: {what}"), 6.0);
        speech::say(format!("Next step: {what}."));
        return false;
    }
    true
}

fn finish(host: &dyn Host, kind: &'static str, spoken: &str, log: String) {
    remember(format!("HandDive: {spoken}"));
    memory::message("handdive", "assistant", spoken);
    host.event(Event::Log(kind, log));
    speech::say(spoken);
}

/// The last few exchanges, voice or typed, so a follow-up ("now open the
/// second one") keeps its context.
static RECENT: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

pub fn remember(line: String) {
    let mut r = RECENT.lock().unwrap();
    if r.len() >= 8 {
        r.pop_front();
    }
    r.push_back(line);
}

fn recent() -> String {
    // The shared long-term memory first (PostgreSQL), then this session's.
    if let Some(lines) = memory::recent(10) {
        if !lines.is_empty() {
            return lines.join("\n");
        }
    }
    let r = RECENT.lock().unwrap();
    if r.is_empty() {
        "(none)".into()
    } else {
        r.iter().cloned().collect::<Vec<_>>().join("\n")
    }
}

/// Delta watching: the last observation, reused when neither the window nor
/// the pixels changed, so the UI tree walk and OCR only run on real change.
static OBS: std::sync::Mutex<Option<(isize, Vec<u8>, observe::Tree)>> = std::sync::Mutex::new(None);

fn observe_window(frame: &observe::Frame, fp: &[u8]) -> (observe::Tree, bool) {
    let hwnd = platform::target();
    if let Some((h, f, t)) = OBS.lock().unwrap().as_ref() {
        if *h == hwnd && observe::changed(f, fp) < 0.002 {
            return (t.clone(), true);
        }
    }
    let mut tree = observe::elements(hwnd, 400, 150);
    if tree.elements.len() < 25 {
        // Chromium-based apps build their accessibility tree on the first
        // query; give it a moment and read again.
        std::thread::sleep(Duration::from_millis(400));
        tree = observe::elements(hwnd, 400, 150);
    }
    if tree.elements.len() < 8 {
        if let Ok((lines, _)) = observe::ocr(&frame.full, tree.elements.len() + 1, 80) {
            tree.elements.extend(lines);
        }
    }
    *OBS.lock().unwrap() = Some((hwnd, fp.to_vec(), tree.clone()));
    (tree, false)
}

/// "open YouTube and search for lofi": the search belongs to the site just
/// opened, not to Google.
fn in_site(first: &str, rest: &str) -> String {
    let f = first.to_lowercase();
    let r = rest
        .trim_end_matches(" in the search box")
        .trim_end_matches(" in the search bar")
        .trim_end_matches(" there");
    let q = r
        .strip_prefix("search for ")
        .or_else(|| r.strip_prefix("search "));
    for site in ["youtube", "amazon", "github", "wikipedia"] {
        if f.contains(site) {
            if let Some(q) = q {
                return format!("search {site} for {q}");
            }
        }
    }
    r.to_string()
}

/// "open chrome and search for rust jobs on linkedin": the first part is
/// instant, so it runs at once while the rest is planned.
fn quick_prefix(goal: &str) -> Option<(String, String)> {
    let g = goal.trim().trim_end_matches(['.', '!', '?']);
    for sep in [", and then ", " and then ", ", then ", " then ", " and "] {
        if let Some((a, b)) = g.split_once(sep) {
            if launch::parse(a).is_some() && !b.trim().is_empty() {
                return Some((a.trim().to_string(), in_site(a, b.trim())));
            }
        }
    }
    None
}

/// Ava's face follows what happens (no-op when she is hidden).
pub fn feel(kind: &str) {
    // Moods and gestures only: TalkingHead's emoji expressions include winks
    // and squints that read as her closing one eye mid-sentence.
    use serde_json::json as j;
    match kind {
        "thinking" => ava::cmd(j!({ "mood": "neutral" })),
        "happy" => ava::cmd(j!({ "mood": "happy" })),
        "done" => {
            ava::cmd(j!({ "mood": "happy" }));
            ava::cmd(j!({ "gesture": "thumbup" }));
        }
        "wave" => ava::cmd(j!({ "gesture": "handup" })),
        "sorry" => {
            // Something went wrong: she looks unhappy, shrugs and takes off her glasses.
            ava::cmd(j!({ "mood": "sad" }));
            ava::cmd(j!({ "gesture": "shrug" }));
            ava::cmd(j!({ "glasses": false }));
            std::thread::spawn(|| {
                std::thread::sleep(Duration::from_secs(5));
                ava::cmd(j!({ "glasses": true }));
                ava::cmd(j!({ "mood": "neutral" }));
            });
        }
        _ => ava::cmd(j!({ "mood": "neutral" })),
    }
}

/// What a launch should look like on screen, for the spoken confirmation.
fn launch_name(a: &Action) -> String {
    match a {
        Action::Launch { program, args } => {
            let last = args
                .iter()
                .rev()
                .find(|a| !a.starts_with("--"))
                .cloned()
                .unwrap_or_default();
            if last.contains("MyComputerFolder") {
                "This PC".into()
            } else if last.contains("search_query=")
                || last.contains("search?q=")
                || last.contains("/s?k=")
            {
                "the search".into()
            } else if let Some(host) = last
                .strip_prefix("https://")
                .map(|r| r.split('/').next().unwrap_or(r))
            {
                host.trim_start_matches("www.")
                    .split('.')
                    .next()
                    .unwrap_or(host)
                    .to_string()
            } else if let Some(sh) = last.strip_prefix("shell:") {
                sh.to_string()
            } else if last.starts_with("ms-settings") {
                "Settings".into()
            } else {
                std::path::Path::new(if last.is_empty() { program } else { &last })
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default()
            }
        }
        _ => String::new(),
    }
}

/// Did something open? A new or retitled foreground window within 6 s.
fn verify_opened(before: (isize, String)) -> bool {
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(6) {
        std::thread::sleep(Duration::from_millis(250));
        let now = (platform::target(), platform::target_title());
        if now != before && !now.1.is_empty() {
            return true;
        }
    }
    false
}

/// Open something and only then say it is done.
fn open_verified(
    exec: &Executor,
    host: &dyn Host,
    a: &Action,
    t0: Instant,
) -> Result<bool, String> {
    let name = launch_name(a);
    speech::say(format!("Opening {name}."));
    let before = (platform::target(), platform::target_title());
    if !perform(exec, host, a, &[])? {
        return Ok(false);
    }
    if exec.dry_run || verify_opened(before) {
        feel("done");
        finish(
            host,
            "done",
            &format!("Done, {name} is open."),
            format!(
                "{} \u{b7} verified open, {} ms",
                describe(a, &[]),
                t0.elapsed().as_millis()
            ),
        );
        Ok(true)
    } else {
        feel("sorry");
        memory::lesson(
            &describe(a, &[]),
            &format!(
                "{} did not open a window this way; try opening it from the Start menu or by its site.",
                name
            ),
        );
        memory::action(
            &describe(a, &[]),
            &describe(a, &[]),
            false,
            "no window appeared",
        );
        finish(
            host,
            "note",
            &format!("Sorry, I could not see {name} open."),
            format!("{} \u{b7} no new window appeared", describe(a, &[])),
        );
        Ok(false)
    }
}

/// Steps that need no model: keys, PC questions, new folders, opening things.
/// Returns None when the command is not one of them.
fn quick(
    goal: &str,
    exec: &Executor,
    host: &dyn Host,
    t0: Instant,
) -> Option<Result<bool, String>> {
    if let Some(a) = instant(goal) {
        let r = perform(exec, host, &a, &[]);
        host.event(Event::Log(
            "done",
            format!(
                "{} \u{b7} instant, {} ms",
                describe(&a, &[]),
                t0.elapsed().as_millis()
            ),
        ));
        return Some(r);
    }
    if let Some((answer, open)) = sysinfo::parse(goal) {
        feel("happy");
        finish(host, "says", &answer, answer.clone());
        if let Some(a) = open {
            let before = (platform::target(), platform::target_title());
            if let Err(e) = perform(exec, host, &a, &[]) {
                return Some(Err(e));
            }
            if !exec.dry_run && !verify_opened(before) {
                host.event(Event::Log(
                    "note",
                    format!("{} did not appear", launch_name(&a)),
                ));
            }
        }
        return Some(Ok(true));
    }
    if let Some(path) = launch::new_folder(goal) {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let place = path
            .parent()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if !exec.dry_run {
            if let Err(e) = std::fs::create_dir_all(&path) {
                feel("sorry");
                finish(
                    host,
                    "note",
                    "Sorry, I could not make that folder.",
                    format!("new folder: {e}"),
                );
                return Some(Ok(false));
            }
        }
        let made = exec.dry_run || path.is_dir();
        if made {
            let _ = perform(
                exec,
                host,
                &Action::Launch {
                    program: "explorer.exe".into(),
                    args: vec![path.to_string_lossy().into()],
                },
                &[],
            );
            feel("done");
            finish(
                host,
                "done",
                &format!("Done. I made a folder called {name} in {place}, and opened it."),
                format!(
                    "created {} \u{b7} {} ms",
                    path.display(),
                    t0.elapsed().as_millis()
                ),
            );
        }
        return Some(Ok(made));
    }
    if let Some(a) = launch::parse(goal) {
        return Some(open_verified(exec, host, &a, t0));
    }
    None
}

/// "open my computer and create a new folder": two quick steps, in order.
fn split_steps(goal: &str) -> Option<Vec<String>> {
    let g = goal.trim().trim_end_matches(['.', '!', '?']);
    for sep in [
        ", and then ",
        " and then ",
        ", then ",
        " then ",
        ", and ",
        " and ",
    ] {
        if let Some((a, b)) = g.split_once(sep) {
            let quickish = |s: &str| {
                instant(s).is_some()
                    || launch::parse(s).is_some()
                    || launch::new_folder(s).is_some()
                    || sysinfo::parse(s).is_some()
            };
            let b = in_site(a, b.trim());
            if quickish(a) && quickish(&b) {
                return Some(vec![a.trim().to_string(), b]);
            }
        }
    }
    None
}

pub fn run(
    goal: &str,
    exec: &Executor,
    brain: &Brain,
    use_laya: bool,
    host: &dyn Host,
) -> Result<(), String> {
    let t0 = Instant::now();
    remember(format!("User: {goal}"));
    memory::message("handdive", "user", goal);
    let low = goal.trim().to_lowercase();
    if ["hi", "hello", "hey"].iter().any(|w| {
        low == *w || low.starts_with(&format!("{w} ")) || low.starts_with(&format!("{w},"))
    }) {
        feel("wave");
    }
    if let Some(steps) = split_steps(goal) {
        for st in steps {
            if let Some(r) = quick(&st, exec, host, t0) {
                if !r? {
                    break;
                }
                std::thread::sleep(Duration::from_millis(800));
            }
        }
        return Ok(());
    }
    // Barge-in friendly: an instant first part runs now, the rest is planned.
    let rest;
    let goal = match quick_prefix(goal) {
        Some((first, more)) => {
            if let Some(r) = quick(&first, exec, host, t0) {
                if !r? {
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(1200));
            }
            rest = more;
            rest.as_str()
        }
        None => goal,
    };
    if let Some(r) = quick(goal, exec, host, t0) {
        return r.map(|_| ());
    }
    feel("thinking");
    let question = is_question(goal);
    let mind = Brain::mind_installed();
    // laya loads in ~10 s; never make a command wait for it. Start it now and
    // use it from the next command on.
    let laya_live = use_laya && !question && laya::installed() && {
        if !laya::running() {
            std::thread::spawn(|| {
                let _ = laya::ensure();
            });
            false
        } else {
            true
        }
    };
    let epoch = platform::stop_epoch();
    let (mut history, mut laya_hist): (Vec<String>, Vec<Value>) = (vec![], vec![]);
    let mut look: Option<String> = None;
    let mut plan = String::new();
    let mut result_wait = 0;
    // Reliability: fresh frame after every step, "did it change?", "is the
    // window still the one we planned on?", and "did you take the mouse?".
    let mut prev_fp: Option<Vec<u8>> = None;
    let mut still = 0;
    let mut our_cursor: Option<(i32, i32)> = None;
    for _step in 0..8 {
        if host.cancelled() || platform::stop_epoch() != epoch {
            return Err("stopped".into());
        }
        if let (Some((x0, y0)), Ok((x, y))) = (our_cursor, exec.cursor()) {
            if (x - x0).abs() + (y - y0).abs() > 60 && !platform::hand_moved_within(800) {
                finish(
                    host,
                    "note",
                    "Paused. You moved the mouse.",
                    "Paused: you moved the mouse, so I stopped.".into(),
                );
                return Ok(());
            }
        }
        let frame = observe::capture(1024, 70)?;
        let fp = observe::fingerprint(&frame.full);
        if let (Some(p), Some(last)) = (&prev_fp, history.last_mut()) {
            if observe::changed(p, &fp) < 0.004 {
                still += 1;
                last.push_str(" (nothing visible changed)");
                if still >= 2 {
                    finish(
                        host,
                        "note",
                        "The screen is not changing, so I stopped.",
                        "Stopped: two steps in a row changed nothing on screen.".into(),
                    );
                    return Ok(());
                }
            } else {
                still = 0;
            }
        }
        let planned_on = platform::target();
        let (tree, reused) = observe_window(&frame, &fp);
        prev_fp = Some(fp);
        let _ = reused;
        let title = platform::target_title();
        let mut action = None;
        let mut how = String::new();
        // "open the first result": wait for the results to load (up to ~3 s), then pick.
        if history.is_empty() && !question && result_wait < 4 {
            if let Some(n) = ordinal_result(goal) {
                if pick_result(&tree.elements, n, frame.height).is_none() {
                    result_wait += 1;
                    *OBS.lock().unwrap() = None;
                    std::thread::sleep(Duration::from_millis(800));
                    continue;
                }
            }
        }
        if history.is_empty() && !question {
            if let Some(id) =
                ordinal_result(goal).and_then(|n| pick_result(&tree.elements, n, frame.height))
            {
                let a = Action::ClickElement { id };
                if preview(&a, &tree.elements, "results")
                    && perform(exec, host, &a, &tree.elements)?
                {
                    feel("done");
                    finish(
                        host,
                        "done",
                        "Opened it.",
                        format!(
                            "{} \u{b7} picked the result, {} ms",
                            describe(&a, &tree.elements),
                            t0.elapsed().as_millis()
                        ),
                    );
                }
                return Ok(());
            }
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
        // Think first: one short plan for a multi-step task, reused by every step.
        if history.is_empty() && plan.is_empty() && mind && !question && multi_step(goal) {
            let list = element_list(&tree.elements, frame.width, frame.height);
            if let Ok((p, t)) = brain.reason(goal, &title, &list) {
                // Keep the numbered steps only (small models add notes).
                let p: String = p
                    .lines()
                    .filter(|l| {
                        l.trim_start()
                            .chars()
                            .next()
                            .is_some_and(|c| c.is_ascii_digit())
                    })
                    .take(4)
                    .collect::<Vec<_>>()
                    .join("\n");
                host.event(Event::Log(
                    "plan",
                    format!("{} \u{b7} {} ms", p.replace('\n', "  "), t.total_ms as u64),
                ));
                plan = p;
            }
        }
        // laya-cua: what kind of step comes next, and are we done already?
        let mut hint = "none".to_string();
        let route = if laya_live {
            laya::route(goal, &screen_text(&title, &tree.elements), &history)
        } else {
            None
        };
        if let Some(r) = &route {
            hint = format!("{} (task done {:.0}%)", r.action_type, r.task_done * 100.0);
            if !history.is_empty() && (r.task_done > 0.85 || r.action_type == "done") {
                finish(
                    host,
                    "done",
                    "Done.",
                    format!(
                        "\u{2713} laya-cua: task looks done \u{b7} {} ms",
                        r.ms as u64
                    ),
                );
                return Ok(());
            }
        }
        let wants_click = route
            .as_ref()
            .is_none_or(|r| matches!(r.action_type.as_str(), "click" | "type"));
        if laya_live && wants_click && look.is_none() {
            let page = observe::laya_page(&title, &tree);
            if let Some(d) = laya::decide(&page, goal, &laya_hist) {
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
                        "laya-browser {} ms \u{b7} {:.0}%",
                        d["latency_ms"].as_f64().unwrap_or(0.0) as u64,
                        conf * 100.0
                    );
                }
                laya_hist.push(json!({ "action": label, "kind": d["action"]["kind"], "text": Value::Null, "page_changed": true }));
            }
        }
        let list = element_list(&tree.elements, frame.width, frame.height);
        // LFM3-1.7B, the brain: answer, open something, or act on the element list.
        if action.is_none() && mind && look.is_none() {
            let lessons = memory::lessons_for(goal);
            let context = format!(
                "{hint}\nPlan: {}\nLessons from past mistakes on similar tasks: {}\nRecent conversation:\n{}",
                if plan.is_empty() { "(none)" } else { &plan },
                if lessons.is_empty() {
                    "(none)".to_string()
                } else {
                    lessons.join("; ")
                },
                recent()
            );
            match brain.think(goal, &title, &list, &context, &history, question) {
                Ok((call, t)) => {
                    host.event(Event::Model(t.clone()));
                    let s = |k: &str| call.args[k].as_str().unwrap_or_default().to_string();
                    match call.name.as_str() {
                        "answer" => {
                            feel("happy");
                            let text = two_sentences(&s("text"));
                            finish(host, "says", &text, text.clone());
                            return Ok(());
                        }
                        "done" => {
                            feel("done");
                            let text = s("summary");
                            let text = if text.is_empty() {
                                "Done.".into()
                            } else {
                                text
                            };
                            finish(host, "done", &text, format!("\u{2713} {text}"));
                            return Ok(());
                        }
                        "look" => look = Some(s("what")),
                        name => {
                            action = launch::tool(name, &call.args)
                                .or_else(|| to_action(name, &call.args));
                            how = format!("LFM3-1.7B {} ms", t.total_ms as u64);
                            if action.is_none() {
                                look = Some(goal.to_string());
                            }
                        }
                    }
                }
                Err(e) => host.event(Event::Log(
                    "note",
                    format!("LFM3-1.7B: {e}; using LFM3-Omni"),
                )),
            }
        }
        // A question the brain could not answer from the element list: the
        // eyes look at the screenshot and answer in words.
        if action.is_none() && question {
            let (text, t) = brain.describe(goal, &frame.jpeg, &title)?;
            host.event(Event::Model(t));
            let text = if text.is_empty() {
                "I am not sure.".to_string()
            } else {
                two_sentences(&text)
            };
            finish(host, "says", &text, text.clone());
            return Ok(());
        }
        // LFM3-Omni, the eyes: reads the screenshot itself.
        if action.is_none() {
            let g = match &look {
                Some(w) if w != goal => format!("{goal} (look for: {w})"),
                _ => goal.to_string(),
            };
            let (call, t) = brain.plan(&g, &frame.jpeg, &title, &list, &history)?;
            how = format!("LFM3-Omni {} ms", t.total_ms as u64);
            host.event(Event::Model(t));
            look = None;
            if call.name == "done" {
                let text = call.args["summary"].as_str().unwrap_or("done").to_string();
                finish(host, "done", &text, format!("\u{2713} {text}"));
                return Ok(());
            }
            action = to_action(&call.name, &call.args);
            if action.is_none() {
                return Err(format!("unknown tool {}", call.name));
            }
        }
        let a = action.unwrap();
        let what = describe(&a, &tree.elements);
        let by_element = matches!(a, Action::ClickElement { .. } | Action::FillElement { .. });
        if by_element && platform::target() != planned_on {
            // Stale: another window came forward while we were planning.
            host.event(Event::Log(
                "note",
                "The window changed; looking again.".into(),
            ));
            prev_fp = None;
            continue;
        }
        if history.last().is_some_and(|h| h.starts_with(what.as_str())) {
            memory::lesson(
                goal,
                &format!(
                    "Repeating \u{201c}{what}\u{201d} did not finish this task; try a different element, a keyboard shortcut, or open the page directly."
                ),
            );
            host.event(Event::Log(
                "note",
                format!("Stopped: the model repeated \u{201c}{what}\u{201d}."),
            ));
            return Ok(());
        }
        if matches!(a, Action::Launch { .. }) {
            // Opening something: say it, do it, check it, then say done.
            let ok = open_verified(exec, host, &a, t0)?;
            if !ok || question || history.is_empty() && goal.split_whitespace().count() <= 6 {
                return Ok(());
            }
            history.push(what);
            std::thread::sleep(Duration::from_millis(1200));
            continue;
        }
        if !preview(&a, &tree.elements, &how) {
            host.event(Event::Log(
                "system 0",
                format!("show me: {what} \u{b7} {how}"),
            ));
            return Ok(()); // "Show me" teaches one step at a time
        }
        let done = perform(exec, host, &a, &tree.elements)?;
        overlay::hide_reticle();
        if !done {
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
        our_cursor = exec.cursor().ok();
        // "click the Images link": one grounded click is the whole task.
        if single_click(goal) && matches!(a, Action::ClickElement { .. }) {
            // Done only if the click visibly did something.
            std::thread::sleep(Duration::from_millis(700));
            let changed = observe::capture(1024, 70)
                .map(|f| {
                    observe::changed(
                        prev_fp.as_deref().unwrap_or(&[]),
                        &observe::fingerprint(&f.full),
                    ) >= 0.004
                })
                .unwrap_or(true);
            if changed {
                feel("done");
                speech::say("Done.");
            } else {
                feel("sorry");
                speech::say("I clicked it, but nothing changed on screen.");
                memory::lesson(
                    goal,
                    &format!(
                        "Clicking \u{201c}{what}\u{201d} changed nothing on screen; that element is probably not the right target."
                    ),
                );
            }
            return Ok(());
        }
        memory::action(goal, &what, true, &how);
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
    fn screen_change() {
        let a = image::RgbaImage::from_pixel(64, 36, image::Rgba([20, 20, 20, 255]));
        let mut b = a.clone();
        for x in 0..32 {
            for y in 0..18 {
                b.put_pixel(x, y, image::Rgba([240, 240, 240, 255]));
            }
        }
        let (fa, fb) = (observe::fingerprint(&a), observe::fingerprint(&b));
        assert_eq!(observe::changed(&fa, &fa), 0.0);
        assert!(observe::changed(&fa, &fb) > 0.2);
    }

    #[test]
    fn searches_stay_on_the_site() {
        let (a, b) =
            quick_prefix("open youtube and then search for lofi music in the search box").unwrap();
        assert_eq!(a, "open youtube");
        assert_eq!(b, "search youtube for lofi music");
    }

    #[test]
    fn picks_the_first_real_result() {
        let el = |id, role: &str, label: &str, y| Element {
            id,
            label: label.into(),
            role: role.into(),
            kind: "click".into(),
            x: 100,
            y,
            w: 300,
            h: 20,
        };
        let els = [
            el(1, "link", "Images", 120),
            el(2, "link", "rust books - Google Search", 40),
            el(3, "link", "The Rust Programming Language - the book", 400),
            el(4, "link", "About this result", 410),
            el(5, "link", "Rust in Action by Tim McNamara", 520),
            el(
                6,
                "link",
                "The Rust Book Rust Documentation https://doc.rust-lang.org \u{203a} book",
                900,
            ),
        ];
        assert_eq!(ordinal_result("open the first result"), Some(0));
        assert_eq!(pick_result(&els, 0, 1080), Some(6));
        assert_eq!(pick_result(&els, 1, 1080), Some(5));
        assert_eq!(ordinal_result("open youtube"), None);
    }

    #[test]
    fn short_answers() {
        assert_eq!(two_sentences("One. Two. Three."), "One. Two.");
        assert_eq!(two_sentences("Just one"), "Just one");
    }

    #[test]
    fn one_click_goals() {
        assert!(single_click("Click the Images link."));
        assert!(single_click(
            "click on the Images link at the top right corner"
        ));
        assert!(multi_step("search for cats and open the first video"));
        assert!(!multi_step(
            "click on the Images link at the top right corner"
        ));
        assert!(!single_click("click images and then open the first one"));
        assert!(!single_click("open youtube"));
    }

    #[test]
    fn questions() {
        assert!(is_question("What is the capital of France?"));
        assert!(is_question("how are you"));
        assert!(!is_question("Open the Rust playground"));
    }

    #[test]
    fn grounding() {
        assert!(grounded("Open the Rust Playground.", "Playground"));
        assert!(!grounded("Open a new browser tab.", "Open Navigation"));
        assert!(grounded("Read the Rust blog", "Blog"));
    }
}
