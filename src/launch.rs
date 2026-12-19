//! Opening apps, folders and web pages without a model: "open chrome",
//! "open my computer", "search youtube for lofi", "go to github.com".
//! Programs are started directly (never through `cmd`), so spoken text can
//! never become a shell command.

use crate::input::Action;
use std::path::PathBuf;

fn env(k: &str) -> String {
    std::env::var(k).unwrap_or_default()
}

/// Google Chrome's chrome.exe, if installed (machine-wide or per user).
pub fn chrome() -> Option<PathBuf> {
    [
        format!(
            r"{}\Google\Chrome\Application\chrome.exe",
            env("ProgramFiles")
        ),
        format!(
            r"{}\Google\Chrome\Application\chrome.exe",
            env("ProgramFiles(x86)")
        ),
        format!(
            r"{}\Google\Chrome\Application\chrome.exe",
            env("LOCALAPPDATA")
        ),
    ]
    .into_iter()
    .map(PathBuf::from)
    .find(|p| p.exists())
}

fn edge() -> Option<PathBuf> {
    [
        format!(
            r"{}\Microsoft\Edge\Application\msedge.exe",
            env("ProgramFiles(x86)")
        ),
        format!(
            r"{}\Microsoft\Edge\Application\msedge.exe",
            env("ProgramFiles")
        ),
    ]
    .into_iter()
    .map(PathBuf::from)
    .find(|p| p.exists())
}

/// Open `url` in Chrome (or the default browser when Chrome is missing).
pub fn browse(url: &str, extra: &[&str]) -> Action {
    let mut args: Vec<String> = vec![];
    // Optional: a separate Chrome profile for automation (HANDDIVE_CHROME_PROFILE=<folder>).
    if let Ok(p) = std::env::var("HANDDIVE_CHROME_PROFILE") {
        args.push(format!("--user-data-dir={p}"));
        args.push("--no-first-run".into());
    }
    args.extend(extra.iter().map(|s| s.to_string()));
    match chrome() {
        Some(c) => {
            if !url.is_empty() {
                args.push(url.to_string());
            }
            Action::Launch {
                program: c.to_string_lossy().into(),
                args,
            }
        }
        None => Action::Launch {
            program: "explorer.exe".into(),
            args: vec![if url.is_empty() {
                "https://www.google.com".into()
            } else {
                url.into()
            }],
        },
    }
}

pub fn encode(q: &str) -> String {
    let mut s = String::new();
    for b in q.trim().bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                s.push(b as char)
            }
            b' ' => s.push('+'),
            _ => s.push_str(&format!("%{b:02X}")),
        }
    }
    s
}

const SITES: &[(&[&str], &str)] = &[
    (&["youtube", "you tube"], "https://www.youtube.com"),
    (&["gmail", "my email", "my mail"], "https://mail.google.com"),
    (&["google"], "https://www.google.com"),
    (&["github"], "https://github.com"),
    (&["google maps", "maps"], "https://maps.google.com"),
    (&["google drive", "drive"], "https://drive.google.com"),
    (&["chatgpt", "chat gpt"], "https://chatgpt.com"),
    (&["claude"], "https://claude.ai"),
    (&["whatsapp", "whatsapp web"], "https://web.whatsapp.com"),
    (&["netflix"], "https://www.netflix.com"),
    (&["amazon"], "https://www.amazon.in"),
    (&["wikipedia"], "https://www.wikipedia.org"),
    (&["hugging face", "huggingface"], "https://huggingface.co"),
    (&["linkedin", "linked in"], "https://www.linkedin.com"),
    (&["twitter", "x.com"], "https://x.com"),
    (&["instagram"], "https://www.instagram.com"),
    (&["reddit"], "https://www.reddit.com"),
];

/// Known apps and system places by spoken name.
fn app(name: &str) -> Option<Action> {
    let shell = |arg: &str| Action::Launch {
        program: "explorer.exe".into(),
        args: vec![arg.into()],
    };
    let exe = |p: &str| Action::Launch {
        program: p.into(),
        args: vec![],
    };
    Some(match name {
        "chrome" | "google chrome" | "browser" | "the browser" | "a browser" => browse("", &[]),
        "new chrome window" | "new window" | "chrome window" => browse("", &["--new-window"]),
        "incognito" | "incognito window" | "private window" | "chrome incognito" => {
            browse("", &["--incognito"])
        }
        "edge" | "microsoft edge" => exe(&edge()?.to_string_lossy()),
        "my computer" | "this pc" | "computer" | "my pc" | "this computer" | "the computer"
        | "my laptop" | "this laptop" | "drives" | "my drives" => shell("shell:MyComputerFolder"),
        "file explorer" | "explorer" | "files" | "my files" | "file manager"
        | "windows explorer" => exe("explorer.exe"),
        "downloads" | "my downloads" | "downloads folder" => shell("shell:Downloads"),
        "documents" | "my documents" | "documents folder" => shell("shell:Personal"),
        "desktop folder" => shell("shell:Desktop"),
        "pictures" | "my pictures" | "photos folder" => shell("shell:My Pictures"),
        "recycle bin" | "trash" => shell("shell:RecycleBinFolder"),
        "control panel" => exe("control.exe"),
        "settings" | "windows settings" => shell("ms-settings:"),
        "wifi settings" | "wi-fi settings" | "network settings" => {
            shell("ms-settings:network-wifi")
        }
        "bluetooth" | "bluetooth settings" => shell("ms-settings:bluetooth"),
        "display settings" => shell("ms-settings:display"),
        "sound settings" => shell("ms-settings:sound"),
        "notepad" => exe("notepad.exe"),
        "calculator" | "calc" => exe("calc.exe"),
        "paint" => exe("mspaint.exe"),
        "task manager" => exe("taskmgr.exe"),
        "terminal" | "windows terminal" => exe("wt.exe"),
        "snipping tool" | "screenshot tool" => shell("ms-screenclip:"),
        "camera" | "camera app" => shell("microsoft.windows.camera:"),
        "store" | "microsoft store" => shell("ms-windows-store:"),
        "calendar" => shell("outlookcal:"),
        _ => return None,
    })
}

fn looks_like_domain(s: &str) -> bool {
    let s = s.trim_end_matches('/');
    !s.contains(' ')
        && s.contains('.')
        && s.rsplit('.').next().is_some_and(|tld| {
            (2..=6).contains(&tld.len()) && tld.chars().all(|c| c.is_ascii_alphabetic())
        })
}

fn url_for(s: &str) -> String {
    if s.starts_with("http://") || s.starts_with("https://") {
        s.to_string()
    } else {
        format!("https://{s}")
    }
}

/// A spoken "open / search / go to" command, if it is one.
pub fn parse(text: &str) -> Option<Action> {
    let t = text
        .trim()
        .trim_end_matches(['.', '!', '?'])
        .to_lowercase()
        .replace(" dot com", ".com")
        .replace(" dot ", ".");
    let t = t.strip_prefix("please ").unwrap_or(&t).trim();
    let t = t.strip_prefix("can you ").unwrap_or(t).trim();

    for (pre, site) in [
        (
            "search youtube for ",
            "https://www.youtube.com/results?search_query=",
        ),
        (
            "search on youtube for ",
            "https://www.youtube.com/results?search_query=",
        ),
        (
            "youtube search ",
            "https://www.youtube.com/results?search_query=",
        ),
        ("search amazon for ", "https://www.amazon.in/s?k="),
        ("search github for ", "https://github.com/search?q="),
        (
            "search wikipedia for ",
            "https://en.wikipedia.org/w/index.php?search=",
        ),
    ] {
        if let Some(q) = t.strip_prefix(pre) {
            return Some(browse(&format!("{site}{}", encode(q)), &[]));
        }
    }
    if let Some(q) = t
        .strip_prefix("play ")
        .and_then(|r| r.strip_suffix(" on youtube"))
    {
        return Some(browse(
            &format!("https://www.youtube.com/results?search_query={}", encode(q)),
            &[],
        ));
    }
    for pre in [
        "search google for ",
        "google search ",
        "search the web for ",
        "search for ",
        "google ",
        "look up ",
    ] {
        if let Some(q) = t.strip_prefix(pre) {
            if !q.is_empty() {
                return Some(browse(
                    &format!("https://www.google.com/search?q={}", encode(q)),
                    &[],
                ));
            }
        }
    }
    for pre in ["go to ", "navigate to ", "visit "] {
        if let Some(rest) = t.strip_prefix(pre) {
            if looks_like_domain(rest) {
                return Some(browse(&url_for(rest), &[]));
            }
            if let Some((_, u)) = SITES.iter().find(|(n, _)| n.contains(&rest)) {
                return Some(browse(u, &[]));
            }
        }
    }
    for pre in ["open ", "launch ", "start ", "show "] {
        if let Some(rest) = t.strip_prefix(pre) {
            let rest = rest.trim();
            let rest = rest
                .strip_suffix(" in chrome")
                .or_else(|| rest.strip_suffix(" on chrome"))
                .unwrap_or(rest);
            let bare = rest
                .strip_prefix("the ")
                .or_else(|| rest.strip_prefix("a "))
                .unwrap_or(rest);
            if let Some(a) = app(bare) {
                return Some(a);
            }
            if looks_like_domain(bare) {
                return Some(browse(&url_for(bare), &[]));
            }
            if let Some((_, u)) = SITES.iter().find(|(n, _)| n.contains(&bare)) {
                return Some(browse(u, &[]));
            }
        }
    }
    None
}

fn known_folder(where_: &str) -> Option<PathBuf> {
    let home = PathBuf::from(env("USERPROFILE"));
    let pick = |names: &[&str]| -> Option<PathBuf> {
        // OneDrive moves Desktop/Documents; prefer the folder that exists.
        names
            .iter()
            .flat_map(|n| [home.join("OneDrive").join(n), home.join(n)])
            .find(|p| p.is_dir())
    };
    Some(match where_ {
        w if w.contains("download") => pick(&["Downloads"])?,
        w if w.contains("document") => pick(&["Documents"])?,
        w if w.contains("picture") || w.contains("photo") => pick(&["Pictures"])?,
        w if w.contains("music") => pick(&["Music"])?,
        w if w.contains("video") => pick(&["Videos"])?,
        _ => pick(&["Desktop"])?,
    })
}

/// "create a new folder called Projects on the desktop": the folder to make.
pub fn new_folder(text: &str) -> Option<PathBuf> {
    let t = text.trim().trim_end_matches(['.', '!', '?']).to_lowercase();
    let t = t.strip_prefix("please ").unwrap_or(&t);
    let rest = [
        "create a new folder",
        "make a new folder",
        "create new folder",
        "new folder",
        "create a folder",
        "make a folder",
    ]
    .iter()
    .find_map(|p| t.strip_prefix(p))?;
    let (name_part, where_) = match rest.find(" on ").or_else(|| rest.find(" in ")) {
        Some(i) => (&rest[..i], &rest[i + 4..]),
        None => (rest, ""),
    };
    let name = name_part
        .trim()
        .trim_start_matches("called ")
        .trim_start_matches("named ")
        .trim();
    let clean: String = name
        .chars()
        .filter(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_'))
        .collect();
    let base = known_folder(where_)?;
    let title = |s: &str| {
        s.split_whitespace()
            .map(|w| {
                let mut c = w.chars();
                c.next()
                    .map(|f| f.to_uppercase().chain(c).collect::<String>())
                    .unwrap_or_default()
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let wanted = if clean.trim().is_empty() {
        "New folder".to_string()
    } else {
        title(clean.trim())
    };
    let mut p = base.join(&wanted);
    let mut n = 2;
    while p.exists() {
        p = base.join(format!("{wanted} ({n})"));
        n += 1;
    }
    Some(p)
}

/// For the LFM tools `open_app` / `open_url` / `web_search`.
pub fn tool(name: &str, a: &serde_json::Value) -> Option<Action> {
    let s = |k: &str| a[k].as_str().unwrap_or_default().trim().to_string();
    match name {
        "open_app" => {
            let n = s("name").to_lowercase();
            app(&n).or_else(|| {
                SITES
                    .iter()
                    .find(|(k, _)| k.contains(&n.as_str()))
                    .map(|(_, u)| browse(u, &[]))
            })
        }
        "open_url" => {
            let u = s("url");
            (looks_like_domain(&u) || u.starts_with("http")).then(|| browse(&url_for(&u), &[]))
        }
        "web_search" => {
            let q = s("query");
            let base = if s("site").eq_ignore_ascii_case("youtube") {
                "https://www.youtube.com/results?search_query="
            } else {
                "https://www.google.com/search?q="
            };
            (!q.is_empty()).then(|| browse(&format!("{base}{}", encode(&q)), &[]))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(a: Option<Action>) -> String {
        match a {
            Some(Action::Launch { program, args }) => format!("{program} {}", args.join(" ")),
            other => format!("{other:?}"),
        }
    }

    #[test]
    fn parses_open_and_search() {
        assert!(target(parse("Open my computer.")).contains("shell:MyComputerFolder"));
        assert!(target(parse("search youtube for lofi beats")).contains("search_query=lofi+beats"));
        assert!(target(parse("Go to github dot com")).contains("https://github.com"));
        assert!(target(parse("search for rust & tokio")).contains("rust+%26+tokio"));
        assert!(target(parse("open youtube")).contains("youtube.com"));
        assert!(parse("open the rust playground link on screen").is_none());
        assert!(parse("what time is it").is_none());
    }

    #[test]
    fn folders() {
        let p = new_folder("Create a new folder called demo stuff on the desktop.").unwrap();
        assert!(p.to_string_lossy().contains("Desktop") && p.ends_with("Demo Stuff"));
        assert!(
            new_folder("make a new folder in downloads")
                .unwrap()
                .to_string_lossy()
                .contains("Downloads")
        );
        assert!(new_folder("open the folder").is_none());
    }

    #[test]
    fn domains() {
        assert!(looks_like_domain("github.com"));
        assert!(!looks_like_domain("v1.2"));
        assert!(!looks_like_domain("the settings page"));
    }
}
