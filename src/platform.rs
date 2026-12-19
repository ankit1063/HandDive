//! OS glue: DPI awareness, the "target window" tracker, the Esc-Esc kill
//! switch, the dock launcher and memory stats. Windows is the first-class
//! platform; other targets compile with graceful fallbacks.

use serde_json::{Value, json};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Window title used by the dock. The tracker ignores this window so the
/// "target" is always the app you were last working in.
pub const DOCK_TITLE: &str = "HandDive";

/// The dock is the app window ("HandDive") or a browser tab showing it.
fn is_dock(title: &str) -> bool {
    title == DOCK_TITLE
        || title == "Ava"
        || (title.starts_with("HandDive - ")
            && (title.contains("Edge") || title.contains("Chrome")))
}

static TARGET: AtomicIsize = AtomicIsize::new(0);
static TARGET_TITLE: Mutex<String> = Mutex::new(String::new());
static STOPPED_UNTIL_MS: AtomicU64 = AtomicU64::new(0);
static STOP_EPOCH: AtomicU64 = AtomicU64::new(0);
static TRACKING: AtomicBool = AtomicBool::new(false);
static HAND_MOVE_MS: AtomicU64 = AtomicU64::new(0);

/// The hand tracker moved the cursor just now (so a cursor jump is not "you").
pub fn note_hand_move() {
    HAND_MOVE_MS.store(now_ms(), Ordering::Relaxed);
}

pub fn hand_moved_within(ms: u64) -> bool {
    now_ms().saturating_sub(HAND_MOVE_MS.load(Ordering::Relaxed)) < ms
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Engage the kill switch: every action is refused for `ms` milliseconds and
/// running agent loops see a new stop epoch and abort.
pub fn trigger_stop(ms: u64) {
    STOPPED_UNTIL_MS.store(now_ms() + ms, Ordering::SeqCst);
    STOP_EPOCH.fetch_add(1, Ordering::SeqCst);
}

pub fn is_stopped() -> bool {
    now_ms() < STOPPED_UNTIL_MS.load(Ordering::SeqCst)
}

pub fn stop_epoch() -> u64 {
    STOP_EPOCH.load(Ordering::SeqCst)
}

pub fn target() -> isize {
    TARGET.load(Ordering::SeqCst)
}

pub fn target_title() -> String {
    TARGET_TITLE.lock().map(|t| t.clone()).unwrap_or_default()
}

/// Background threads: foreground-window tracker and Esc-Esc watcher.
pub fn start_watchers() {
    if TRACKING.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(|| {
        loop {
            if let Some((hwnd, title)) = imp::foreground() {
                if !title.is_empty() && !is_dock(&title) {
                    TARGET.store(hwnd, Ordering::SeqCst);
                    if let Ok(mut t) = TARGET_TITLE.lock() {
                        *t = title;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    });
    std::thread::spawn(|| {
        let mut was_down = false;
        let mut last_tap: Option<Instant> = None;
        loop {
            let down = imp::escape_down();
            if down && !was_down {
                if last_tap.is_some_and(|t| t.elapsed() < Duration::from_millis(600)) {
                    trigger_stop(3000);
                    eprintln!("handdive: Esc Esc - everything stopped");
                    last_tap = None;
                } else {
                    last_tap = Some(Instant::now());
                }
            }
            was_down = down;
            std::thread::sleep(Duration::from_millis(25));
        }
    });
}

pub fn init_dpi_awareness() {
    imp::init_dpi_awareness();
}

pub fn focus_target() -> bool {
    let t = target();
    t != 0 && imp::focus(t)
}

/// (working set, peak working set) in bytes for this process.
pub fn memory() -> (u64, u64) {
    imp::memory()
}

/// First visible top-level window whose title contains `part`.
pub fn find_window(part: &str) -> Option<isize> {
    imp::find_window(part, false)
}

/// Window whose title is exactly `title`.
pub fn find_window_titled(title: &str) -> Option<isize> {
    imp::find_window(title, true)
}

/// Move/resize a window (physical pixels) and optionally pin it on top.
pub fn place_window(h: isize, x: i32, y: i32, w: i32, ht: i32, topmost: bool) {
    imp::place_window(h, x, y, w, ht, topmost)
}

pub fn focus_window(h: isize) -> bool {
    imp::focus(h)
}

/// See-through window: `alpha` 255 = solid, lower shows what is behind it.
pub fn set_opacity(h: isize, alpha: u8) {
    imp::set_opacity(h, alpha)
}

/// Put another window inside `parent` as a child (no frame), at client
/// pixels x, y, w, h. Used to show Ava inside the HandDive window.
pub fn embed(child: isize, parent: isize) {
    imp::embed(child, parent)
}

/// Move a child window within its parent's client area (physical pixels).
pub fn move_child(child: isize, x: i32, y: i32, w: i32, h: i32) {
    imp::move_child(child, x, y, w, h)
}

/// Client-area size (physical pixels) and DPI scale of a window.
pub fn client(h: isize) -> Option<(i32, i32, f32)> {
    imp::client(h)
}

pub fn is_window(h: isize) -> bool {
    imp::is_window(h)
}

/// Ctrl+Shift+Space from anywhere: bring HandDive forward to type a command
/// or a correction (voice and typed text share one conversation). Blocks.
pub fn typing_hotkey() {
    imp::typing_hotkey()
}

/// Ask a window to close (WM_CLOSE).
pub fn close_window(h: isize) {
    imp::close_window(h)
}

/// Keep a window above the others (without moving it).
pub fn set_topmost(h: isize, on: bool) {
    imp::set_topmost(h, on)
}

/// Working set of another process (e.g. the llama.cpp sidecar), in MB.
pub fn process_memory_mb(pid: u32) -> Option<f64> {
    imp::process_memory(pid).map(|b| b as f64 / 1048576.0)
}

pub fn doctor() -> Value {
    let monitors: Vec<Value> = xcap::Monitor::all()
        .map(|ms| {
            ms.iter()
                .map(|m| {
                    json!({
                        "name": m.name().unwrap_or_default(),
                        "width": m.width().unwrap_or(0),
                        "height": m.height().unwrap_or(0),
                        "scale": m.scale_factor().unwrap_or(1.0),
                        "primary": m.is_primary().unwrap_or(false),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    json!({
        "version": crate::VERSION,
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "monitors": monitors,
        "foreground": imp::foreground().map(|(_, t)| t),
        "accessibility": cfg!(windows),
    })
}

#[cfg(windows)]
mod imp {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows::Win32::System::Threading::GetCurrentProcess;
    use windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, SendInput,
        VK_ESCAPE, VK_MENU,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowTextW, IsIconic, SW_RESTORE, SetForegroundWindow, ShowWindow,
    };

    fn hwnd(h: isize) -> HWND {
        HWND(h as *mut core::ffi::c_void)
    }

    pub fn init_dpi_awareness() {
        unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }
    }

    pub fn foreground() -> Option<(isize, String)> {
        unsafe {
            let h = GetForegroundWindow();
            if h.0.is_null() {
                return None;
            }
            let mut buf = [0u16; 512];
            let n = GetWindowTextW(h, &mut buf);
            Some((
                h.0 as isize,
                String::from_utf16_lossy(&buf[..n.max(0) as usize]),
            ))
        }
    }

    pub fn escape_down() -> bool {
        unsafe { (GetAsyncKeyState(VK_ESCAPE.0 as i32) as u16 & 0x8000) != 0 }
    }

    fn tap_alt() {
        let key = |flags| INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VK_MENU,
                    dwFlags: flags,
                    ..Default::default()
                },
            },
        };
        let inputs = [key(Default::default()), key(KEYEVENTF_KEYUP)];
        unsafe {
            SendInput(&inputs, std::mem::size_of::<INPUT>() as i32);
        }
    }

    pub fn focus(h: isize) -> bool {
        unsafe {
            let w = hwnd(h);
            if IsIconic(w).as_bool() {
                let _ = ShowWindow(w, SW_RESTORE);
            }
            if GetForegroundWindow() == w {
                return true;
            }
            // Windows only lets the foreground process hand focus away; a
            // synthetic Alt tap lifts that lock for us.
            tap_alt();
            SetForegroundWindow(w).as_bool()
        }
    }

    pub fn memory() -> (u64, u64) {
        let mut c = PROCESS_MEMORY_COUNTERS::default();
        let ok = unsafe {
            GetProcessMemoryInfo(
                GetCurrentProcess(),
                &mut c,
                std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            )
        };
        if ok.is_ok() {
            (c.WorkingSetSize as u64, c.PeakWorkingSetSize as u64)
        } else {
            (0, 0)
        }
    }

    pub fn find_window(part: &str, exact: bool) -> Option<isize> {
        use windows::Win32::Foundation::{LPARAM, TRUE};
        use windows::Win32::UI::WindowsAndMessaging::{EnumWindows, IsWindowVisible};
        use windows::core::BOOL;
        struct Q<'a>(&'a str, Option<isize>, bool);
        unsafe extern "system" fn cb(h: HWND, l: LPARAM) -> BOOL {
            let q = unsafe { &mut *(l.0 as *mut Q) };
            let mut buf = [0u16; 512];
            let n = unsafe { GetWindowTextW(h, &mut buf) };
            let title = String::from_utf16_lossy(&buf[..n.max(0) as usize]);
            if unsafe { IsWindowVisible(h).as_bool() }
                && if q.2 {
                    title == q.0
                } else {
                    title.contains(q.0)
                }
            {
                q.1 = Some(h.0 as isize);
                return false.into();
            }
            TRUE
        }
        let mut q = Q(part, None, exact);
        unsafe {
            let _ = EnumWindows(Some(cb), LPARAM(&mut q as *mut Q as isize));
        }
        q.1
    }

    pub fn place_window(h: isize, x: i32, y: i32, w: i32, ht: i32, topmost: bool) {
        use windows::Win32::UI::WindowsAndMessaging::{
            HWND_NOTOPMOST, HWND_TOPMOST, SWP_SHOWWINDOW, SetWindowPos,
        };
        unsafe {
            let _ = SetWindowPos(
                hwnd(h),
                Some(if topmost {
                    HWND_TOPMOST
                } else {
                    HWND_NOTOPMOST
                }),
                x,
                y,
                w,
                ht,
                SWP_SHOWWINDOW,
            );
        }
    }

    pub fn set_opacity(h: isize, alpha: u8) {
        use windows::Win32::Foundation::COLORREF;
        use windows::Win32::UI::WindowsAndMessaging::{
            GWL_EXSTYLE, GetWindowLongPtrW, LWA_ALPHA, SetLayeredWindowAttributes,
            SetWindowLongPtrW, WS_EX_LAYERED,
        };
        unsafe {
            let w = hwnd(h);
            let ex = GetWindowLongPtrW(w, GWL_EXSTYLE);
            if ex & WS_EX_LAYERED.0 as isize == 0 {
                SetWindowLongPtrW(w, GWL_EXSTYLE, ex | WS_EX_LAYERED.0 as isize);
            }
            let _ = SetLayeredWindowAttributes(w, COLORREF(0), alpha, LWA_ALPHA);
        }
    }

    pub fn embed(child: isize, parent: isize) {
        use windows::Win32::UI::WindowsAndMessaging::{
            GWL_EXSTYLE, GWL_STYLE, GetWindowLongPtrW, SetParent, SetWindowLongPtrW, WS_CHILD,
            WS_CLIPSIBLINGS, WS_EX_APPWINDOW, WS_VISIBLE,
        };
        unsafe {
            let c = hwnd(child);
            SetWindowLongPtrW(
                c,
                GWL_STYLE,
                (WS_CHILD.0 | WS_VISIBLE.0 | WS_CLIPSIBLINGS.0) as isize,
            );
            let ex = GetWindowLongPtrW(c, GWL_EXSTYLE) & !(WS_EX_APPWINDOW.0 as isize);
            SetWindowLongPtrW(c, GWL_EXSTYLE, ex);
            let _ = SetParent(c, Some(hwnd(parent)));
        }
    }

    pub fn move_child(child: isize, x: i32, y: i32, w: i32, h: i32) {
        use windows::Win32::UI::WindowsAndMessaging::{
            HWND_TOP, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_SHOWWINDOW, SetWindowPos,
        };
        unsafe {
            let _ = SetWindowPos(
                hwnd(child),
                Some(HWND_TOP),
                x,
                y,
                w,
                h,
                SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_FRAMECHANGED,
            );
        }
    }

    pub fn client(h: isize) -> Option<(i32, i32, f32)> {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::UI::HiDpi::GetDpiForWindow;
        use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
        unsafe {
            let mut r = RECT::default();
            GetClientRect(hwnd(h), &mut r).ok()?;
            let dpi = GetDpiForWindow(hwnd(h)).max(96);
            Some((r.right - r.left, r.bottom - r.top, dpi as f32 / 96.0))
        }
    }

    pub fn is_window(h: isize) -> bool {
        unsafe { windows::Win32::UI::WindowsAndMessaging::IsWindow(Some(hwnd(h))).as_bool() }
    }

    pub fn typing_hotkey() {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, RegisterHotKey, VK_SPACE,
        };
        use windows::Win32::UI::WindowsAndMessaging::{GetMessageW, MSG, WM_HOTKEY};
        unsafe {
            if RegisterHotKey(
                None,
                0x4844,
                MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
                VK_SPACE.0 as u32,
            )
            .is_err()
            {
                return; // another app owns the shortcut
            }
            let mut msg = MSG::default();
            while GetMessageW(&mut msg, None, 0, 0).as_bool() {
                if msg.message == WM_HOTKEY {
                    if let Some(h) = super::find_window_titled(super::DOCK_TITLE) {
                        focus(h);
                    }
                }
            }
        }
    }

    pub fn close_window(h: isize) {
        use windows::Win32::Foundation::{LPARAM, WPARAM};
        use windows::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE};
        unsafe {
            let _ = PostMessageW(Some(hwnd(h)), WM_CLOSE, WPARAM(0), LPARAM(0));
        }
    }

    pub fn set_topmost(h: isize, on: bool) {
        use windows::Win32::UI::WindowsAndMessaging::{
            HWND_NOTOPMOST, HWND_TOPMOST, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SetWindowPos,
        };
        unsafe {
            let _ = SetWindowPos(
                hwnd(h),
                Some(if on { HWND_TOPMOST } else { HWND_NOTOPMOST }),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            );
        }
    }

    pub fn process_memory(pid: u32) -> Option<u64> {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
            let mut c = PROCESS_MEMORY_COUNTERS::default();
            let r = GetProcessMemoryInfo(
                h,
                &mut c,
                std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            );
            let _ = CloseHandle(h);
            r.ok().map(|_| c.WorkingSetSize as u64)
        }
    }
}

#[cfg(not(windows))]
mod imp {
    pub fn init_dpi_awareness() {}
    pub fn foreground() -> Option<(isize, String)> {
        None
    }
    pub fn escape_down() -> bool {
        false
    }
    pub fn focus(_: isize) -> bool {
        false
    }
    pub fn memory() -> (u64, u64) {
        (0, 0)
    }
    pub fn process_memory(_: u32) -> Option<u64> {
        None
    }
    pub fn find_window(_: &str, _: bool) -> Option<isize> {
        None
    }
    pub fn place_window(_: isize, _: i32, _: i32, _: i32, _: i32, _: bool) {}
    pub fn set_opacity(_: isize, _: u8) {}
    pub fn set_topmost(_: isize, _: bool) {}
    pub fn close_window(_: isize) {}
    pub fn typing_hotkey() {}
    pub fn embed(_: isize, _: isize) {}
    pub fn move_child(_: isize, _: i32, _: i32, _: i32, _: i32) {}
    pub fn client(_: isize) -> Option<(i32, i32, f32)> {
        None
    }
    pub fn is_window(_: isize) -> bool {
        false
    }
}
