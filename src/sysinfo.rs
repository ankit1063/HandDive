//! Real answers about this PC, read from Windows (no model, no guessing):
//! memory, CPU load, battery, disk space, time. "How much memory am I using?"
//! is answered with the actual numbers, and Task Manager opens to show them.

use crate::input::Action;

#[derive(Debug, Clone, Copy, Default)]
pub struct Memory {
    pub used_gb: f64,
    pub total_gb: f64,
    pub percent: u32,
}

pub fn memory() -> Option<Memory> {
    imp::memory()
}

/// CPU load over a short sample, in percent.
pub fn cpu_percent() -> Option<u32> {
    imp::cpu_percent()
}

/// (percent, charging) when the PC has a battery.
pub fn battery() -> Option<(u32, bool)> {
    imp::battery()
}

/// (free GB, total GB) of drive C:.
pub fn disk() -> Option<(f64, f64)> {
    imp::disk()
}

/// System CPU load since the last call (non-blocking; first call gives None).
pub fn cpu_sample(prev: &mut Option<(u64, u64)>) -> Option<u32> {
    let now = imp::times()?;
    let out = prev.map(|(i0, t0)| {
        let total = now.1.saturating_sub(t0).max(1);
        (100 - (now.0.saturating_sub(i0) * 100 / total)).min(100) as u32
    });
    *prev = Some(now);
    out
}

/// NVIDIA GPU: (utilisation %, VRAM used MB, VRAM total MB), via nvidia-smi.
pub fn gpu() -> Option<(u32, f64, f64)> {
    let mut c = std::process::Command::new("nvidia-smi");
    c.args([
        "--query-gpu=utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    let out = c.output().ok()?;
    let s = String::from_utf8_lossy(&out.stdout);
    let v: Vec<f64> = s
        .lines()
        .next()?
        .split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect();
    (v.len() == 3).then(|| (v[0] as u32, v[1], v[2]))
}

fn task_manager() -> Action {
    Action::Launch {
        program: "taskmgr.exe".into(),
        args: vec![],
    }
}

/// A question about the PC itself: the spoken answer, and what to open.
pub fn parse(text: &str) -> Option<(String, Option<Action>)> {
    let t = text.to_lowercase();
    let has = |ws: &[&str]| ws.iter().any(|w| t.contains(w));
    if has(&["memory", " ram"]) || t.starts_with("ram") {
        let m = memory()?;
        return Some((
            format!(
                "You are using {:.1} of {:.1} gigabytes of memory, {} percent. I opened Task Manager so you can see what is using it.",
                m.used_gb, m.total_gb, m.percent
            ),
            Some(task_manager()),
        ));
    }
    if has(&["cpu", "processor"]) {
        let c = cpu_percent()?;
        return Some((
            format!("Your CPU is at {c} percent right now. Task Manager is open with the details."),
            Some(task_manager()),
        ));
    }
    if has(&["battery", "charge level"]) {
        return Some(match battery() {
            Some((p, true)) => (
                format!("Your battery is at {p} percent and charging."),
                None,
            ),
            Some((p, false)) => (format!("Your battery is at {p} percent."), None),
            None => ("This PC is not reporting a battery.".into(), None),
        });
    }
    if has(&[
        "disk space",
        "storage",
        "free space",
        "hard drive",
        "drive space",
    ]) {
        let (free, total) = disk()?;
        return Some((
            format!("Drive C has {free:.0} gigabytes free out of {total:.0}."),
            crate::launch::parse("open my computer"),
        ));
    }
    if has(&["task manager"]) {
        return Some(("Opening Task Manager.".into(), Some(task_manager())));
    }
    if has(&["what time", "the time", "time is it"]) {
        let (h, m) = imp::local_time();
        let (h12, ap) = (
            if h % 12 == 0 { 12 } else { h % 12 },
            if h < 12 { "AM" } else { "PM" },
        );
        return Some((format!("It is {h12}:{m:02} {ap}."), None));
    }
    None
}

#[cfg(windows)]
mod imp {
    use super::Memory;
    use windows::Win32::Foundation::FILETIME;
    use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    use windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
    use windows::Win32::System::SystemInformation::{
        GetLocalTime, GlobalMemoryStatusEx, MEMORYSTATUSEX,
    };
    use windows::Win32::System::Threading::GetSystemTimes;
    use windows::core::w;

    pub fn memory() -> Option<Memory> {
        let mut m = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        unsafe { GlobalMemoryStatusEx(&mut m) }.ok()?;
        let gb = |b: u64| b as f64 / 1_073_741_824.0;
        Some(Memory {
            used_gb: gb(m.ullTotalPhys - m.ullAvailPhys),
            total_gb: gb(m.ullTotalPhys),
            percent: m.dwMemoryLoad,
        })
    }

    pub fn times() -> Option<(u64, u64)> {
        let (mut idle, mut kernel, mut user) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        unsafe { GetSystemTimes(Some(&mut idle), Some(&mut kernel), Some(&mut user)) }.ok()?;
        let v = |f: FILETIME| ((f.dwHighDateTime as u64) << 32) | f.dwLowDateTime as u64;
        Some((v(idle), v(kernel) + v(user)))
    }

    pub fn cpu_percent() -> Option<u32> {
        let (i0, t0) = times()?;
        std::thread::sleep(std::time::Duration::from_millis(400));
        let (i1, t1) = times()?;
        let total = t1.saturating_sub(t0).max(1);
        Some((100 - (i1.saturating_sub(i0) * 100 / total)).min(100) as u32)
    }

    pub fn battery() -> Option<(u32, bool)> {
        let mut s = SYSTEM_POWER_STATUS::default();
        unsafe { GetSystemPowerStatus(&mut s) }.ok()?;
        if s.BatteryFlag & 128 != 0 || s.BatteryLifePercent > 100 {
            return None; // no battery
        }
        Some((s.BatteryLifePercent as u32, s.ACLineStatus == 1))
    }

    pub fn disk() -> Option<(f64, f64)> {
        let (mut free, mut total) = (0u64, 0u64);
        unsafe { GetDiskFreeSpaceExW(w!("C:\\"), Some(&mut free), Some(&mut total), None) }.ok()?;
        Some((free as f64 / 1e9, total as f64 / 1e9))
    }

    pub fn local_time() -> (u16, u16) {
        let t = unsafe { GetLocalTime() };
        (t.wHour, t.wMinute)
    }
}

#[cfg(not(windows))]
mod imp {
    use super::Memory;
    pub fn memory() -> Option<Memory> {
        None
    }
    pub fn cpu_percent() -> Option<u32> {
        None
    }
    pub fn battery() -> Option<(u32, bool)> {
        None
    }
    pub fn disk() -> Option<(f64, f64)> {
        None
    }
    pub fn local_time() -> (u16, u16) {
        (0, 0)
    }
    pub fn times() -> Option<(u64, u64)> {
        None
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn reads_this_pc() {
        let m = super::memory().unwrap();
        assert!(m.total_gb > 1.0 && m.used_gb > 0.0 && m.percent <= 100);
        let (a, open) = super::parse("How much system memory am I using?").unwrap();
        assert!(a.contains("gigabytes") && open.is_some());
        assert!(super::parse("open youtube").is_none());
    }
}
