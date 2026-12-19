//! `handdive setup`: fetch the runtimes and models into %LOCALAPPDATA%\HandDive.
//! Everything comes from the projects' own release pages; nothing is bundled.

use crate::hands::data_dir;
use std::io::{Read, Write};
use std::path::Path;
use std::process::Command;

const LLAMA: &str = "https://github.com/ggml-org/llama.cpp/releases/download/b13465";
const HF: &str = "https://huggingface.co";

pub fn download(url: &str, to: &Path) -> Result<(), String> {
    if to.exists() {
        println!("  have {}", to.file_name().unwrap().to_string_lossy());
        return Ok(());
    }
    let part = to.with_extension("part");
    let mut resp = ureq::get(url).call().map_err(|e| format!("{url}: {e}"))?;
    let total: u64 = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok()?.parse().ok())
        .unwrap_or(0);
    let mut reader = resp.body_mut().with_config().limit(8 << 30).reader();
    let mut file = std::fs::File::create(&part).map_err(|e| e.to_string())?;
    let (mut done, mut buf, mut last) = (0u64, vec![0u8; 1 << 20], 0u64);
    loop {
        let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        done += n as u64;
        if done - last > 32 << 20 {
            last = done;
            print!(
                "\r  {} {:.0} / {:.0} MB",
                to.file_name().unwrap().to_string_lossy(),
                done as f64 / 1e6,
                total as f64 / 1e6
            );
            let _ = std::io::stdout().flush();
        }
    }
    drop(file);
    std::fs::rename(&part, to).map_err(|e| e.to_string())?;
    println!(
        "\r  got {} ({:.0} MB)            ",
        to.file_name().unwrap().to_string_lossy(),
        done as f64 / 1e6
    );
    Ok(())
}

/// Windows 10+ ships bsdtar, which reads zip (and .nupkg) archives.
pub fn unzip(archive: &Path, dir: &Path, only: &[&str]) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut c = Command::new("tar");
    c.arg("-xf").arg(archive).arg("-C").arg(dir);
    for o in only {
        c.arg(o);
    }
    let ok = c.status().map_err(|e| e.to_string())?.success();
    if ok {
        Ok(())
    } else {
        Err(format!("could not extract {}", archive.display()))
    }
}

pub fn has_nvidia() -> bool {
    Command::new("nvidia-smi")
        .arg("-L")
        .output()
        .is_ok_and(|o| o.status.success())
}

pub fn run() -> Result<(), String> {
    let d = data_dir();
    let (models, llama, ort, tmp) = (
        d.join("models"),
        d.join("llama"),
        d.join("ort"),
        d.join("downloads"),
    );
    for p in [&models, &llama, &ort, &tmp] {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    println!("HandDive setup -> {}", d.display());

    println!("1/6 hand tracking models (MediaPipe, opencv_zoo ONNX, 8 MB)");
    download(
        &format!(
            "{HF}/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx"
        ),
        &models.join("palm_detection_mediapipe_2023feb.onnx"),
    )?;
    download(
        &format!(
            "{HF}/opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx"
        ),
        &models.join("handpose_estimation_mediapipe_2023feb.onnx"),
    )?;

    download(
        &format!(
            "{HF}/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/{}",
            crate::face::MODEL
        ),
        &models.join(crate::face::MODEL),
    )?;

    println!("2/6 ONNX Runtime 1.24.4 + DirectML 1.15.4 (NuGet, 36 MB)");
    if !ort.join("onnxruntime.dll").exists() {
        download(
            "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg",
            &tmp.join("ort.nupkg"),
        )?;
        download(
            "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg",
            &tmp.join("dml.nupkg"),
        )?;
        unzip(
            &tmp.join("ort.nupkg"),
            &tmp.join("ort"),
            &["runtimes/win-x64/native/onnxruntime.dll"],
        )?;
        unzip(
            &tmp.join("dml.nupkg"),
            &tmp.join("dml"),
            &["bin/x64-win/DirectML.dll"],
        )?;
        std::fs::copy(
            tmp.join("ort/runtimes/win-x64/native/onnxruntime.dll"),
            ort.join("onnxruntime.dll"),
        )
        .map_err(|e| e.to_string())?;
        std::fs::copy(
            tmp.join("dml/bin/x64-win/DirectML.dll"),
            ort.join("DirectML.dll"),
        )
        .map_err(|e| e.to_string())?;
    }

    let gpu = has_nvidia();
    println!(
        "3/6 llama.cpp b13465 ({})",
        if gpu {
            "CUDA 12.4, ~750 MB"
        } else {
            "CPU, 26 MB"
        }
    );
    if !llama.join("llama-server.exe").exists() {
        let flavor = if gpu { "cuda-12.4-x64" } else { "cpu-x64" };
        let zip = tmp.join("llama.zip");
        download(&format!("{LLAMA}/llama-b13465-bin-win-{flavor}.zip"), &zip)?;
        unzip(&zip, &llama, &[])?;
        if gpu {
            let rt = tmp.join("cudart.zip");
            download(
                &format!("{LLAMA}/cudart-llama-bin-win-cuda-12.4-x64.zip"),
                &rt,
            )?;
            unzip(&rt, &llama, &[])?;
        }
    }

    println!("4/6 LFM3-Omni-2B GGUF Q4_K_M + mmproj Q8_0 (1.6 GB)");
    download(
        &format!("{HF}/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/LFM3-Omni-2B-Q4_K_M.gguf"),
        &models.join("LFM3-Omni-2B-Q4_K_M.gguf"),
    )?;
    download(
        &format!("{HF}/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/mmproj-LFM3-Omni-2B-Q8_0.gguf"),
        &models.join("mmproj-LFM3-Omni-2B-Q8_0.gguf"),
    )?;

    println!("5/6 LFM3-1.7B GGUF Q4_K_M, the text brain (1.1 GB)");
    download(
        &format!(
            "{HF}/LiquidAI/LFM3-1.7B-GGUF/resolve/main/{}",
            crate::brain::MIND_GGUF
        ),
        &models.join(crate::brain::MIND_GGUF),
    )?;

    let _ = std::fs::remove_dir_all(&tmp);
    println!("Ava 3D avatar (townbox/ava, pinned, ~45 MB)");
    crate::ava::install(&|l| println!("  {l}"))?;
    if std::env::args().any(|a| a == "--no-laya") {
        println!("6/6 laya System 1 skipped (--no-laya); the app sets it up when you turn it on");
    } else {
        println!("6/6 laya System 1: private Python + PyTorch + laya-browser + laya-cua (~4 GB)");
        if let Err(e) = crate::laya::install(&|line| println!("  {line}")) {
            println!(
                "  laya setup failed ({e}); HandDive works without it and retries from the app"
            );
        }
    }
    println!("Done. Run `handdive` to start.");
    Ok(())
}
