fn main() {
    println!("cargo::rustc-check-cfg=cfg(voice_input)");
    let target = std::env::var("TARGET").unwrap();
    if matches!(
        target.as_str(),
        "x86_64-unknown-linux-gnu" | "aarch64-unknown-linux-gnu" | "aarch64-apple-darwin"
    ) {
        println!("cargo::rustc-cfg=voice_input");
    }

    if target == "aarch64-apple-darwin" {
        // ONNX Runtime's CoreML objects use Clang's macOS availability checks even with the CPU provider.
        let output = std::process::Command::new("xcrun")
            .args([
                "--sdk",
                "macosx",
                "clang",
                "--print-file-name=libclang_rt.osx.a",
            ])
            .output()
            .expect("locate the macOS Clang runtime");
        let path = String::from_utf8(output.stdout).expect("Clang runtime path");
        let path = path.trim();
        assert!(
            output.status.success() && std::path::Path::new(path).is_file(),
            "macOS Clang runtime not found"
        );
        println!("cargo:rustc-link-arg={path}");
    }

    let attributes =
        tauri_build::Attributes::new().app_manifest(tauri_build::AppManifest::new().commands(&[
            "desktop_pick_files",
            "desktop_voice",
            "desktop_stat_paths",
            "desktop_thumbnail_for",
            "desktop_set_shortcuts",
            "desktop_notify",
            "desktop_restart_service",
            "notice_ready",
            "notice_resize",
            "notice_open",
            "notice_pointer",
        ]));
    tauri_build::try_build(attributes).expect("failed to run tauri-build");
}
