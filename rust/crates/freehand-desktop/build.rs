fn main() {
    println!("cargo::rustc-check-cfg=cfg(voice_input)");
    let target = std::env::var("TARGET").unwrap();
    if matches!(
        target.as_str(),
        "x86_64-unknown-linux-gnu" | "aarch64-unknown-linux-gnu" | "aarch64-apple-darwin"
    ) {
        println!("cargo::rustc-cfg=voice_input");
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
