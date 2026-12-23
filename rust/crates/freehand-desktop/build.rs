fn main() {
    let attributes = tauri_build::Attributes::new().app_manifest(
        tauri_build::AppManifest::new().commands(&[
            "desktop_pick_files",
            "desktop_stat_paths",
            "desktop_thumbnail_for",
            "desktop_set_shortcuts",
            "desktop_notify",
            "desktop_restart_service",
            "notice_ready",
            "notice_resize",
            "notice_open",
            "notice_pointer",
        ]),
    );
    tauri_build::try_build(attributes).expect("failed to run tauri-build");
}
