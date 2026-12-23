/// Embeds the untouched Freehand vanilla-JS/CSS/SVG frontend (`src/freehand/web/*`) directly into the Rust binary
/// so `freehand web` and `freehand-desktop` work standalone anywhere with zero external static asset dependencies.

pub struct StaticAsset {
    pub content_type: &'static str,
    pub bytes: &'static [u8],
}

const INDEX_HTML: &str = include_str!("../../../../src/freehand/web/index.html");

pub fn render_index_html(web_theme: Option<&str>) -> String {
    match web_theme.unwrap_or("dark") {
        "light" => INDEX_HTML.replacen(
            "<html lang=\"en\">",
            "<html lang=\"en\" data-theme=\"light\">",
            1,
        ),
        "system" => INDEX_HTML.to_string(),
        _ => INDEX_HTML.replacen(
            "<html lang=\"en\">",
            "<html lang=\"en\" data-theme=\"dark\">",
            1,
        ),
    }
}

pub fn lookup_static_asset(name: &str) -> Option<StaticAsset> {
    let (ct, bytes): (&'static str, &'static [u8]) = match name {
        "app.css" => (
            "text/css; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/app.css"),
        ),
        "app.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/app.js"),
        ),
        "auth.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/auth.js"),
        ),
        "favicon.svg" => (
            "image/svg+xml",
            include_bytes!("../../../../src/freehand/web/favicon.svg"),
        ),
        "file-icons.LICENSE" => (
            "text/plain; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/file-icons.LICENSE"),
        ),
        "file-icons.css" => (
            "text/css; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/file-icons.css"),
        ),
        "file-icons.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/file-icons.js"),
        ),
        "i18n.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/i18n.js"),
        ),
        "logo-on-dark.svg" => (
            "image/svg+xml",
            include_bytes!("../../../../src/freehand/web/logo-on-dark.svg"),
        ),
        "logo-on-light.svg" => (
            "image/svg+xml",
            include_bytes!("../../../../src/freehand/web/logo-on-light.svg"),
        ),
        "md.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/md.js"),
        ),
        "panels.css" => (
            "text/css; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/panels.css"),
        ),
        "panels.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/panels.js"),
        ),
        "pen.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/pen.js"),
        ),
        "splash.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/splash.js"),
        ),
        "splash.svg" => (
            "image/svg+xml",
            include_bytes!("../../../../src/freehand/web/splash.svg"),
        ),
        "state.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/state.js"),
        ),
        "suggestions.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/suggestions.js"),
        ),
        "terminal.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/terminal.js"),
        ),
        "timeline.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/timeline.js"),
        ),
        "welcome-motion.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/welcome-motion.js"),
        ),
        "welcome-tagline.svg" => (
            "image/svg+xml",
            include_bytes!("../../../../src/freehand/web/welcome-tagline.svg"),
        ),
        "workbench.css" => (
            "text/css; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/workbench.css"),
        ),
        "workbench.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../src/freehand/web/workbench.js"),
        ),
        _ => return None,
    };
    Some(StaticAsset {
        content_type: ct,
        bytes,
    })
}
