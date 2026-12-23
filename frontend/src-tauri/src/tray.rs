use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use tauri::{
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    App, Emitter, Manager,
};

static KEEP_RUNNING_IN_TRAY: AtomicBool = AtomicBool::new(true);

#[derive(serde::Serialize, serde::Deserialize)]
struct TrayConfig {
    keep_running_in_tray: bool,
}

fn config_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    Some(
        PathBuf::from(home)
            .join(".contextuai-solo")
            .join("data")
            .join("tray_config.json"),
    )
}

fn load_keep_running_pref() -> bool {
    let Some(path) = config_path() else {
        return true;
    };
    let Ok(raw) = fs::read_to_string(path) else {
        return true;
    };
    serde_json::from_str::<TrayConfig>(&raw)
        .map(|cfg| cfg.keep_running_in_tray)
        .unwrap_or(true)
}

pub fn is_keep_running_in_tray() -> bool {
    KEEP_RUNNING_IN_TRAY.load(Ordering::Relaxed)
}

pub fn set_keep_running_in_tray(enabled: bool) -> Result<bool, String> {
    KEEP_RUNNING_IN_TRAY.store(enabled, Ordering::Relaxed);
    if let Some(path) = config_path() {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let body = serde_json::to_string_pretty(&TrayConfig {
            keep_running_in_tray: enabled,
        })
        .map_err(|e| e.to_string())?;
        fs::write(path, body).map_err(|e| e.to_string())?;
    }
    Ok(enabled)
}

fn show_main_window(app: &tauri::AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

pub fn setup_tray(app: &App) -> Result<(), Box<dyn std::error::Error>> {
    KEEP_RUNNING_IN_TRAY.store(load_keep_running_pref(), Ordering::Relaxed);

    let open = MenuItem::with_id(app, "open", "Open Vesper", true, None::<&str>)?;
    let automations = MenuItem::with_id(
        app,
        "automations",
        "Open Automations",
        true,
        None::<&str>,
    )?;
    let quit = MenuItem::with_id(app, "quit", "Quit Vesper", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&open, &automations, &quit])?;

    TrayIconBuilder::new()
        .menu(&menu)
        .tooltip("Vesper")
        .on_menu_event(|app, event| match event.id.as_ref() {
            "open" => {
                show_main_window(app);
            }
            "automations" => {
                show_main_window(app);
                let _ = app.emit("vesper:navigate", "/automations");
            }
            "quit" => {
                crate::sidecar::stop_sidecar();
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show_main_window(tray.app_handle());
            }
        })
        .build(app)?;

    Ok(())
}
