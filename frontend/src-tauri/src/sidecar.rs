use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::Mutex;
use tauri::{AppHandle, Manager};

static SIDECAR_PORT: AtomicU16 = AtomicU16::new(18741);
static SIDECAR_RUNNING: AtomicBool = AtomicBool::new(false);
static SIDECAR_CHILD: Mutex<Option<std::process::Child>> = Mutex::new(None);
static SIDECAR_TOKEN: Mutex<Option<String>> = Mutex::new(None);

pub fn get_port() -> u16 {
    SIDECAR_PORT.load(Ordering::Relaxed)
}

pub fn get_token() -> Option<String> {
    if let Ok(guard) = SIDECAR_TOKEN.lock() {
        return guard.clone();
    }
    None
}

pub fn is_running() -> bool {
    SIDECAR_RUNNING.load(Ordering::Relaxed)
}

pub fn stop_sidecar() {
    // Guard against double-stop (WindowDestroyed + RunEvent::Exit)
    if !SIDECAR_RUNNING.load(Ordering::Relaxed) {
        return;
    }

    if let Ok(mut guard) = SIDECAR_CHILD.lock() {
        if let Some(ref mut child) = *guard {
            let pid = child.id();

            // On Windows, kill the entire process tree (sidecar + llama-server)
            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                let _ = std::process::Command::new("taskkill")
                    .args(["/F", "/T", "/PID", &pid.to_string()])
                    .creation_flags(0x08000000) // CREATE_NO_WINDOW
                    .output();
                log::info!("Killed sidecar process tree (PID {})", pid);
            }

            // On Unix, terminate the entire process group (-pid) cleanly before SIGKILL
            #[cfg(unix)]
            {
                extern "C" {
                    fn kill(pid: i32, sig: i32) -> i32;
                }
                const SIGTERM: i32 = 15;
                const SIGKILL: i32 = 9;
                let pgid = -(pid as i32);
                unsafe {
                    kill(pgid, SIGTERM);
                }
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
                loop {
                    match child.try_wait() {
                        Ok(Some(_)) => break,
                        _ if std::time::Instant::now() >= deadline => {
                            unsafe {
                                kill(pgid, SIGKILL);
                            }
                            let _ = child.wait();
                            break;
                        }
                        _ => std::thread::sleep(std::time::Duration::from_millis(50)),
                    }
                }
                log::info!("Sidecar process group stopped (PGID {})", pid);
            }
        }
        *guard = None;
    }
    SIDECAR_RUNNING.store(false, Ordering::Relaxed);
}

pub async fn start_sidecar(app_handle: &AppHandle) -> Result<(), String> {
    let port = 18741u16;
    SIDECAR_PORT.store(port, Ordering::Relaxed);

    log::info!("Starting FastAPI sidecar on port {}", port);

    // In development, assume backend is already running on the default port
    #[cfg(debug_assertions)]
    {
        log::info!("Dev mode: expecting backend at 127.0.0.1:{}", port);
        SIDECAR_RUNNING.store(true, Ordering::Relaxed);
        return Ok(());
    }

    #[cfg(not(debug_assertions))]
    {
        // Resolve the sidecar binary path
        let resource_dir = app_handle
            .path()
            .resource_dir()
            .map_err(|e| format!("Failed to get resource dir: {}", e))?;

        // The sidecar is bundled alongside the app
        let sidecar_dir = resource_dir.join("sidecar");
        let sidecar_exe = if cfg!(target_os = "windows") {
            sidecar_dir.join("contextuai-solo-backend.exe")
        } else {
            sidecar_dir.join("contextuai-solo-backend")
        };

        if !sidecar_exe.exists() {
            return Err(format!(
                "Sidecar binary not found at: {}",
                sidecar_exe.display()
            ));
        }

        log::info!("Spawning sidecar from: {}", sidecar_exe.display());

        let mut cmd = std::process::Command::new(&sidecar_exe);
        cmd.args(["--port", &port.to_string(), "--host", "127.0.0.1"])
            .current_dir(&sidecar_dir);

        // If built as Vesper (Lite Edition), propagate CONTEXTUAI_EDITION=lite to the sidecar
        if app_handle.config().identifier == "com.contextuai.vesper" {
            cmd.env("CONTEXTUAI_EDITION", "lite");
        }

        // Models live at ~/.contextuai-solo/models/ — same path on every OS,
        // matches the docs (README, CLAUDE.md, SETUP-GUIDE) and the dev-mode
        // Python default. Pre-create the dir so first-run downloads succeed.
        let _ = app_handle;
        let home = std::env::var("USERPROFILE")
            .or_else(|_| std::env::var("HOME"))
            .map_err(|_| "Failed to resolve home directory (USERPROFILE/HOME unset)".to_string())?;
        let solo_models_dir = std::path::PathBuf::from(home)
            .join(".contextuai-solo")
            .join("models");
        let _ = std::fs::create_dir_all(&solo_models_dir);

        // Hide the console window on Windows
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        // Put the sidecar in its own process group on Unix so shutdown signals the whole group
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        let child = cmd.spawn()
            .map_err(|e| format!("Failed to start sidecar: {}", e))?;

        if let Ok(mut guard) = SIDECAR_CHILD.lock() {
            *guard = Some(child);
        }

        // Wait for the backend to become healthy (up to 60 seconds for cold start)
        let url = format!("http://127.0.0.1:{}/health", port);
        for i in 0..60 {
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            if let Ok(resp) = reqwest::get(&url).await {
                if resp.status().is_success() {
                    log::info!("Sidecar healthy after {} seconds", i + 1);
                    SIDECAR_RUNNING.store(true, Ordering::Relaxed);
                    return Ok(());
                }
            }
        }

        Err("Sidecar failed to become healthy within 60 seconds".to_string())
    }
}
