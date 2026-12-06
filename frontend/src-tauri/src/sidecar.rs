use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::Mutex;
use tauri::{AppHandle, Manager};

static SIDECAR_PORT: AtomicU16 = AtomicU16::new(18741);
static SIDECAR_RUNNING: AtomicBool = AtomicBool::new(false);
static SIDECAR_CHILD: Mutex<Option<std::process::Child>> = Mutex::new(None);
static SIDECAR_TOKEN: Mutex<Option<String>> = Mutex::new(None);

#[cfg(target_os = "windows")]
#[allow(dead_code)]
mod win_job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::sync::OnceLock;

    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: u32 = 9;

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    const _: () = assert!(std::mem::size_of::<IoCounters>() == 48);
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::size_of::<JobObjectBasicLimitInformation>() == 64);
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::size_of::<JobObjectExtendedLimitInformation>() == 144);

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    // Store raw HANDLE as usize so it remains Send + Sync and stays open until Vesper exits.
    static JOB_HANDLE: OnceLock<Option<usize>> = OnceLock::new();

    fn create_kill_on_close_job() -> Option<usize> {
        let job = unsafe { CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
        if job.is_null() {
            log::warn!(
                "CreateJobObjectW failed (error {})",
                std::io::Error::last_os_error()
            );
            return None;
        }

        let mut info = JobObjectExtendedLimitInformation::default();
        info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

        let ok = unsafe {
            SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                (&info as *const JobObjectExtendedLimitInformation).cast::<c_void>(),
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            )
        };
        if ok == 0 {
            log::warn!(
                "SetInformationJobObject failed (error {})",
                std::io::Error::last_os_error()
            );
            unsafe {
                CloseHandle(job);
            }
            return None;
        }

        Some(job as usize)
    }

    pub fn assign_process(child: &std::process::Child) {
        let Some(job_raw) = *JOB_HANDLE.get_or_init(create_kill_on_close_job) else {
            return;
        };
        let job = job_raw as *mut c_void;
        let process_handle = child.as_raw_handle();
        let ok = unsafe { AssignProcessToJobObject(job, process_handle) };
        if ok == 0 {
            log::warn!(
                "AssignProcessToJobObject failed for sidecar PID {} (error {})",
                child.id(),
                std::io::Error::last_os_error()
            );
        } else {
            log::info!(
                "Assigned sidecar PID {} to kill-on-close Job Object",
                child.id()
            );
        }
    }
}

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
    // Always inspect SIDECAR_CHILD (even if SIDECAR_RUNNING is still false during cold boot)
    // so an in-flight sidecar is terminated on quit or startup timeout.
    if let Ok(mut guard) = SIDECAR_CHILD.lock() {
        if let Some(mut child) = guard.take() {
            let pid = child.id();

            // On Windows, kill the entire process tree (sidecar + llama-server)
            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                let _ = std::process::Command::new("taskkill")
                    .args(["/F", "/T", "/PID", &pid.to_string()])
                    .creation_flags(0x08000000) // CREATE_NO_WINDOW
                    .output();
                if matches!(child.try_wait(), Ok(None)) {
                    let _ = child.kill();
                }
                let _ = child.try_wait();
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
            sidecar_dir.join("vesper-backend.exe")
        } else {
            sidecar_dir.join("vesper-backend")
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

        // Bind sidecar (and its child processes, e.g. llama-server.exe) to a Windows Job Object
        // with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE so OS terminates them if Vesper crashes or is killed.
        #[cfg(target_os = "windows")]
        win_job::assign_process(&child);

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

        stop_sidecar();
        Err("Sidecar failed to become healthy within 60 seconds".to_string())
    }
}
