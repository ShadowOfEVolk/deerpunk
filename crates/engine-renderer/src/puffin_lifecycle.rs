//! Puffin profiler: scopes in-process, stream frames over TCP (`puffin_http`).
//!
//! Compiled behind `cfg(profiler_recorder)` (`build.rs`: debug builds by
//! default, `--features puffin` forces it in release). The viewer HTTP
//! server is only a transport — its absence never turns zones off.

#[cfg(profiler_recorder)]
mod imp {
    use std::sync::Once;

    static START: Once = Once::new();
    static SERVER: std::sync::OnceLock<puffin_http::Server> = std::sync::OnceLock::new();

    pub fn ensure_started() {
        START.call_once(|| {
            puffin::set_scopes_on(true);
            // One sink for the capture contract, registered before any frame
            // exists so every scope's first appearance is seen.
            crate::profile_capture::register_sink();
            let listen = std::env::var("PUFFIN_LISTEN")
                .unwrap_or_else(|_| format!("0.0.0.0:{}", puffin_http::DEFAULT_PORT));
            match puffin_http::Server::new(&listen) {
                Ok(server) => {
                    let viewer = std::env::var("PUFFIN_VIEWER_URL")
                        .unwrap_or_else(|_| format!("127.0.0.1:{}", puffin_http::DEFAULT_PORT));
                    let _ = SERVER.set(server);
                    log::info!("Puffin: serving on {listen} — run: puffin_viewer --url {viewer}");
                }
                Err(err) => {
                    log::error!("Puffin: failed to start HTTP server on {listen}: {err}");
                }
            }
            let source = if std::option_env!("CARGO_FEATURE_PUFFIN").is_some() {
                "--features puffin"
            } else {
                "debug default"
            };
            log::info!("[profile] recorder: puffin ({source})");
        });
    }

    pub fn active() -> bool {
        puffin::are_scopes_on()
    }

    /// Call once per host frame (before scoped work).
    pub fn begin_frame() {
        if puffin::are_scopes_on() {
            puffin::GlobalProfiler::lock().new_frame();
        }
    }
}

pub fn puffin_ensure_started() {
    #[cfg(profiler_recorder)]
    imp::ensure_started();
    #[cfg(not(profiler_recorder))]
    NONE_LOG.call_once(|| {
        log::info!("[profile] recorder: none (release build without --features puffin)");
    });
}

#[cfg(not(profiler_recorder))]
static NONE_LOG: std::sync::Once = std::sync::Once::new();

pub fn puffin_active() -> bool {
    #[cfg(profiler_recorder)]
    {
        imp::active()
    }
    #[cfg(not(profiler_recorder))]
    {
        false
    }
}

pub fn puffin_begin_frame() {
    #[cfg(profiler_recorder)]
    imp::begin_frame();
}
