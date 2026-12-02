//! Console `screenshot [name]` — save the next rendered frame as a PNG.
//!
//! The command only queues the capture on the client renderer
//! ([`Renderer::capture_request`]); the host frame loop polls
//! [`Renderer::capture_take`] until the one-frame readback lands, then writes
//! `screenshots/<name>.png` under the gamedir. A lost capture is dropped with
//! a warning after [`CAPTURE_TIMEOUT`] so nothing can hang. Same
//! command → frame-loop hand-off pattern as `demo_console`.

use std::io;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use deerpunk_engine_renderer::Renderer;

use crate::cmd::{CmdSystem, CommandRegistration};
use crate::fs::FileSystem;

/// Output directory under the gamedir.
const SCREENSHOT_DIR: &str = "screenshots";
/// Readback normally lands after 1–2 frames; anything longer is a lost capture.
const CAPTURE_TIMEOUT: Duration = Duration::from_secs(2);

/// One `screenshot` request waiting for the renderer readback.
struct PendingCapture {
    /// Sanitized file stem (no directory, no extension).
    name: String,
    /// Wall clock after which the request is dropped with a warning.
    deadline: Instant,
}

static PENDING: Mutex<Option<PendingCapture>> = Mutex::new(None);

pub fn register_commands(cmd: &mut CmdSystem) {
    cmd.register(CommandRegistration::new("screenshot").execute(|ctx| {
        let name = screenshot_name(ctx.args.first().copied(), unix_now());
        let Some(client) = ctx.cmd.client_engine_mut() else {
            log::warn!("[screenshot] no client engine");
            return;
        };
        if client.renderer_mut().capture_request() {
            *PENDING.lock().unwrap() = Some(PendingCapture {
                name: name.clone(),
                deadline: Instant::now() + CAPTURE_TIMEOUT,
            });
            log::info!("[screenshot] queued screenshots/{name}.png");
            return;
        }
        // Refused: either a capture is already in flight or there is no surface.
        let in_flight = PENDING.lock().unwrap().as_ref().map(|p| p.name.clone());
        match in_flight {
            Some(in_flight) => {
                log::warn!("[screenshot] capture already in flight — screenshots/{in_flight}.png is still pending");
            }
            None => log::warn!("[screenshot] capture refused — no surface"),
        }
    }));
}

/// Frame-loop poll: take the captured frame when the readback lands and write
/// `screenshots/<name>.png` under the gamedir. No-op while nothing is pending.
pub(crate) fn frame_tick(renderer: &mut Renderer, fs: &FileSystem) {
    let mut guard = PENDING.lock().unwrap();
    let Some(pending) = guard.as_ref() else {
        return;
    };
    if Instant::now() >= pending.deadline {
        log::warn!(
            "[screenshot] timed out — no captured frame for screenshots/{}.png",
            pending.name
        );
        *guard = None;
        return;
    }
    let name = pending.name.clone();

    // First call probes the size: `-1` keeps the frame and reports the dims.
    let mut width = 0u32;
    let mut height = 0u32;
    let mut rgba: Vec<u8> = Vec::new();
    let mut taken = false;
    for _ in 0..2 {
        match renderer.capture_take(&mut rgba, &mut width, &mut height) {
            0 => return, // readback still in flight — try again next frame
            1 => {
                taken = true;
                break;
            }
            _ => rgba.resize(width as usize * height as usize * 4, 0),
        }
    }
    if !taken {
        log::warn!("[screenshot] readback size mismatch — dropping screenshots/{name}.png");
        *guard = None;
        return;
    }

    let path = write_png(fs, &name, &rgba, width, height);
    // Consumed either way: a failed write is not retried next frame.
    *guard = None;
    match path {
        Ok(path) => {
            let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            log::info!(
                "[screenshot] wrote {} ({}x{}, {} B)",
                path.display(),
                width,
                height,
                bytes
            );
        }
        Err(e) => log::error!("[screenshot] write screenshots/{name}.png: {e}"),
    }
}

/// File stem for a screenshot: the sanitized argument, or a UTC timestamp.
fn screenshot_name(arg: Option<&str>, unix_secs: u64) -> String {
    match arg.map(sanitize_name) {
        Some(name) if !name.is_empty() => name,
        _ => timestamp_name(unix_secs),
    }
}

/// Map every character outside `[A-Za-z0-9_-]` to `_`; empty stays empty (the
/// caller falls back to the timestamp).
fn sanitize_name(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// `YYYY-MM-DD_HH-MM-SS` (UTC) from unix seconds.
fn timestamp_name(unix_secs: u64) -> String {
    let (year, month, day, hour, min, sec) = civil_from_unix(unix_secs);
    format!("{year:04}-{month:02}-{day:02}_{hour:02}-{min:02}-{sec:02}")
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// UTC civil date-time from unix seconds (Howard Hinnant's `civil_from_days`).
fn civil_from_unix(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = (secs % 86_400) as u32;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = if month <= 2 { y + 1 } else { y };
    (year, month, day, hour, min, sec)
}

fn write_png(
    fs: &FileSystem,
    name: &str,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> io::Result<PathBuf> {
    let dir = fs.resolve_path(SCREENSHOT_DIR);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{name}.png"));
    let img = image::RgbaImage::from_raw(width, height, rgba.to_vec()).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("capture is not {}x{}x4 bytes", width, height),
        )
    })?;
    img.save_with_format(&path, image::ImageFormat::Png)
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_maps_everything_outside_the_charset_to_underscore() {
        assert_eq!(sanitize_name("base_01"), "base_01");
        assert_eq!(sanitize_name("My-Base-2"), "My-Base-2");
        // Path separators and extension dots cannot smuggle a path through.
        assert_eq!(sanitize_name("../evil"), "___evil");
        assert_eq!(sanitize_name("shot.png"), "shot_png");
        assert_eq!(sanitize_name(""), "");
        assert_eq!(sanitize_name("   "), "___");
    }

    #[test]
    fn name_prefers_argument_and_falls_back_to_timestamp() {
        assert_eq!(screenshot_name(Some("test"), 1_796_220_333), "test");
        // A fully stripped argument falls back to the timestamp default.
        assert_eq!(
            screenshot_name(Some(""), 1_796_220_333),
            "2026-12-02_14-05-33"
        );
        assert_eq!(screenshot_name(None, 0), "1970-01-01_00-00-00");
    }

    #[test]
    fn timestamps_are_utc_and_zero_padded() {
        assert_eq!(timestamp_name(0), "1970-01-01_00-00-00");
        assert_eq!(timestamp_name(86_399), "1970-01-01_23-59-59");
        assert_eq!(timestamp_name(86_400), "1970-01-02_00-00-00");
        // Leap year: 2024-02-29.
        assert_eq!(timestamp_name(1_709_164_800), "2024-02-29_00-00-00");
        assert_eq!(timestamp_name(1_796_220_333), "2026-12-02_14-05-33");
    }
}
