//! Console `screenshot [name]` — save the next rendered frame as a PNG.
//!
//! The command only queues the capture on the client renderer
//! ([`Renderer::capture_request`]); the host frame loop polls
//! [`Renderer::capture_take`] until the one-frame readback lands, then writes
//! `screenshots/<name>.png` under the gamedir. A lost capture is dropped with
//! a warning after [`CAPTURE_FRAME_BUDGET`] rendered frames so nothing can
//! hang. The commands queued behind a capture wait until its file is written
//! ([`CmdSystem::hold_for_capture`]). Same command → frame-loop hand-off
//! pattern as `demo_console`.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use deerpunk_engine_renderer::Renderer;

use crate::cmd::{CmdSystem, CommandRegistration};
use crate::fs::FileSystem;
use std::time::{SystemTime, UNIX_EPOCH};

/// Output directory under the gamedir.
const SCREENSHOT_DIR: &str = "screenshots";

/// Rendered frames a queued capture may take to land. The readback normally
/// lands after 1–2 frames; counted in frames, not seconds, so a heavily
/// loaded machine (slow frames) does not lose captures.
pub(crate) const CAPTURE_FRAME_BUDGET: u32 = 600;

/// One `screenshot` request waiting for the renderer readback.
struct PendingCapture {
    /// Sanitized file stem (no directory, no extension).
    name: String,
    /// Explicit output file (`shot <file.png>`); `None` → write
    /// `screenshots/<name>.png` under the gamedir like the `screenshot`
    /// command.
    file: Option<PathBuf>,
    /// Rendered frames left for the readback to land ([`CAPTURE_FRAME_BUDGET`]);
    /// one is spent per `frame_tick` without a landed frame.
    frames_left: u32,
}

static PENDING: Mutex<Option<PendingCapture>> = Mutex::new(None);

/// Whether a one-shot capture is queued and waiting for its readback. The
/// host loop flushes it before honoring `quit`, so `shot <file>; quit` still
/// writes the file (the capture lands on the next rendered frame).
pub(crate) fn has_pending_capture() -> bool {
    PENDING
        .lock()
        .map(|pending| pending.is_some())
        .unwrap_or(false)
}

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
                file: None,
                frames_left: CAPTURE_FRAME_BUDGET,
            });
            ctx.cmd.hold_for_capture();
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
    register_file_shot_command(cmd, "shot", false);
    register_file_shot_command(cmd, "shot_ui", true);
}

/// `shot "<file.png>"` / `shot_ui "<file.png>"` — capture the next rendered
/// frame to an explicit file, without / with HUD and UI. Same capture path
/// as the inspector `frame.step` capture.
fn register_file_shot_command(cmd: &mut CmdSystem, name: &'static str, ui: bool) {
    cmd.register(CommandRegistration::new(name).execute(move |ctx| {
        let Some(path) = ctx.args.first() else {
            log::info!("Usage: {name} <file.png> (absolute, or relative to the launch cwd)");
            return;
        };
        let path = path.to_string();
        let Some(client) = ctx.cmd.client_engine_mut() else {
            log::warn!("[{name}] no client engine");
            return;
        };
        let renderer = client.renderer_mut();
        let mut queued = queue_frame_capture(renderer, ui);
        if !queued {
            // Same retry as inspector `frame.step`: settle + consume a stale
            // capture, then queue again.
            drain_frame_capture(renderer);
            queued = queue_frame_capture(renderer, ui);
        }
        if !queued {
            log::warn!("[{name}] capture refused (renderer busy or no surface)");
            return;
        }
        let path_buf = PathBuf::from(&path);
        // The capture path never creates directories — do it up front so a
        // `shot <dir>/<file>.png` does not fail at write time.
        if let Some(parent) = path_buf.parent().filter(|p| !p.as_os_str().is_empty()) {
            if let Err(e) = std::fs::create_dir_all(parent) {
                log::warn!("[{name}] cannot create {}: {e}", parent.display());
            }
        }
        *PENDING.lock().unwrap() = Some(PendingCapture {
            name: name.to_string(),
            file: Some(path_buf),
            frames_left: CAPTURE_FRAME_BUDGET,
        });
        ctx.cmd.hold_for_capture();
        log::info!("[{name}] queued next frame → {path}");
    }));
}

/// What `frame_tick` does with a queued capture whose readback has not landed
/// on the latest rendered frame.
#[derive(Debug, PartialEq, Eq)]
enum CapturePoll {
    /// Keep the capture; frames left of its budget.
    Wait(u32),
    /// Budget spent: drop the request.
    Drop,
}

fn poll_pending(frames_left: u32) -> CapturePoll {
    if frames_left > 1 {
        CapturePoll::Wait(frames_left - 1)
    } else {
        CapturePoll::Drop
    }
}

/// Frame-loop poll: take the captured frame when the readback lands and
/// write it — `shot <file>` writes the explicit file, otherwise
/// `screenshots/<name>.png` under the gamedir. No-op while nothing is pending.
pub(crate) fn frame_tick(renderer: &mut Renderer, fs: &FileSystem) {
    let mut guard = PENDING.lock().unwrap();
    let Some(pending) = guard.as_ref() else {
        return;
    };
    let (name, file, frames_left) = (
        pending.name.clone(),
        pending.file.clone(),
        pending.frames_left,
    );

    // First call probes the size: `-1` keeps the frame and reports the dims.
    let mut width = 0u32;
    let mut height = 0u32;
    let mut rgba: Vec<u8> = Vec::new();
    let mut taken = false;
    for _ in 0..2 {
        match renderer.capture_take(&mut rgba, &mut width, &mut height) {
            0 => break, // readback still in flight
            1 => {
                taken = true;
                break;
            }
            _ => rgba.resize(width as usize * height as usize * 4, 0),
        }
    }
    // A frame that landed is written even past the budget — a slow frame
    // loop is not a lost capture. Only a readback that never lands is dropped.
    if !taken {
        match poll_pending(frames_left) {
            CapturePoll::Wait(left) => {
                guard.as_mut().unwrap().frames_left = left;
                return;
            }
            CapturePoll::Drop => {
                log::warn!(
                    "[screenshot] no captured frame within {CAPTURE_FRAME_BUDGET} frames — dropped screenshots/{name}.png"
                );
                *guard = None;
                return;
            }
        }
    }

    let outcome = match &file {
        Some(file) => write_png_file(file, &rgba, width, height).map(|_| file.clone()),
        None => write_png(fs, &name, &rgba, width, height).map_err(|e| e.to_string()),
    };
    // Consumed either way: a failed write is not retried next frame.
    *guard = None;
    match outcome {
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
        Err(e) => match &file {
            Some(file) => log::error!("[screenshot] write {}: {e}", file.display()),
            None => log::error!("[screenshot] write screenshots/{name}.png: {e}"),
        },
    }
}

/// Queue a one-frame capture on the renderer (`ui` → post-UI copy, menu and
/// HUD in). Shared by the console `screenshot` flow and the inspector
/// `frame.step` capture. `false` = refused (capture already in flight or no
/// surface).
pub(crate) fn queue_frame_capture(renderer: &mut Renderer, ui: bool) -> bool {
    if ui {
        renderer.capture_request_after_ui()
    } else {
        renderer.capture_request()
    }
}

/// Settle + consume a stale in-flight capture so a fresh request can be
/// queued.
pub(crate) fn drain_frame_capture(renderer: &mut Renderer) {
    renderer.settle_capture();
    let mut scratch = Vec::new();
    let (mut width, mut height) = (0u32, 0u32);
    // `-1` keeps the frame and reports the required size; resize + retake.
    for _ in 0..2 {
        match renderer.capture_take(&mut scratch, &mut width, &mut height) {
            -1 => scratch.resize(width as usize * height as usize * 4, 0),
            _ => return, // consumed (1) or nothing in flight (0)
        }
    }
}

/// Settle the readback and hand out the captured frame (tightly packed
/// RGBA8 + dims); `None` when the readback did not land.
pub(crate) fn settle_frame_capture(renderer: &mut Renderer) -> Option<(Vec<u8>, u32, u32)> {
    renderer.settle_capture();
    let mut rgba = Vec::new();
    let (mut width, mut height) = (0u32, 0u32);
    // First call with an empty buffer reports the size (`-1` keeps the
    // frame; same two-call pattern as the `screenshot` frame tick).
    match renderer.capture_take(&mut rgba, &mut width, &mut height) {
        1 => Some((rgba, width, height)),
        -1 => {
            rgba.resize(width as usize * height as usize * 4, 0);
            (renderer.capture_take(&mut rgba, &mut width, &mut height) == 1)
                .then_some((rgba, width, height))
        }
        _ => None,
    }
}

/// Encode + write an RGBA8 frame as PNG to an explicit file path (the
/// console `shot` / `shot_ui` output file); the parent directory must
/// already exist.
pub(crate) fn write_png_file(
    path: &Path,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<(), String> {
    let png = encode_png(rgba, width, height, 0)?;
    std::fs::write(path, &png.bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

/// File stem for a screenshot: the sanitized argument, or a UTC timestamp.
/// Also the naming rule for inspector `frame.step` captures.
pub(crate) fn screenshot_name(arg: Option<&str>, unix_secs: u64) -> String {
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

pub(crate) fn unix_now() -> u64 {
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

/// A PNG with the dimensions of the image it holds (not of the frame it was
/// downscaled from).
#[derive(Debug)]
pub(crate) struct EncodedPng {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Encode RGBA8 bytes as PNG, downscaled to `max_width` (aspect preserved)
/// when `0 < max_width < width`; `max_width: 0` keeps the native size.
pub(crate) fn encode_png(
    rgba: &[u8],
    width: u32,
    height: u32,
    max_width: u32,
) -> Result<EncodedPng, String> {
    let mut img = image::RgbaImage::from_raw(width, height, rgba.to_vec())
        .ok_or_else(|| format!("capture is not {width}x{height}x4 bytes"))?;
    if 0 < max_width && max_width < width {
        let scaled_h = ((u64::from(height) * u64::from(max_width) + u64::from(width) / 2)
            / u64::from(width))
        .max(1) as u32;
        img = image::imageops::thumbnail(&img, max_width, scaled_h);
    }
    let (width, height) = (img.width(), img.height());
    let mut bytes = Vec::new();
    img.write_to(
        &mut std::io::Cursor::new(&mut bytes),
        image::ImageFormat::Png,
    )
    .map_err(|e| format!("png encode: {e}"))?;
    Ok(EncodedPng {
        bytes,
        width,
        height,
    })
}

/// Encode + write a `frame.step` capture as `screenshots/<name>.png` under
/// the gamedir (same naming and directory as the console `screenshot`
/// command). Returns the PNG (for the inline base64) and the file path.
pub(crate) fn capture_png(
    fs: &FileSystem,
    name: &str,
    rgba: &[u8],
    width: u32,
    height: u32,
    max_width: u32,
) -> Result<(EncodedPng, PathBuf), String> {
    let png = encode_png(rgba, width, height, max_width)?;
    let dir = fs.resolve_path(SCREENSHOT_DIR);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join(format!("{name}.png"));
    std::fs::write(&path, &png.bytes).map_err(|e| e.to_string())?;
    Ok((png, path))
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
    let png =
        encode_png(rgba, width, height, 0).map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
    std::fs::write(&path, png.bytes)?;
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

    #[test]
    fn encode_png_produces_a_decodable_image() {
        let (width, height) = (16u32, 12u32);
        let rgba = vec![128u8; (width * height * 4) as usize];
        let png = encode_png(&rgba, width, height, 0).expect("encode");
        assert_eq!(&png.bytes[..8], b"\x89PNG\r\n\x1a\n");
        let img = image::load_from_memory(&png.bytes).expect("decode");
        assert_eq!((png.width, png.height), (width, height));
        assert_eq!((img.width(), img.height()), (width, height));
    }

    #[test]
    fn encode_png_downscales_preserving_aspect() {
        let (width, height) = (64u32, 48u32);
        let rgba = vec![7u8; (width * height * 4) as usize];
        // Half width → half height (aspect kept, rounding to nearest).
        let png = encode_png(&rgba, width, height, 32).expect("encode");
        let img = image::load_from_memory(&png.bytes).expect("decode");
        assert_eq!((png.width, png.height), (32, 24));
        assert_eq!((img.width(), img.height()), (32, 24));
        // `max_width` >= width (and 0) keeps the native size.
        for max_width in [0, width, width * 2] {
            let png = encode_png(&rgba, width, height, max_width).expect("encode");
            let img = image::load_from_memory(&png.bytes).expect("decode");
            assert_eq!((png.width, png.height), (width, height));
            assert_eq!((img.width(), img.height()), (width, height));
        }
        // Byte count mismatch is named, not silent.
        let err = encode_png(&rgba[..8], width, height, 0).unwrap_err();
        assert!(err.contains("64x48"), "error must name the dims: {err}");
    }

    #[test]
    fn capture_budget_counts_down_in_frames_then_drops() {
        assert_eq!(
            poll_pending(CAPTURE_FRAME_BUDGET),
            CapturePoll::Wait(CAPTURE_FRAME_BUDGET - 1)
        );
        assert_eq!(poll_pending(2), CapturePoll::Wait(1));
        assert_eq!(poll_pending(1), CapturePoll::Drop);
        assert_eq!(poll_pending(0), CapturePoll::Drop);
    }
}
