use log::{Level, LevelFilter, Log, Metadata, Record, SetLoggerError};
use std::fs::{self, File, OpenOptions};
use std::io::{stderr, stdout, IsTerminal, Write};
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// Fixed line capacity (bytes, no trailing NUL required for readers).
pub const LOG_LINE_CAP: usize = 256;
/// Ring slots — 512 × 256 ≈ 128 KiB, no heap growth.
pub const LOG_RING_CAP: usize = 512;

/// Console ANSI colors. `DEERPUNK_LOG_COLOR=auto|always|never` (default: auto = TTY).
mod ansi {
    pub const RESET: &str = "\x1b[0m";
    pub const DIM: &str = "\x1b[2m";
    pub const CYAN: &str = "\x1b[36m";
    pub const GRAY: &str = "\x1b[90m";
}

struct LogRing {
    lines: [[u8; LOG_LINE_CAP]; LOG_RING_CAP],
    lens: [u16; LOG_RING_CAP],
    /// Next write index.
    head: usize,
    /// Occupied slots (≤ LOG_RING_CAP).
    count: usize,
    /// Lines ever pushed: line `n` lives in slot `n % LOG_RING_CAP`.
    total: u64,
}

impl LogRing {
    const fn new() -> Self {
        Self {
            lines: [[0u8; LOG_LINE_CAP]; LOG_RING_CAP],
            lens: [0u16; LOG_RING_CAP],
            head: 0,
            count: 0,
            total: 0,
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        let n = bytes.len().min(LOG_LINE_CAP);
        let slot = self.head;
        self.lines[slot][..n].copy_from_slice(&bytes[..n]);
        if n < LOG_LINE_CAP {
            // leave rest stale; length gates reads
        }
        self.lens[slot] = n as u16;
        self.head = (self.head + 1) % LOG_RING_CAP;
        self.total += 1;
        if self.count < LOG_RING_CAP {
            self.count += 1;
        }
    }

    fn for_each(&self, mut f: impl FnMut(&[u8])) {
        let start = if self.count < LOG_RING_CAP {
            0
        } else {
            self.head
        };
        for i in 0..self.count {
            let idx = (start + i) % LOG_RING_CAP;
            let len = self.lens[idx] as usize;
            f(&self.lines[idx][..len]);
        }
    }
}

static LOG_RING: Mutex<LogRing> = Mutex::new(LogRing::new());

/// Iterate log lines oldest→newest (for in-game console). Callback must not log.
pub fn for_each_line(f: impl FnMut(&[u8])) {
    if let Ok(ring) = LOG_RING.lock() {
        ring.for_each(f);
    }
}

/// Drop every buffered line (in-game console Ctrl+L).
pub fn clear() {
    if let Ok(mut ring) = LOG_RING.lock() {
        ring.head = 0;
        ring.count = 0;
        ring.total = 0;
    }
}

/// Push a raw line into the ring (truncated). No heap alloc inside.
pub fn push_line_bytes(bytes: &[u8]) {
    if let Ok(mut ring) = LOG_RING.lock() {
        // Strip trailing newline for display compactness.
        let end = bytes
            .iter()
            .rposition(|&b| b != b'\n' && b != b'\r')
            .map(|i| i + 1)
            .unwrap_or(0);
        ring.push(&bytes[..end]);
    }
}

/// Number of lines pushed so far — the mark to hand to [`lines_since`].
pub fn mark() -> u64 {
    LOG_RING.lock().map(|ring| ring.total).unwrap_or(0)
}

/// Ring line number of the oldest line still stored — lines below it were
/// overwritten. A scalar read (one lock, no line copies) for readers that
/// cache lines incrementally via [`mark`] / [`lines_since`]: when this moves
/// past a cached line number, that line is gone for good.
pub fn first_line_mark() -> u64 {
    LOG_RING
        .lock()
        .map(|ring| ring.total.saturating_sub(ring.count as u64))
        .unwrap_or(0)
}

/// Call `f` with every line pushed after `mark`, oldest first; lines the
/// ring overwrote since are skipped. Returns the current mark. Callback must
/// not log.
pub fn lines_since(mark: u64, mut f: impl FnMut(&[u8])) -> u64 {
    let Ok(ring) = LOG_RING.lock() else {
        return mark;
    };
    let first_stored = ring.total.saturating_sub(ring.count as u64);
    for line in mark.max(first_stored)..ring.total {
        let idx = (line % LOG_RING_CAP as u64) as usize;
        f(&ring.lines[idx][..ring.lens[idx] as usize]);
    }
    ring.total
}

struct Logger {
    console_level: LevelFilter,
    file: Mutex<File>,
    color_console: bool,
}

/// Symphonia (Kira OGG decode) is very chatty at INFO. Warn+ still shown.
fn symphonia_info_suppressed(target: &str, level: Level) -> bool {
    if level > Level::Info {
        return false;
    }
    if !target.starts_with("symphonia") {
        return false;
    }
    !matches!(
        std::env::var("DEERPUNK_LOG_SYMPHONIA").ok().as_deref(),
        Some("1") | Some("true") | Some("yes")
    )
}

impl Log for Logger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        if symphonia_info_suppressed(metadata.target(), metadata.level()) {
            return false;
        }
        metadata.level() <= self.console_level
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let secs = now.as_secs();
        let millis = now.subsec_millis();

        let t = local_time(secs as i64);
        let timestamp = format!("{:02}:{:02}:{:02}.{:03}", t.hour, t.min, t.sec, millis);
        let level = record.level();
        let scope = scope_from_target(record.metadata().target());
        let message = record.args().to_string();

        let plain = format_line_plain(&timestamp, level, &scope, &message);
        let console = if self.color_console {
            format_line_colored(&timestamp, level, &scope, &message)
        } else {
            plain.clone()
        };

        push_line_bytes(plain.as_bytes());

        if record.level() <= LevelFilter::Warn {
            let _ = stderr().write_all(console.as_bytes());
        } else {
            let _ = stdout().write_all(console.as_bytes());
        }

        if let Ok(mut file) = self.file.lock() {
            let _ = file.write_all(plain.as_bytes());
        }
    }

    fn flush(&self) {
        if let Ok(mut file) = self.file.lock() {
            let _ = file.flush();
        }
    }
}

/// `[HH:MM:SS.mmm LEVEL] scope: message`
fn format_line_plain(timestamp: &str, level: Level, scope: &str, message: &str) -> String {
    format!(
        "[{} {}] {}: {}\n",
        timestamp,
        level.as_str(),
        scope,
        message
    )
}

fn format_line_colored(timestamp: &str, level: Level, scope: &str, message: &str) -> String {
    use ansi::*;
    let lvl_style = level_style(level);
    format!(
        "{DIM}[{RESET}{GRAY}{ts}{RESET}{DIM} {RESET}{ls}{lvl}{RESET}{DIM}]{RESET} {CYAN}{scope}{RESET}{DIM}:{RESET} {msg}\n",
        DIM = DIM,
        RESET = RESET,
        GRAY = GRAY,
        ts = timestamp,
        ls = lvl_style,
        lvl = level.as_str(),
        CYAN = CYAN,
        scope = scope,
        msg = message,
    )
}

fn level_style(level: Level) -> &'static str {
    match level {
        Level::Error => "\x1b[1m\x1b[31m",
        Level::Warn => "\x1b[1m\x1b[33m",
        Level::Info => "\x1b[1m\x1b[32m",
        Level::Debug => "\x1b[2m\x1b[34m",
        Level::Trace => "\x1b[2m\x1b[90m",
    }
}

/// Parsed [`format_line_plain`] output for the in-game console.
pub struct ParsedLogLine {
    pub timestamp: String,
    pub level: Level,
    pub scope: String,
    pub message: String,
}

/// Parse `[HH:MM:SS.mmm LEVEL] scope: message` (no trailing newline).
pub fn parse_plain_log_line(line: &str) -> Option<ParsedLogLine> {
    let line = line.trim_end_matches(['\n', '\r']);
    if !line.starts_with('[') {
        return None;
    }
    let close = line.find("] ")?;
    let header = &line[1..close];
    let rest = &line[close + 2..];
    let (scope, message) = rest.split_once(": ")?;
    let sp = header.rfind(' ')?;
    let timestamp = header[..sp].to_string();
    let level = level_from_str(&header[sp + 1..])?;
    Some(ParsedLogLine {
        timestamp,
        level,
        scope: scope.to_string(),
        message: message.to_string(),
    })
}

fn level_from_str(s: &str) -> Option<Level> {
    match s {
        "ERROR" => Some(Level::Error),
        "WARN" => Some(Level::Warn),
        "INFO" => Some(Level::Info),
        "DEBUG" => Some(Level::Debug),
        "TRACE" => Some(Level::Trace),
        _ => None,
    }
}

/// RGBA for a log level in the Nuklear console.
pub fn level_ui_color(level: Level) -> [f32; 4] {
    match level {
        Level::Error => [1.0, 0.35, 0.35, 1.0],
        Level::Warn => [1.0, 0.85, 0.35, 1.0],
        Level::Info => [0.55, 0.95, 0.55, 1.0],
        Level::Debug => [0.55, 0.75, 1.0, 1.0],
        Level::Trace => [0.55, 0.55, 0.55, 1.0],
    }
}

pub fn console_timestamp_ui_color() -> [f32; 4] {
    [0.55, 0.55, 0.55, 1.0]
}

pub fn console_scope_ui_color() -> [f32; 4] {
    [0.45, 0.85, 0.95, 1.0]
}

pub fn console_message_ui_color() -> [f32; 4] {
    [0.92, 0.92, 0.92, 1.0]
}

pub fn console_legacy_ui_color() -> [f32; 4] {
    [0.75, 0.75, 0.75, 1.0]
}

/// Shorten Rust `log` targets (`deerpunk_ui::runtime` → `ui::runtime`).
fn scope_from_target(target: &str) -> String {
    let t = target
        .strip_prefix("deerpunk_engine_")
        .or_else(|| target.strip_prefix("deerpunk_"))
        .unwrap_or(target);
    t.to_string()
}

fn console_color_enabled() -> bool {
    match std::env::var("DEERPUNK_LOG_COLOR")
        .unwrap_or_else(|_| "auto".into())
        .to_ascii_lowercase()
        .as_str()
    {
        "0" | "never" | "off" | "false" => false,
        "1" | "always" | "on" | "true" => true,
        _ => stderr().is_terminal() || stdout().is_terminal(),
    }
}
#[cfg(unix)]
extern "C" {
    fn localtime_r(t: *const i64, tm: *mut Tm) -> *mut Tm;
}

#[cfg(windows)]
extern "C" {
    fn _localtime64_s(tm: *mut Tm, t: *const i64) -> i32;
}

/// Broken-down wall-clock time in the system's local zone.
struct LocalTime {
    year: i32,
    month: u32,
    day: u32,
    hour: u32,
    min: u32,
    sec: u32,
}

/// `struct tm` as the C library fills it: the nine leading `c_int`s, then
/// the glibc/Darwin extensions (`tm_gmtoff: long`, `tm_zone: char *`) that
/// `localtime_r` WRITES on macOS — without them the call scribbles 20 bytes
/// past a 36-byte struct and corrupts the stack. The extensions are never
/// read here.
#[repr(C)]
struct Tm {
    sec: i32,
    min: i32,
    hour: i32,
    mday: i32,
    mon: i32,
    year: i32,
    wday: i32,
    yday: i32,
    isdst: i32,
    gmtoff: i64,
    zone: usize,
}

/// Local calendar time for a Unix timestamp. Falls back to UTC when the C
/// library cannot convert, so a stamp is always valid.
fn local_time(secs: i64) -> LocalTime {
    let mut tm = Tm {
        sec: 0,
        min: 0,
        hour: 0,
        mday: 0,
        mon: 0,
        year: 0,
        wday: 0,
        yday: 0,
        isdst: 0,
        gmtoff: 0,
        zone: 0,
    };
    #[cfg(unix)]
    let filled = unsafe { !localtime_r(&secs, &mut tm).is_null() };
    #[cfg(windows)]
    let filled = unsafe { _localtime64_s(&mut tm, &secs) == 0 };
    if filled {
        return LocalTime {
            year: tm.year + 1900,
            month: (tm.mon + 1) as u32,
            day: tm.mday as u32,
            hour: tm.hour as u32,
            min: tm.min as u32,
            sec: tm.sec as u32,
        };
    }
    let tod = secs.rem_euclid(86400) as u32;
    let (year, month, day) = civil_from_days(secs.div_euclid(86400));
    LocalTime {
        year,
        month,
        day,
        hour: tod / 3600,
        min: (tod % 3600) / 60,
        sec: tod % 60,
    }
}

/// Open `{log_dir}/latest.log` (typically `{gamedir}/logs`).
///
/// If `latest.log` already exists, it is renamed to `{createdate}.log`
/// (`YYYY-MM-DD_HH-MM-SS.log` from the file's creation time) before a fresh
/// `latest.log` is created.
pub fn init(console_level: LevelFilter, log_dir: impl AsRef<Path>) -> Result<(), SetLoggerError> {
    let log_dir = log_dir.as_ref();
    fs::create_dir_all(log_dir).ok();
    let path = log_dir.join("latest.log");
    rotate_latest_log(&path);
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));

    let logger = Logger {
        console_level,
        file: Mutex::new(file),
        color_console: console_color_enabled(),
    };

    log::set_boxed_logger(Box::new(logger))?;
    log::set_max_level(LevelFilter::Trace);
    Ok(())
}

/// Move existing `latest.log` → `{createdate}.log` (no-op if missing).
fn rotate_latest_log(latest: &Path) {
    if !latest.is_file() {
        return;
    }
    let Some(dir) = latest.parent() else {
        return;
    };
    let stamp = file_createdate(latest);
    let mut dest = dir.join(format!("{stamp}.log"));
    let mut n = 1u32;
    while dest.exists() {
        dest = dir.join(format!("{stamp}_{n}.log"));
        n += 1;
    }
    if fs::rename(latest, &dest).is_err() {
        let _ = fs::remove_file(latest);
    }
}

/// Local-time `YYYY-MM-DD_HH-MM-SS` from file creation time (mtime fallback).
fn file_createdate(path: &Path) -> String {
    let meta = fs::metadata(path).ok();
    let created = meta
        .as_ref()
        .and_then(|m| m.created().ok())
        .or_else(|| meta.as_ref().and_then(|m| m.modified().ok()))
        .unwrap_or_else(SystemTime::now);
    let t = local_time(
        created
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64),
    );
    format!(
        "{:04}-{:02}-{:02}_{:02}-{:02}-{:02}",
        t.year, t.month, t.day, t.hour, t.min, t.sec
    )
}

/// Howard Hinnant civil_from_days (UTC day number → Y-M-D).
fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as i32, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mark returns exactly the lines pushed after it, and nothing once
    /// the ring overwrote them.
    #[test]
    fn lines_since_returns_only_new_lines() {
        let before = mark();
        push_line_bytes(b"older\n");
        let mark = mark();
        assert!(mark > before);
        push_line_bytes(b"first");
        push_line_bytes(b"second\n");

        let mut seen = Vec::new();
        let end = lines_since(mark, |line| {
            seen.push(String::from_utf8_lossy(line).into_owned())
        });
        assert_eq!(seen, ["first", "second"]);
        assert_eq!(end, mark + 2);
        assert_eq!(lines_since(end, |_| panic!("nothing new")), end);
    }

    /// Stamps are in the system's local zone: cross-checked against the
    /// platform `date`, the only independent local clock at hand. Unix only
    /// (Windows has no `date`); minute granularity, so it cannot flake on a
    /// boundary unless the two reads straddle it.
    #[cfg(unix)]
    #[test]
    fn local_time_matches_platform_clock() {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        let t = local_time(now);
        let ours = format!("{:02}:{:02}", t.hour, t.min);
        let out = std::process::Command::new("date")
            .arg("+%H:%M")
            .output()
            .expect("spawn date");
        let theirs = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        assert_eq!(ours, theirs);
    }
}
