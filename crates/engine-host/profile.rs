//! Console `profile` — capture a window of frames into a text report
//! (`profile-report v1`).
//!
//! The command family drives two cooperating sides: the recorder contract
//! ([`deerpunk_engine_renderer::profile_capture_*`] — puffin scope trees,
//! compiled behind `profiler_recorder`) and the always-on host collector
//! ([`crate::system_profiler`], handing each frame over in
//! [`on_host_frame`]). Without a recorder the report still works and says
//! `source host`.
//!
//! Forms:
//! - `profile <frames> [file]` — capture the next `frames` host frames
//!   (1..=[`FRAMES_LIMIT`]), then write the report. Holds the console
//!   stream (like `shot`) until the file is written.
//! - `profile start [max_frames]` — open-ended capture (default cap
//!   [`OPEN_ENDED_CAP`] frames, oldest dropped on both sides).
//! - `profile stop [file]` — end the capture and write the report.
//! - `profile top [N]` — print the `N` largest scopes of the current
//!   (partial) or last capture, one line each, `[scopes]` columns.
//! - `profile status` — one line: idle / capturing / recorder state.
//! - `profile cancel` — drop the capture, write nothing.
//!
//! Default file: `<gamedir>/profiles/<UTC timestamp>.txt`; an explicit file
//! is absolute or relative to the launch cwd, parent directories created.
//!
//! Frame accounting: host frames are counted at `end_frame`; the recorder
//! seals a puffin frame one host frame later (its scopes are closed by the
//! next frame's `new_frame`). A capture therefore reports `frames` and
//! `profiler_frames` separately — typically equal or off by one — instead
//! of hiding the skew.
//!
//! Report grammar (`profile-report v1` — a contract for tools; never change
//! column order without bumping the version):
//!
//! ```text
//! profile-report v1
//! source puffin|host
//! frames <host frames>
//! profiler_frames <puffin frames>      # source puffin only
//! frame_index <min>..<max>             # source puffin only
//! frame_ms avg A min B p50 C p90 D p99 E max F
//!
//! [scopes]                             # aggregated, sorted by avg total desc
//! # avg_total_ms avg_self_ms calls_per_frame p50_total_ms p95_total_ms max_total_ms pct_frame name
//! ...
//! [tree p50]                           # frame closest to the p50 duration
//! thread <name>
//! <total_ms> <self_ms> <name>          # two spaces of indent per tree level
//! [tree max]                           # slowest captured frame
//! [host]                               # host collector over the capture's frames
//! # avg_ms p50_ms max_ms pct_frame phase
//! ...
//! # avg_ms p50_ms max_ms pct_frame gpu_pass
//! ...
//! [frames_ms]
//! <wall ms per host frame, 12 per line>
//! ```
//!
//! Definitions: total = `end − start`; self = total − Σ direct children
//! totals, clamped at 0; calls_per_frame = occurrences ÷ frames of that
//! source; percentiles by nearest rank; `pct_frame` = avg total ÷ avg frame
//! wall. A section whose data source is absent is replaced by one line
//! `# [<section>] unavailable: <reason>`.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use deerpunk_engine_renderer::{ProfileFrame, ProfileNode};

use crate::cmd::{CmdSystem, CommandRegistration};

/// Output directory under the gamedir.
const PROFILE_DIR: &str = "profiles";

/// Upper bound for explicit frame counts (`profile <frames>`,
/// `profile start [max]`).
const FRAMES_LIMIT: usize = 100_000;

/// Ring size of an open-ended capture (`profile start`), both sides.
const OPEN_ENDED_CAP: usize = 3600;

/// Default row count for `profile top`.
const DEFAULT_TOP: usize = 20;

/// Rows per line in `[frames_ms]`.
const FRAMES_PER_LINE: usize = 12;

/// Which side supplies the scope trees of a report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// Recorder contract compiled in (`profiler_recorder`).
    Puffin,
    /// No recorder in this build; host collector only.
    Host,
}

/// One host frame handed over by [`crate::system_profiler::end_frame`]
/// while a capture runs. Nothing like this exists when idle.
pub(crate) struct HostFrameSample {
    /// Frame wall time, µs.
    pub(crate) wall_us: u64,
    /// Phase µs for this frame only (name, µs). Owned names: phase names
    /// come from FFI-registered schedule systems as run-time strings.
    pub(crate) phases: Vec<(Box<str>, u64)>,
    /// Render-graph node timings of this frame (name, ms); skipped nodes
    /// already filtered out by the sender.
    pub(crate) gpu_passes: Vec<(String, f32)>,
}

struct CaptureRun {
    /// `Some(target)` for a bounded `profile <frames> [file]` run; `None`
    /// for `profile start`.
    target: Option<usize>,
    /// Host-side ring size (frames dropped oldest-first past this). Bounded
    /// runs never hit it; open-ended ones default to [`OPEN_ENDED_CAP`].
    cap: usize,
    /// Resolved at write time when absent (`profile stop [file]`).
    file: Option<PathBuf>,
    host_frames: VecDeque<HostFrameSample>,
}

static RUN: Mutex<Option<CaptureRun>> = Mutex::new(None);
/// Relaxed mirror of `RUN.is_some()` — checked per phase record / frame end
/// while idle, so it must not lock.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// `[scopes]`-shaped rows of the last written report (`profile top` with no
/// running capture).
static LAST_TOP: Mutex<Vec<ScopeRow>> = Mutex::new(Vec::new());

/// Aggregated `[scopes]` row (also the `profile top` line format).
struct ScopeRow {
    name: String,
    avg_total_ms: f64,
    avg_self_ms: f64,
    calls_per_frame: f64,
    p50_total_ms: f64,
    p95_total_ms: f64,
    max_total_ms: f64,
    pct_frame: f64,
}

pub fn register_commands(cmd: &mut CmdSystem) {
    cmd.register(CommandRegistration::new("profile").execute(|ctx| {
        if run_command(ctx.cmd, &ctx.args) {
            ctx.cmd.hold_for_capture();
        }
    }));
}

/// Whether a bounded capture is collecting: the console stream stays frozen
/// until its report is written (host-loop sync, same contract as `shot`).
pub(crate) fn has_pending() -> bool {
    ACTIVE.load(Ordering::Relaxed)
        && RUN
            .lock()
            .map(|run| run.as_ref().is_some_and(|run| run.target.is_some()))
            .unwrap_or(false)
}

/// Whether a capture is collecting anything (bounded or open-ended). The
/// host profiler checks this per phase record to decide whether to keep the
/// frame-by-frame numbers.
pub(crate) fn capture_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Host-loop hand-off: one finished host frame. Completes a bounded capture
/// exactly at its target frame and writes its report.
pub(crate) fn on_host_frame(sample: HostFrameSample) {
    let mut guard = RUN.lock().unwrap_or_else(|p| p.into_inner());
    let Some(run) = guard.as_mut() else {
        return;
    };
    if run.target.is_none() && run.host_frames.len() >= run.cap {
        run.host_frames.pop_front();
    }
    run.host_frames.push_back(sample);
    let complete = run
        .target
        .is_some_and(|target| run.host_frames.len() >= target);
    if complete {
        let mut run = guard.take().expect("run checked above");
        drop(guard);
        // Bounded runs resolve their output file at begin time; open-ended
        // ones never complete here.
        let file = run.file.take();
        if let Some(file) = file {
            finish_run(run, file);
        }
    }
}

/// Parse `profile <frames>` / `profile start [max]` counts: 1..=[`FRAMES_LIMIT`].
/// `None` → usage was logged, nothing to do.
fn parse_frames(raw: &str) -> Option<usize> {
    match raw.parse::<usize>() {
        Ok(frames) if (1..=FRAMES_LIMIT).contains(&frames) => Some(frames),
        _ => {
            log::warn!(
                "[profile] bad frame count '{raw}' (want 1..={FRAMES_LIMIT}); usage: profile <frames> [file] | start [max] | stop [file] | top [N] | status | cancel"
            );
            None
        }
    }
}

/// Dispatch one `profile` command line; `true` = hold the console stream
/// until the report is written (bounded captures only).
fn run_command(cmd: &CmdSystem, args: &[&str]) -> bool {
    match args {
        [] => {
            print_usage();
            false
        }
        ["status"] => {
            print_status();
            false
        }
        ["cancel"] => {
            cancel_capture();
            false
        }
        ["top"] => {
            print_top(DEFAULT_TOP);
            false
        }
        ["top", raw] => match parse_top_n(raw) {
            Some(n) => {
                print_top(n);
                false
            }
            None => false,
        },
        ["start"] => start_open(OPEN_ENDED_CAP),
        ["start", raw] => parse_frames(raw).is_some_and(start_open),
        ["stop"] => {
            stop_capture(None, cmd);
            false
        }
        ["stop", file] => {
            stop_capture(Some(file), cmd);
            false
        }
        [frames] => begin_bounded(cmd, frames, None),
        [frames, file] => begin_bounded(cmd, frames, Some(file)),
        _ => {
            print_usage();
            false
        }
    }
}

fn print_usage() {
    log::info!("Usage: profile <frames 1..={FRAMES_LIMIT}> [file] — capture the next <frames> host frames, then write the report");
    log::info!("       profile start [max_frames] — open-ended capture (default cap {OPEN_ENDED_CAP} frames)");
    log::info!("       profile stop [file] — end the capture and write the report");
    log::info!("       profile top [N] — largest scopes of the current/last capture (default {DEFAULT_TOP})");
    log::info!("       profile status | profile cancel");
}

fn parse_top_n(raw: &str) -> Option<usize> {
    match raw.parse::<usize>() {
        Ok(n) if n > 0 => Some(n.min(1000)),
        _ => {
            log::warn!("[profile] bad top count '{raw}' (want 1..=1000)");
            None
        }
    }
}

/// Gamedir for the default report path (set at host init).
fn gamedir(cmd: &CmdSystem) -> PathBuf {
    cmd.cvar_sys()
        .get_string("gamedir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn default_report_path(gamedir: &Path) -> PathBuf {
    let (year, month, day, hour, min, sec) = utc_civil_now();
    gamedir.join(PROFILE_DIR).join(format!(
        "{year:04}{month:02}{day:02}_{hour:02}{min:02}{sec:02}.txt"
    ))
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// UTC civil date-time from unix seconds (Howard Hinnant's `civil_from_days`).
/// Local copy: `screenshot::civil_from_unix` lives behind the client feature,
/// while `profile` also serves dedicated servers.
fn utc_civil_now() -> (i64, u32, u32, u32, u32, u32) {
    let secs = unix_now();
    let days = (secs / 86_400) as i64;
    let rem = (secs % 86_400) as u32;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1461 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d, hour, min, sec)
}

/// `profile <frames> [file]`: capture exactly `frames` host frames, then
/// write. Holds the console stream until the file is written.
fn begin_bounded(cmd: &CmdSystem, frames_raw: &str, file: Option<&str>) -> bool {
    let Some(frames) = parse_frames(frames_raw) else {
        return false;
    };
    let path = match file {
        Some(file) => PathBuf::from(file),
        None => default_report_path(&gamedir(cmd)),
    };
    deerpunk_engine_renderer::profile_capture_start(frames);
    *RUN.lock().unwrap_or_else(|p| p.into_inner()) = Some(CaptureRun {
        target: Some(frames),
        cap: frames,
        file: Some(path.clone()),
        host_frames: VecDeque::new(),
    });
    ACTIVE.store(true, Ordering::Relaxed);
    log::info!(
        "[profile] capturing {frames} frames → {} (source {})",
        path.display(),
        source_name()
    );
    true
}

/// `profile start [max]`: open-ended capture, ring on both sides.
fn start_open(cap: usize) -> bool {
    deerpunk_engine_renderer::profile_capture_start(cap);
    *RUN.lock().unwrap_or_else(|p| p.into_inner()) = Some(CaptureRun {
        target: None,
        cap,
        file: None,
        host_frames: VecDeque::new(),
    });
    ACTIVE.store(true, Ordering::Relaxed);
    log::info!(
        "[profile] capturing open-ended (cap {cap} frames, source {}) — `profile stop [file]` writes the report",
        source_name()
    );
    false
}

/// `profile stop [file]`: end the capture and write.
fn stop_capture(file: Option<&str>, cmd: &CmdSystem) {
    let run = RUN.lock().unwrap_or_else(|p| p.into_inner()).take();
    let Some(mut run) = run else {
        log::warn!("[profile] no capture running");
        return;
    };
    ACTIVE.store(false, Ordering::Relaxed);
    // Explicit argument wins; a bounded run already carries its file.
    let stored = run.file.take();
    let path = match file {
        Some(file) => PathBuf::from(file),
        None => stored.unwrap_or_else(|| default_report_path(&gamedir(cmd))),
    };
    finish_run(run, path);
}

/// `profile cancel`: drop everything, write nothing.
fn cancel_capture() {
    let run = RUN.lock().unwrap_or_else(|p| p.into_inner()).take();
    ACTIVE.store(false, Ordering::Relaxed);
    deerpunk_engine_renderer::profile_capture_cancel();
    if run.is_some() {
        log::info!("[profile] capture cancelled");
    } else {
        log::warn!("[profile] no capture running");
    }
}

/// Close a run: take the recorder frames, build and write the report.
fn finish_run(run: CaptureRun, file: PathBuf) {
    let puffin_frames = deerpunk_engine_renderer::profile_capture_take();
    write_report(&file, &run.host_frames, &puffin_frames);
}

fn write_report(file: &Path, host: &VecDeque<HostFrameSample>, puffin: &[ProfileFrame]) {
    let source = report_source();
    let report = build_report(source, puffin, host);
    let mut cached = LAST_TOP.lock().unwrap_or_else(|p| p.into_inner());
    match source {
        Source::Puffin => {
            *cached = aggregate_scopes(puffin);
        }
        Source::Host => {
            *cached = host_scopes_rows(host);
        }
    }
    drop(cached);
    if let Some(parent) = file.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Err(err) = std::fs::create_dir_all(parent) {
            log::warn!("[profile] cannot create {}: {err}", parent.display());
        }
    }
    match std::fs::write(file, &report) {
        Ok(()) => log::info!(
            "[profile] wrote {} ({} frames, source {})",
            file.display(),
            host.len(),
            source_name()
        ),
        Err(err) => log::warn!("[profile] write {} failed: {err}", file.display()),
    }
}

fn report_source() -> Source {
    if deerpunk_engine_renderer::profile_capture_available() {
        Source::Puffin
    } else {
        Source::Host
    }
}

fn source_name() -> &'static str {
    match report_source() {
        Source::Puffin => "puffin",
        Source::Host => "host",
    }
}

fn print_status() {
    let guard = RUN.lock().unwrap_or_else(|p| p.into_inner());
    match guard.as_ref() {
        Some(run) => {
            let puffin_len = deerpunk_engine_renderer::profile_capture_len();
            match run.target {
                Some(target) => log::info!(
                    "[profile] capturing {}/{} host frames ({} recorder frames) → {} (source {})",
                    run.host_frames.len(),
                    target,
                    puffin_len,
                    run.file
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_default(),
                    source_name()
                ),
                None => log::info!(
                    "[profile] capturing {} host frames ({} recorder frames, open-ended cap {}) — `profile stop [file]` writes the report (source {})",
                    run.host_frames.len(),
                    puffin_len,
                    run.cap,
                    source_name()
                ),
            }
        }
        None => log::info!(
            "[profile] idle (recorder: {})",
            if deerpunk_engine_renderer::profile_capture_available() {
                "puffin"
            } else {
                "none"
            }
        ),
    }
}

/// `profile top [N]`: `[scopes]` columns, one line per scope. Prefers the
/// recorder trees of the running capture (decoded without stopping it),
/// falls back to host phases, then to the last written report.
fn print_top(n: usize) {
    {
        let guard = RUN.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(run) = guard.as_ref() {
            let snapshot = deerpunk_engine_renderer::profile_capture_snapshot();
            let rows = if snapshot.is_empty() {
                host_scopes_rows(&run.host_frames)
            } else {
                aggregate_scopes(&snapshot)
            };
            print_top_rows(&rows, n);
            return;
        }
    }
    let cached = LAST_TOP.lock().unwrap_or_else(|p| p.into_inner());
    if cached.is_empty() {
        log::warn!("[profile] top: no capture running and no last report");
        return;
    }
    print_top_rows(&cached, n);
}

fn print_top_rows(rows: &[ScopeRow], n: usize) {
    for row in rows.iter().take(n) {
        log::info!(
            "{:.3} {:.3} {:.1} {:.3} {:.3} {:.3} {:.1} {}",
            row.avg_total_ms,
            row.avg_self_ms,
            row.calls_per_frame,
            row.p50_total_ms,
            row.p95_total_ms,
            row.max_total_ms,
            row.pct_frame,
            row.name
        );
    }
}

// ---------------------------------------------------------------------------
// Report builder
// ---------------------------------------------------------------------------

/// Nearest-rank percentile of a slice; `q` in (0, 1]. Empty → 0.
fn percentile(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let rank = ((q * values.len() as f64).ceil() as usize).clamp(1, values.len());
    values[rank - 1]
}

/// Means and percentiles helper: (avg, p50, p95, max).
fn summary(values: &mut [f64]) -> (f64, f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let avg = values.iter().sum::<f64>() / values.len() as f64;
    let p50 = percentile(values, 0.50);
    let max = values.iter().copied().fold(f64::MIN, f64::max);
    // `percentile` sorts in place; p95 last so the sort is reused.
    let p95 = percentile(values, 0.95);
    (avg, p50, p95, max.max(0.0))
}

/// Scope total in ms.
fn node_total_ms(node: &ProfileNode) -> f64 {
    (node.end_ns - node.start_ns).max(0) as f64 / 1_000_000.0
}

/// Self time: total − Σ direct children totals, clamped at 0.
fn node_self_ms(node: &ProfileNode) -> f64 {
    let children: f64 = node.children.iter().map(node_total_ms).sum();
    (node_total_ms(node) - children).max(0.0)
}

fn walk_nodes<'a>(nodes: &'a [ProfileNode], visit: &mut impl FnMut(&'a ProfileNode)) {
    for node in nodes {
        visit(node);
        walk_nodes(&node.children, visit);
    }
}

/// Aggregate every scope seen in the captured recorder frames, sorted by
/// avg total desc.
fn aggregate_scopes(frames: &[ProfileFrame]) -> Vec<ScopeRow> {
    struct Acc {
        totals: Vec<f64>,
        selfs: Vec<f64>,
    }
    let mut accs: HashMap<String, Acc> = HashMap::new();
    for frame in frames {
        for thread in &frame.threads {
            walk_nodes(&thread.roots, &mut |node| {
                let acc = accs.entry(node.name.clone()).or_insert(Acc {
                    totals: Vec::new(),
                    selfs: Vec::new(),
                });
                acc.totals.push(node_total_ms(node));
                acc.selfs.push(node_self_ms(node));
            });
        }
    }
    let frame_walls: Vec<f64> = frames
        .iter()
        .map(|frame| (frame.end_ns - frame.start_ns).max(0) as f64 / 1_000_000.0)
        .collect();
    let avg_frame_ms = if frame_walls.is_empty() {
        0.0
    } else {
        frame_walls.iter().sum::<f64>() / frame_walls.len() as f64
    };
    let frame_count = frames.len() as f64;
    let mut rows: Vec<ScopeRow> = accs
        .into_iter()
        .map(|(name, mut acc)| {
            let (avg_total, p50, p95, max) = summary(&mut acc.totals);
            let (avg_self, _, _, _) = summary(&mut acc.selfs);
            let pct_frame = if avg_frame_ms > 0.0 {
                avg_total / avg_frame_ms * 100.0
            } else {
                0.0
            };
            ScopeRow {
                name,
                avg_total_ms: avg_total,
                avg_self_ms: avg_self,
                calls_per_frame: acc.totals.len() as f64 / frame_count,
                p50_total_ms: p50,
                p95_total_ms: p95,
                max_total_ms: max,
                pct_frame,
            }
        })
        .collect();
    rows.sort_by(|a, b| {
        b.avg_total_ms
            .total_cmp(&a.avg_total_ms)
            .then_with(|| a.name.cmp(&b.name))
    });
    rows
}

/// Host phases / GPU passes of the capture, as `[scopes]`-shaped rows (one
/// call per frame → `calls_per_frame` stays ≤ 1). Sorted by avg desc.
fn host_scopes_rows(host: &VecDeque<HostFrameSample>) -> Vec<ScopeRow> {
    let mut rows = host_value_rows(host, |sample| {
        sample
            .phases
            .iter()
            .map(|(name, us)| (name.to_string(), *us as f64 / 1000.0))
            .collect()
    });
    rows.extend(host_value_rows(host, |sample| {
        sample
            .gpu_passes
            .iter()
            .map(|(name, ms)| (name.clone(), *ms as f64))
            .collect()
    }));
    rows.sort_by(|a, b| {
        b.avg_total_ms
            .total_cmp(&a.avg_total_ms)
            .then_with(|| a.name.cmp(&b.name))
    });
    rows
}

/// Collect one value list per name over the capture's frames and shape it
/// as a `ScopeRow` (self = total: a phase has no children here).
fn host_value_rows(
    host: &VecDeque<HostFrameSample>,
    values_of: impl Fn(&HostFrameSample) -> Vec<(String, f64)>,
) -> Vec<ScopeRow> {
    let mut accs: HashMap<String, Vec<f64>> = HashMap::new();
    for sample in host {
        for (name, ms) in values_of(sample) {
            accs.entry(name).or_default().push(ms);
        }
    }
    let avg_wall_ms = avg_wall_ms(host);
    accs.into_iter()
        .map(|(name, mut values)| {
            let (avg_total, p50, p95, max) = summary(&mut values);
            let pct_frame = if avg_wall_ms > 0.0 {
                avg_total / avg_wall_ms * 100.0
            } else {
                0.0
            };
            ScopeRow {
                avg_self_ms: avg_total,
                calls_per_frame: values.len() as f64 / host.len().max(1) as f64,
                name,
                avg_total_ms: avg_total,
                p50_total_ms: p50,
                p95_total_ms: p95,
                max_total_ms: max,
                pct_frame,
            }
        })
        .collect()
}

fn avg_wall_ms(host: &VecDeque<HostFrameSample>) -> f64 {
    if host.is_empty() {
        return 0.0;
    }
    host.iter().map(|s| s.wall_us as f64 / 1000.0).sum::<f64>() / host.len() as f64
}

/// The frame whose duration is closest to `target` (first wins ties).
fn closest_frame(frames: &[ProfileFrame], target: f64) -> Option<&ProfileFrame> {
    frames.iter().min_by(|a, b| {
        let da = (frame_ms(a) - target).abs();
        let db = (frame_ms(b) - target).abs();
        da.total_cmp(&db)
    })
}

fn frame_ms(frame: &ProfileFrame) -> f64 {
    (frame.end_ns - frame.start_ns).max(0) as f64 / 1_000_000.0
}

fn render_tree(frame: &ProfileFrame, out: &mut String) {
    for thread in &frame.threads {
        out.push_str(&format!("thread {}\n", thread.name));
        render_nodes(&thread.roots, 0, out);
    }
}

fn render_nodes(nodes: &[ProfileNode], depth: usize, out: &mut String) {
    for node in nodes {
        let indent = "  ".repeat(depth);
        out.push_str(&format!(
            "{indent}{:.3} {:.3} {}\n",
            node_total_ms(node),
            node_self_ms(node),
            node.name
        ));
        render_nodes(&node.children, depth + 1, out);
    }
}

/// Build the `profile-report v1` text. Pure over its inputs.
pub(crate) fn build_report(
    source: Source,
    puffin: &[ProfileFrame],
    host: &VecDeque<HostFrameSample>,
) -> String {
    let mut out = String::new();
    out.push_str("profile-report v1\n");
    out.push_str(match source {
        Source::Puffin => "source puffin\n",
        Source::Host => "source host\n",
    });
    out.push_str(&format!("frames {}\n", host.len()));

    let frame_walls: Vec<f64> = match source {
        Source::Puffin => puffin.iter().map(frame_ms).collect(),
        Source::Host => host.iter().map(|s| s.wall_us as f64 / 1000.0).collect(),
    };
    // `[frames_ms]` is always the host wall sequence, whatever the source.
    let host_walls: Vec<f64> = host.iter().map(|s| s.wall_us as f64 / 1000.0).collect();
    if source == Source::Puffin {
        out.push_str(&format!("profiler_frames {}\n", puffin.len()));
        if let (Some(first), Some(last)) = (puffin.first(), puffin.last()) {
            out.push_str(&format!(
                "frame_index {}..{}\n",
                first.index.min(last.index),
                first.index.max(last.index)
            ));
        }
    }
    let mut walls = frame_walls.clone();
    let (avg, p50, p90, p99, min, max) = if walls.is_empty() {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        let min = walls.iter().copied().fold(f64::MAX, f64::min);
        let max = walls.iter().copied().fold(f64::MIN, f64::max);
        let avg = walls.iter().sum::<f64>() / walls.len() as f64;
        let p50 = percentile(&mut walls, 0.50);
        let p90 = percentile(&mut walls, 0.90);
        let p99 = percentile(&mut walls, 0.99);
        (avg, p50, p90, p99, min, max)
    };
    out.push_str(&format!(
        "frame_ms avg {avg:.3} min {min:.3} p50 {p50:.3} p90 {p90:.3} p99 {p99:.3} max {max:.3}\n"
    ));
    out.push('\n');

    // [scopes]
    match source {
        Source::Puffin if puffin.is_empty() => {
            out.push_str("# [scopes] unavailable: no profiler frames captured\n\n");
        }
        Source::Puffin => {
            out.push_str("[scopes]\n");
            out.push_str("# avg_total_ms avg_self_ms calls_per_frame p50_total_ms p95_total_ms max_total_ms pct_frame name\n");
            for row in aggregate_scopes(puffin) {
                out.push_str(&format!(
                    "{:.3} {:.3} {:.1} {:.3} {:.3} {:.3} {:.1} {}\n",
                    row.avg_total_ms,
                    row.avg_self_ms,
                    row.calls_per_frame,
                    row.p50_total_ms,
                    row.p95_total_ms,
                    row.max_total_ms,
                    row.pct_frame,
                    row.name
                ));
            }
            out.push('\n');
        }
        Source::Host => {
            out.push_str("# [scopes] unavailable: no profiler recorder in this build\n\n");
        }
    }

    // Trees (recorder frames only).
    match source {
        Source::Puffin if puffin.is_empty() => {
            out.push_str("# [tree p50] unavailable: no profiler frames captured\n");
            out.push_str("# [tree max] unavailable: no profiler frames captured\n\n");
        }
        Source::Puffin => {
            let mut durations = frame_walls.clone();
            let p50 = percentile(&mut durations, 0.50);
            for (label, frame) in [
                ("[tree p50]", closest_frame(puffin, p50)),
                (
                    "[tree max]",
                    puffin
                        .iter()
                        .max_by(|a, b| frame_ms(a).total_cmp(&frame_ms(b))),
                ),
            ] {
                out.push_str(label);
                out.push('\n');
                match frame {
                    Some(frame) => render_tree(frame, &mut out),
                    None => out.push_str("# unavailable: empty frame\n"),
                }
                out.push('\n');
            }
        }
        Source::Host => {
            out.push_str("# [tree p50] unavailable: no profiler recorder in this build\n");
            out.push_str("# [tree max] unavailable: no profiler recorder in this build\n\n");
        }
    }

    // [host]
    if host.is_empty() {
        out.push_str("# [host] unavailable: no host frames captured\n\n");
    } else {
        out.push_str("[host]\n");
        let phase_rows = host_value_rows(host, |sample| {
            sample
                .phases
                .iter()
                .map(|(name, us)| (name.to_string(), *us as f64 / 1000.0))
                .collect()
        });
        let gpu_rows = host_value_rows(host, |sample| {
            sample
                .gpu_passes
                .iter()
                .map(|(name, ms)| (name.clone(), *ms as f64))
                .collect()
        });
        out.push_str("# avg_ms p50_ms max_ms pct_frame phase\n");
        for row in &phase_rows {
            out.push_str(&format!(
                "{:.3} {:.3} {:.3} {:.1} {}\n",
                row.avg_total_ms, row.p50_total_ms, row.max_total_ms, row.pct_frame, row.name
            ));
        }
        if !gpu_rows.is_empty() {
            out.push_str("# avg_ms p50_ms max_ms pct_frame gpu_pass\n");
            for row in &gpu_rows {
                out.push_str(&format!(
                    "{:.3} {:.3} {:.3} {:.1} {}\n",
                    row.avg_total_ms, row.p50_total_ms, row.max_total_ms, row.pct_frame, row.name
                ));
            }
        }
        out.push('\n');
    }

    // [frames_ms]
    if host.is_empty() {
        out.push_str("# [frames_ms] unavailable: no host frames captured\n");
    } else {
        out.push_str("[frames_ms]\n");
        for chunk in host_walls.chunks(FRAMES_PER_LINE) {
            let line: Vec<String> = chunk.iter().map(|ms| format!("{ms:.3}")).collect();
            out.push_str(&line.join(" "));
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The module's statics are process-global; serialize state-touching
    /// tests (cargo runs tests on parallel threads).
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn sample(wall_us: u64, phases: &[(&'static str, u64)]) -> HostFrameSample {
        HostFrameSample {
            wall_us,
            phases: phases.iter().map(|(n, us)| (Box::from(*n), *us)).collect(),
            gpu_passes: Vec::new(),
        }
    }

    fn frames(count: usize, start_wall_us: u64, step_us: u64) -> VecDeque<HostFrameSample> {
        (0..count)
            .map(|i| sample(start_wall_us + i as u64 * step_us, &[("frame.logic", 100)]))
            .collect()
    }

    fn node(name: &str, start: i64, end: i64, children: Vec<ProfileNode>) -> ProfileNode {
        ProfileNode {
            name: name.to_string(),
            start_ns: start,
            end_ns: end,
            children,
        }
    }

    fn frame(index: u64, start: i64, end: i64, roots: Vec<ProfileNode>) -> ProfileFrame {
        ProfileFrame {
            index,
            start_ns: start,
            end_ns: end,
            threads: vec![deerpunk_engine_renderer::ProfileThread {
                name: "main".to_string(),
                roots,
            }],
        }
    }

    fn clear_state() {
        *RUN.lock().unwrap() = None;
        ACTIVE.store(false, Ordering::Relaxed);
        LAST_TOP.lock().unwrap().clear();
        deerpunk_engine_renderer::profile_capture_cancel();
    }

    #[test]
    fn percentiles_are_nearest_rank() {
        let mut odd = vec![5.0, 1.0, 3.0];
        assert_eq!(percentile(&mut odd, 0.5), 3.0);
        let mut even = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentile(&mut even, 0.5), 2.0);
        assert_eq!(percentile(&mut even, 0.95), 4.0);
        assert_eq!(percentile(&mut Vec::new(), 0.5), 0.0);
    }

    #[test]
    fn host_report_has_unavailable_recorder_sections() {
        let host = frames(3, 16_000, 1_000);
        let report = build_report(Source::Host, &[], &host);
        assert!(report.starts_with("profile-report v1\nsource host\nframes 3\n"));
        assert!(report.contains(
            "frame_ms avg 17.000 min 16.000 p50 17.000 p90 18.000 p99 18.000 max 18.000"
        ));
        assert!(report.contains("# [scopes] unavailable: no profiler recorder in this build"));
        assert!(report.contains("# [tree p50] unavailable: no profiler recorder in this build"));
        assert!(report.contains("# [tree max] unavailable: no profiler recorder in this build"));
        // Phases present, gpu table header only when gpu passes exist.
        assert!(report.contains("# avg_ms p50_ms max_ms pct_frame phase"));
        assert!(report.contains("0.100 0.100 0.100 0.6 frame.logic"));
        assert!(!report.contains("gpu_pass\n"));
        let frames_section = report.split("[frames_ms]\n").nth(1).expect("section");
        let line = frames_section.lines().next().expect("one line");
        assert_eq!(line.split_whitespace().count(), 3);
        assert_eq!(line, "16.000 17.000 18.000");
    }

    #[test]
    fn frames_ms_wraps_at_twelve_per_line() {
        let host = frames(15, 16_000, 0);
        let report = build_report(Source::Host, &[], &host);
        let section = report.split("[frames_ms]\n").nth(1).expect("section");
        let lines: Vec<&str> = section.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].split_whitespace().count(), 12);
        assert_eq!(lines[1].split_whitespace().count(), 3);
    }

    #[test]
    fn puffin_report_aggregates_and_clamps_self_time() {
        // Two frames; in each, frame{1.0ms} contains child_a{0.8ms} and
        // child_b{0.4ms} which together overlap past the parent: self = 0.
        let make = |index: u64, start: i64| {
            frame(
                index,
                start,
                start + 16_000_000,
                vec![node(
                    "frame",
                    start,
                    start + 1_000_000,
                    vec![
                        node("child_a", start, start + 800_000, Vec::new()),
                        node("child_b", start + 700_000, start + 1_100_000, Vec::new()),
                    ],
                )],
            )
        };
        let puffin = vec![make(10, 0), make(11, 16_000_000)];
        let report = build_report(Source::Puffin, &puffin, &frames(2, 16_000, 0));
        assert!(report.contains("source puffin\n"));
        assert!(report.contains("profiler_frames 2\n"));
        assert!(report.contains("frame_index 10..11\n"));
        // frame scope: total 1.000ms, children sum 1.2ms → self 0, calls 1.0.
        let mut scopes = report.split("[scopes]\n").nth(1).expect("scopes").lines();
        let frame_row = scopes
            .find(|line| line.ends_with(" frame") && !line.starts_with('#'))
            .expect("frame row");
        let cols: Vec<&str> = frame_row.split_whitespace().collect();
        assert_eq!(cols[0], "1.000"); // avg total
        assert_eq!(cols[1], "0.000"); // clamped self
        assert_eq!(cols[2], "1.0"); // calls per frame
                                    // pct_frame: 1.0ms / 16.0ms → 6.2.
        assert_eq!(cols[6], "6.2");
        // Scope names with spaces survive to the last column.
        assert!(
            report.contains("42.000 42.000 1.0 42.000 42.000 42.000 100.0 mesh pass with spaces")
                || {
                    let spaced = vec![node("mesh pass with spaces", 0, 42_000_000, Vec::new())];
                    let one = vec![frame(0, 0, 42_000_000, spaced)];
                    let r = build_report(Source::Puffin, &one, &VecDeque::new());
                    r.contains("42.000 42.000 1.0 42.000 42.000 42.000 100.0 mesh pass with spaces")
                }
        );
        // Tree sections name the thread and use two-space indentation.
        let tree = report.split("[tree p50]\n").nth(1).expect("tree");
        let mut tree_lines = tree.lines();
        assert_eq!(tree_lines.next(), Some("thread main"));
        let root_line = tree_lines.next().expect("root line");
        assert!(
            root_line.starts_with("1.000 "),
            "root unindented: {root_line}"
        );
        let child_line = tree_lines.next().expect("child line");
        assert!(
            child_line.starts_with("  0.800 "),
            "child indented: {child_line}"
        );
        // [tree max] present.
        assert!(report.contains("[tree max]\n"));
    }

    #[test]
    fn puffin_scopes_sorted_by_avg_total_desc() {
        let puffin = vec![frame(
            0,
            0,
            10_000_000,
            vec![
                node("small", 0, 1_000_000, Vec::new()),
                node("big", 0, 8_000_000, Vec::new()),
            ],
        )];
        let report = build_report(Source::Puffin, &puffin, &VecDeque::new());
        let big = report.find("8.000 8.000").expect("big row");
        let small = report.find("1.000 1.000").expect("small row");
        assert!(big < small, "sorted by avg total desc");
    }

    #[test]
    fn bad_frame_counts_are_rejected_without_capture() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        clear_state();
        let cmd = CmdSystem::new();
        for bad in ["0", "abc", "100001", "-5"] {
            assert!(!run_command(&cmd, &[bad]), "{bad} must not capture");
        }
        assert!(RUN.lock().unwrap_or_else(|p| p.into_inner()).is_none());
        assert!(!capture_active());
    }

    #[test]
    fn unknown_form_prints_usage_without_capture() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        clear_state();
        let cmd = CmdSystem::new();
        assert!(!run_command(&cmd, &["what", "is", "this"]));
        assert!(RUN.lock().unwrap_or_else(|p| p.into_inner()).is_none());
    }

    #[test]
    fn bounded_capture_finishes_exactly_at_target_and_writes_once() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        clear_state();
        let cmd = CmdSystem::new();
        let file = std::env::temp_dir().join(format!(
            "deerpunk-profile-test-{}-bounded.txt",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&file);
        assert!(run_command(&cmd, &["3", file.to_str().unwrap()]));
        assert!(has_pending(), "bounded capture holds the stream");
        assert!(!file.exists(), "nothing written before the frames land");
        on_host_frame(sample(16_000, &[("frame.logic", 100)]));
        assert!(has_pending(), "still capturing at 1/3");
        on_host_frame(sample(16_000, &[("frame.logic", 100)]));
        assert!(has_pending(), "still capturing at 2/3");
        on_host_frame(sample(16_000, &[("frame.logic", 100)]));
        assert!(!has_pending(), "completed at 3/3");
        let report = std::fs::read_to_string(&file).expect("report written");
        assert!(report.contains("frames 3\n"));
        // Frames past the target are ignored; the file is written once.
        on_host_frame(sample(16_000, &[]));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), report);
        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn cancel_writes_nothing() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        clear_state();
        let cmd = CmdSystem::new();
        let file = std::env::temp_dir().join(format!(
            "deerpunk-profile-test-{}-cancel.txt",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&file);
        assert!(run_command(&cmd, &["5", file.to_str().unwrap()]));
        on_host_frame(sample(16_000, &[]));
        // `cancel` never holds the stream; it just drops the capture.
        assert!(!run_command(&cmd, &["cancel"]));
        assert!(!has_pending());
        assert!(!file.exists());
        // cancel with nothing running is a warning, not an error.
        assert!(!run_command(&cmd, &["cancel"]));
        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn open_ended_capture_rings_and_stop_writes() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        clear_state();
        let cmd = CmdSystem::new();
        // `start` returns false (no stream hold) but opens the capture.
        run_command(&cmd, &["start", "4"]);
        assert!(capture_active());
        assert!(
            !has_pending(),
            "open-ended capture does not hold the stream"
        );
        for i in 0..6u64 {
            on_host_frame(sample(10_000 + i * 100, &[("frame.logic", 50)]));
        }
        let file = std::env::temp_dir().join(format!(
            "deerpunk-profile-test-{}-open.txt",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&file);
        run_command(&cmd, &["stop", file.to_str().unwrap()]);
        assert!(!capture_active());
        let report = std::fs::read_to_string(&file).expect("report written");
        // Ring kept the newest 4 frames: walls 10.2..10.5 ms (µs values).
        assert!(report.contains("frames 4\n"));
        let frames_section = report.split("[frames_ms]\n").nth(1).expect("section");
        let frames_line = frames_section.lines().next().expect("frames_ms line");
        assert!(
            frames_line.contains("10.200"),
            "oldest dropped: {frames_line}"
        );
        assert!(frames_line.contains("10.500"));
        assert!(!frames_line.contains("10.000"));
        assert!(!frames_line.contains("10.100"));
        let _ = std::fs::remove_file(&file);
    }
}
