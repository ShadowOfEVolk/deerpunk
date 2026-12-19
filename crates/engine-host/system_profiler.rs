//! Per-phase host timings for the inspector `systems` collection (full frame).

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

#[cfg(feature = "client")]
use deerpunk_engine_renderer::RenderFrameProfile;

#[cfg(feature = "client")]
pub(crate) const GPU_PASSES: [&str; 5] = ["prepass", "hiz", "ao", "mesh", "post"];

struct PhaseWindow {
    sum_us: u64,
    last_us: u64,
}

struct ProfilerState {
    /// Accumulator for the current ~1s window. Owned keys: phase names
    /// arrive from FFI-registered schedule systems as run-time strings.
    phases: HashMap<Box<str>, PhaseWindow>,
    /// Per-frame phase values, fed only while a `profile` capture runs (the
    /// capture needs the frame-by-frame numbers the window drops). Idle
    /// frames skip this map entirely.
    frame_phases: HashMap<Box<str>, u64>,
    frame_count: u32,
    frame_wall_sum_us: u64,
    frame_wall_last_us: u64,
    period_start: Instant,
    /// Last published window (what `systems.list` returns).
    published: Value,
    /// A consumer read the window during the current period: only then is the
    /// next publish built (the window JSON is only ever read back through
    /// `snapshot_for_inspector`).
    consumer_seen: bool,
    #[cfg(feature = "client")]
    last_render: Option<RenderFrameProfile>,
}

impl ProfilerState {
    fn new() -> Self {
        Self {
            phases: HashMap::new(),
            frame_phases: HashMap::new(),
            frame_count: 0,
            frame_wall_sum_us: 0,
            frame_wall_last_us: 0,
            period_start: Instant::now(),
            published: empty_snapshot(),
            consumer_seen: false,
            #[cfg(feature = "client")]
            last_render: None,
        }
    }
}

static PROFILER: LazyLock<Mutex<ProfilerState>> =
    LazyLock::new(|| Mutex::new(ProfilerState::new()));

thread_local! {
    static FRAME_START: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

fn empty_snapshot() -> Value {
    json!({
        "frame_count": 0,
        "period_secs": 0.0,
        "summary": {
            "frame_ms_last": 0.0,
            "frame_ms_avg": 0.0,
            "fps_avg": 0.0,
        },
        "count": 0,
        "phases": [],
        "systems": [],
        "render": null,
    })
}

fn with_profiler<R>(f: impl FnOnce(&mut ProfilerState) -> R) -> R {
    let mut g = PROFILER.lock().unwrap_or_else(|p| p.into_inner());
    f(&mut g)
}

fn record_phase(state: &mut ProfilerState, name: &str, elapsed: Duration) {
    let micros = elapsed.as_micros().min(u128::from(u32::MAX)) as u64;
    let key: Box<str> = Box::from(name);
    let slot = state.phases.entry(key.clone()).or_insert(PhaseWindow {
        sum_us: 0,
        last_us: 0,
    });
    slot.sum_us += micros;
    slot.last_us = micros;
    // Frame-by-frame values only while a capture runs (relaxed flag; the
    // capture holds them for the report, the window keeps only sums).
    if crate::profile::capture_active() {
        *state.frame_phases.entry(key).or_insert(0) += micros;
    }
}

/// Mark start of a full host frame (wall-clock), including render.
pub fn begin_frame() {
    FRAME_START.set(Some(Instant::now()));
    // No-op unless a recorder is compiled in (`profiler_recorder` / tracy).
    deerpunk_engine_renderer::profile_begin_frame();
}

/// Record one named phase duration for the current frame.
pub fn record(name: &str, elapsed: Duration) {
    with_profiler(|state| record_phase(state, name, elapsed));
}

/// Record a duration given in milliseconds (e.g. render profile).
pub fn record_ms(name: &str, ms: f32) {
    if ms > 0.0 {
        record(name, Duration::from_secs_f32(ms / 1000.0));
    }
}

/// Attach GPU/encode breakdown from the client renderer (last completed frame).
#[cfg(feature = "client")]
pub fn ingest_render_profile(profile: &RenderFrameProfile) {
    with_profiler(|state| {
        state.last_render = Some(profile.clone());
    });
    // Sub-phase buckets (same frame as `frame.render`); inspector + Tracy message text.
    record_ms("render.extract_ms", profile.extract_ms);
    record_ms("render.prep_ms", profile.prep_ms);
    record_ms("render.prep_ui_ms", profile.prep_ui_ms);
    record_ms("render.prep_snapshot_ms", profile.prep_snapshot_ms);
    record_ms("render.prep_cull_ms", profile.prep_cull_ms);
    record_ms("render.prep_audio_ms", profile.prep_audio_ms);
    record_ms("render.game_frame_ui_ms", profile.game_frame_ui_ms);
    record_ms("render.surface_acquire_ms", profile.surface_acquire_ms);
    record_ms("render.total_encode_ms", profile.total_encode_ms);
    record_ms("render.after_host_ui_ms", profile.after_host_ui_ms);
    record_ms("render.encoder_finish_ms", profile.encoder_finish_ms);
    record_ms("render.queue_submit_ms", profile.queue_submit_ms);
    record_ms("render.after_present_ms", profile.after_present_ms);
}

/// RAII timer for a named phase.
pub struct Scope {
    name: Box<str>,
    start: Instant,
}

impl Scope {
    pub fn new(name: &str) -> Self {
        // No-op unless a recorder is compiled in (`profiler_recorder` / tracy).
        deerpunk_engine_renderer::gamelib_profile::zone_begin(name);
        Self {
            name: Box::from(name),
            start: Instant::now(),
        }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        record(&self.name, self.start.elapsed());
        deerpunk_engine_renderer::gamelib_profile::zone_end();
    }
}

#[inline]
pub fn scope(name: &str) -> Scope {
    Scope::new(name)
}

fn round_ms(ms: f64) -> f64 {
    (ms * 100.0).round() / 100.0
}

fn round_pct(p: f64) -> f64 {
    (p * 10.0).round() / 10.0
}

/// `summary` block of the window (frame ms + fps): the cheap part a request
/// refreshes live between publishes.
fn summary_json(state: &ProfilerState) -> Value {
    let frames = u64::from(state.frame_count.max(1));
    let frame_wall_avg_us = state.frame_wall_sum_us / frames;
    let frame_ms_avg = (frame_wall_avg_us as f64) / 1000.0;
    let frame_ms_last = (state.frame_wall_last_us as f64) / 1000.0;
    let fps_avg = if frame_ms_avg > 0.0 {
        1000.0 / frame_ms_avg
    } else {
        0.0
    };
    json!({
        "frame_ms_last": round_ms(frame_ms_last),
        "frame_ms_avg": round_ms(frame_ms_avg),
        "fps_avg": round_ms(fps_avg),
    })
}

fn build_snapshot(state: &ProfilerState) -> Value {
    let frames = u64::from(state.frame_count.max(1));
    let period_secs = state.period_start.elapsed().as_secs_f32();

    let scoped_sum_us: u64 = state.phases.values().map(|p| p.sum_us).sum();
    let unaccounted_sum_us = state.frame_wall_sum_us.saturating_sub(scoped_sum_us);

    let mut phase_rows: Vec<Value> = state
        .phases
        .iter()
        .map(|(name, win)| {
            let avg_us = win.sum_us / frames;
            let last_us = win.last_us;
            let percent = if state.frame_wall_sum_us > 0 {
                (win.sum_us as f64 / state.frame_wall_sum_us as f64) * 100.0
            } else {
                0.0
            };
            json!({
                "name": name,
                "time_ms_avg": round_ms((avg_us as f64) / 1000.0),
                "time_ms_last": round_ms((last_us as f64) / 1000.0),
                "time_us_avg": avg_us,
                "percent": round_pct(percent),
            })
        })
        .collect();

    if unaccounted_sum_us > 0 {
        let last_unaccounted = state
            .frame_wall_last_us
            .saturating_sub(state.phases.values().map(|p| p.last_us).sum());
        phase_rows.push(json!({
            "name": "frame.unaccounted",
            "time_ms_avg": round_ms((unaccounted_sum_us as f64 / frames as f64) / 1000.0),
            "time_ms_last": round_ms((last_unaccounted as f64) / 1000.0),
            "time_us_avg": unaccounted_sum_us / frames,
            "percent": round_pct(
                (unaccounted_sum_us as f64 / state.frame_wall_sum_us as f64) * 100.0,
            ),
        }));
    }

    phase_rows.sort_by(|a, b| {
        b.get("time_ms_avg")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            .partial_cmp(&a.get("time_ms_avg").and_then(|v| v.as_f64()).unwrap_or(0.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let phases_indexed: Vec<Value> = phase_rows
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut o = row.as_object().cloned().unwrap_or_default();
            o.insert("index".into(), json!(i));
            Value::Object(o)
        })
        .collect();

    #[cfg(feature = "client")]
    let render = state.last_render.as_ref().map(|p| {
        let r_speeds_ms = p.extract_ms + p.total_encode_ms;
        json!({
            "r_speeds_ms": round_ms(r_speeds_ms as f64),
            "extract_ms": round_ms(p.extract_ms as f64),
            "prep_ms": round_ms(p.prep_ms as f64),
            "encode_ms": round_ms(p.total_encode_ms as f64),
            "game_frame_ui_ms": round_ms(p.game_frame_ui_ms as f64),
            "surface_acquire_ms": round_ms(p.surface_acquire_ms as f64),
            "after_host_ui_ms": round_ms(p.after_host_ui_ms as f64),
            "encoder_finish_ms": round_ms(p.encoder_finish_ms as f64),
            "queue_submit_ms": round_ms(p.queue_submit_ms as f64),
            "after_submit_ms": round_ms(p.after_submit_ms as f64),
            "after_present_ms": round_ms(p.after_present_ms as f64),
            "after_encode_ms": round_ms(p.after_encode_ms as f64),
            "width": p.width,
            "height": p.height,
            "mesh_draws": p.mesh_draws,
            "graph_nodes": p.graph_nodes.iter().map(|node| {
                json!({
                    "name": node.name,
                    "ms": round_ms(node.ms as f64),
                    "skipped": node.skipped,
                })
            }).collect::<Vec<_>>(),
        })
    });

    #[cfg(not(feature = "client"))]
    let render: Option<Value> = None;

    json!({
        "frame_count": state.frame_count,
        "period_secs": period_secs,
        "summary": summary_json(state),
        "count": phases_indexed.len(),
        "phases": phases_indexed,
        "systems": phases_indexed,
        "render": render,
    })
}

/// Finish the frame; publish a window snapshot every ~1s.
pub fn end_frame() {
    let frame_us = FRAME_START
        .get()
        .map(|start| start.elapsed().as_micros().min(u128::from(u32::MAX)) as u64)
        .unwrap_or(0);
    FRAME_START.set(None);

    with_profiler(|state| {
        state.frame_count = state.frame_count.saturating_add(1);
        state.frame_wall_sum_us += frame_us;
        state.frame_wall_last_us = frame_us;

        if crate::profile::capture_active() {
            // Graph laps are CPU times. Sum cameras per frame, and reserve
            // the GPU table for actual device timestamps (r_speeds 3).
            #[cfg(feature = "client")]
            let gpu_passes = if let Some(profile) = &state.last_render {
                for node in profile.graph_nodes.iter().filter(|node| !node.skipped) {
                    let name = format!("render/{}", node.name).into_boxed_str();
                    *state.frame_phases.entry(name).or_default() +=
                        (node.ms * 1000.0).round() as u64;
                }
                GPU_PASSES
                    .into_iter()
                    .zip(profile.gpu_pass_ms)
                    .filter_map(|(name, ms)| ms.map(|ms| (name.to_owned(), ms as f32)))
                    .collect()
            } else {
                Vec::new()
            };
            #[cfg(not(feature = "client"))]
            let gpu_passes = Vec::new();
            let phases = state.frame_phases.drain().collect();
            crate::profile::on_host_frame(crate::profile::HostFrameSample {
                wall_us: frame_us,
                phases,
                gpu_passes,
            });
        } else {
            state.frame_phases.clear();
        }

        if state.period_start.elapsed() >= Duration::from_secs(1) {
            // Only build the window JSON while a consumer is reading it: a run
            // with no inspector attached does no profiler work per second, and
            // a consumer that reconnects gets a fresh window within one period.
            if state.consumer_seen {
                state.published = build_snapshot(state);
                state.consumer_seen = false;
            }
            state.phases.clear();
            state.frame_count = 0;
            state.frame_wall_sum_us = 0;
            state.frame_wall_last_us = 0;
            state.period_start = Instant::now();
        }
    });
}

/// Snapshot for `systems.list` (full frame breakdown).
///
/// The published window already carries the phases table and the last render
/// profile (graph nodes included), so a request in the middle of a window only
/// refreshes the cheap live summary. The full build runs at publish (once a
/// second) and for the first window — not once per request.
pub fn snapshot_for_inspector() -> Value {
    with_profiler(|state| {
        state.consumer_seen = true;
        if state.frame_count == 0 && state.phases.is_empty() {
            return state.published.clone();
        }
        let published_window = state
            .published
            .get("count")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0;
        if published_window {
            // Merge the live summary into the published window for a
            // responsive UI; every other key (phases, render) is the
            // published one, so the JSON shape is unchanged.
            let mut merged = state.published.clone();
            merged["summary"] = summary_json(state);
            return merged;
        }
        build_snapshot(state)
    })
}
