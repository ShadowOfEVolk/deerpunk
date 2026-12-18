//! deerpunk showcase client — renderer test scene menu, glTF scene loading,
//! free camera, time-of-day sun/sky.
//!
//! Shape follows the ohmyblock client gamelib (`crates/client`): the host
//! loads this cdylib and calls `client_init` / `client_frame` /
//! `client_pre_render` / `client_scene_flushed` / `client_shutdown`.
//!
//! Scene lifetime: the engine destroys every client entity whenever the
//! client (re)connects or disconnects (`flush_client_scene`), so a test scene
//! is loaded only once the client is in game, and `client_scene_flushed`
//! drops the handles to entities the engine already destroyed.

#[path = "../../maze.rs"]
mod maze;

mod board;
mod flycam;
mod prediction;
mod scenes;

use std::cell::RefCell;
use std::ffi::c_void;
use std::path::Path;
use std::time::Duration;

use deerpunk_engine_api::input::{KEY_A, KEY_D, KEY_E, KEY_ESCAPE, KEY_LSHIFT, KEY_S, KEY_W};
use deerpunk_engine_common::components::{AnimationPlayer, CameraComponent, TransformComponent};
use deerpunk_engine_ffi::ClientInitData;
use deerpunk_engine_gltf::{
    unload_scene, GltfError, GltfLoadOptions, GltfScene, LoadProgress, LoadStage, SceneLoad,
};
use deerpunk_engine_sdk::{install_engine, install_gamelib_logger, EngineApi, EntityId};
use glam::{Quat, Vec3};

use crate::flycam::{
    FlyCam, MoveAxes, Smoothing, CVAR_LOOK_SMOOTHING, CVAR_MOVE_SMOOTHING, LOOK_SMOOTHING,
    MOVE_SMOOTHING,
};
use crate::scenes::TestScene;

/// RmlUi document under `gamedir/ui/widgets/<name>.rml`.
const MENU_DOC: &str = "main_menu";
/// Full-screen loading document shown while a staged scene load runs (the
/// menu is hidden then; see [`begin_load`] / [`end_load`]).
const LOADING_DOC: &str = "loading_screen";
/// Listen-server world name; the showcase server does not key anything on it.
const SHOWCASE_MAP: &str = "showcase";
/// USB HID scancode for Q — the SDK has no `KEY_Q` constant.
const KEY_Q: u32 = 20;

/// The `day` preset's sun: direction toward the sun, irradiance in w — `PI`
/// puts a white lambertian facing it at 1.0 before tone mapping (see
/// `shaders/inc/pbr_lighting.wgsl`). Anchors the time-of-day model
/// ([`TOD_KEYS`]), so the default look stays exactly this. The Bistro carries
/// no lights of its own.
const SUN_DIR: [f32; 4] = [0.55, 0.3, 0.78, std::f32::consts::PI];
/// Sky dome horizon haze (linear rgb) with the sun-side glow in w; also the
/// horizon end of the hemispheric sky ambient. `day`-preset anchor.
const HORIZON: [f32; 4] = [0.22, 0.26, 0.33, 0.35];
/// Sky dome zenith (linear rgb): the other end of the sky ambient.
/// `day`-preset anchor.
const ZENITH: [f32; 3] = [0.08, 0.19, 0.43];

/// Sun elevation at the `day` preset hour, as `z` = sin of elevation, read
/// from [`SUN_DIR`] so the arc peaks exactly at the fixed look.
const DAY_Z: f32 = SUN_DIR[2];

/// Time-of-day sun path. The sun rises at [`TOD_SUNRISE`], sets at
/// [`TOD_SUNSET`], and the arc passes through [`DAY_Z`] exactly at the `day`
/// preset hour; colors key on the sun's z ([`TOD_KEYS`]), so presets and
/// arbitrary hours share one table. Below the horizon the sun's slot carries
/// moonlight (mirrored azimuth, usable elevation, the table's night colors),
/// which keeps the `night` preset's shadows readable. The engine's direct sun
/// term is scalar white (`set_scene_lighting` w), so warmth is carried by the
/// horizon/zenith colors, not by the light itself.
const TOD_SUNRISE: f32 = 6.0;
const TOD_SUNSET: f32 = 19.0;
/// Hour the arc peaks at — the `day` preset, i.e. the old fixed look. Also
/// the default of the archived `cl_tod_hour` cvar ([`CVAR_TOD_HOUR`]).
const TOD_DAY_HOUR: f32 = 13.0;
/// Time of day in hours, archived to `configs/config.cfg`: `tod`, the
/// fastpanel slider and the console all read/write this one cvar, and the
/// last value relaunches with the scene.
const CVAR_TOD_HOUR: &str = "cl_tod_hour";
/// Azimuth drift per hour: shadows sweep across the street as the day runs,
/// without ever aligning with it (the camera looks along the street).
const TOD_AZ_RATE: f32 = 11.0_f32.to_radians();
/// Moonlight irradiance: a 160th of the day's `PI`, so a moonlit white wall
/// sits near 1/160 — dark enough that the lamps (a quarter of daylight, see
/// `with_emissive_scale`) own the night once eye adaptation has opened up.
/// How deep below the horizon the sun must sink for the moon to reach full
/// strength follows.
const TOD_MOON_IRR: f32 = std::f32::consts::PI / 160.0;
const TOD_MOON_FADE_Z: f32 = 0.208; // sin 12°
/// Moon elevation window (sin 25°..45°): high enough that the sky shader
/// renders its disc white, not warm.
const TOD_MOON_MIN_Z: f32 = 0.423;
const TOD_MOON_MAX_Z: f32 = 0.707;

/// One elevation key of the [`TOD_KEYS`] look table (`z` = sin of the sun's
/// elevation; keys ascend by it).
#[derive(Clone, Copy)]
struct TodKey {
    z: f32,
    /// Direct light irradiance (`sun_dir.w`; scalar white by engine API).
    irradiance: f32,
    /// Horizon haze (linear rgb) + sun-side glow in w.
    horizon: [f32; 4],
    /// Zenith color (linear rgb).
    zenith: [f32; 3],
    /// Sky palette day factor: 1 = day dome, 0 = night dome (stars, moon).
    day_k: f32,
}

/// The whole time-of-day look, keyed by sun elevation (degrees in the
/// comments). Interpolated linearly; clamped at both ends. Tuning lives here.
const TOD_KEYS: [TodKey; 7] = [
    // −12°: full night — moonlight only, cool dome, stars.
    TodKey {
        z: -0.208,
        irradiance: TOD_MOON_IRR,
        horizon: [0.0035, 0.005, 0.011, 0.002],
        zenith: [0.0012, 0.0022, 0.006],
        day_k: 0.0,
    },
    // −6°: late dusk, moon fading in, last glow at the horizon.
    TodKey {
        z: -0.105,
        irradiance: 0.05,
        horizon: [0.018, 0.018, 0.032, 0.04],
        zenith: [0.005, 0.009, 0.022],
        day_k: 0.05,
    },
    // 0°: horizon fire, direct light already grazing.
    TodKey {
        z: 0.0,
        irradiance: 0.38,
        horizon: [0.80, 0.36, 0.16, 1.10],
        zenith: [0.10, 0.13, 0.30],
        day_k: 0.20,
    },
    // +4°: the `sunset` preset — warm rim light, long shadows.
    TodKey {
        z: 0.070,
        irradiance: 0.95,
        horizon: [0.92, 0.46, 0.20, 1.25],
        zenith: [0.13, 0.17, 0.35],
        day_k: 0.42,
    },
    // +10°: golden hour.
    TodKey {
        z: 0.174,
        irradiance: 1.55,
        horizon: [0.60, 0.44, 0.30, 0.75],
        zenith: [0.12, 0.21, 0.43],
        day_k: 0.80,
    },
    // +22°: working morning/evening light, near-neutral.
    TodKey {
        z: 0.375,
        irradiance: 2.30,
        horizon: [0.34, 0.36, 0.37, 0.50],
        zenith: [0.10, 0.20, 0.43],
        day_k: 0.97,
    },
    // The `day` anchor: today's fixed look, verbatim consts.
    TodKey {
        z: DAY_Z,
        irradiance: SUN_DIR[3],
        horizon: HORIZON,
        zenith: ZENITH,
        day_k: 1.0,
    },
];

/// Console/menu presets: token → hour (the `sunset` hour keeps the disc a
/// little above the horizon so the street keeps rim light).
const TOD_PRESETS: [(&str, f32); 6] = [
    ("dawn", 6.5),
    ("morning", 8.5),
    ("day", TOD_DAY_HOUR),
    ("evening", 17.5),
    ("sunset", 18.75),
    ("night", 1.0),
];

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

fn lerp4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
        lerp(a[3], b[3], t),
    ]
}

/// Sun z (sin of elevation) at `hour`: a half-sine from sunrise to sunset,
/// normalized to pass through [`DAY_Z`] exactly at [`TOD_DAY_HOUR`].
fn sun_z(hour: f32) -> f32 {
    let day_len = TOD_SUNSET - TOD_SUNRISE;
    let arg = std::f32::consts::PI * (hour - TOD_SUNRISE) / day_len;
    DAY_Z * arg.sin() / (std::f32::consts::PI * (TOD_DAY_HOUR - TOD_SUNRISE) / day_len).sin()
}

/// Sun azimuth (radians) at `hour`, drifting [`TOD_AZ_RATE`] per hour from
/// the azimuth read off [`SUN_DIR`].
fn sun_azimuth(hour: f32) -> f32 {
    let day_az = SUN_DIR[1].atan2(SUN_DIR[0]);
    day_az + (hour - TOD_DAY_HOUR) * TOD_AZ_RATE
}

/// Look table entry for sun elevation `z`: exact at the ends, linear between
/// keys (keys ascend by z, so a z inside the table always brackets).
fn tod_key(z: f32) -> TodKey {
    if z <= TOD_KEYS[0].z {
        return TOD_KEYS[0];
    }
    if z >= TOD_KEYS[TOD_KEYS.len() - 1].z {
        return TOD_KEYS[TOD_KEYS.len() - 1];
    }
    TOD_KEYS
        .windows(2)
        .find_map(|pair| {
            let (a, b) = (pair[0], pair[1]);
            if z > b.z {
                return None;
            }
            let t = (z - a.z) / (b.z - a.z);
            Some(TodKey {
                z,
                irradiance: lerp(a.irradiance, b.irradiance, t),
                horizon: lerp4(a.horizon, b.horizon, t),
                zenith: lerp3(a.zenith, b.zenith, t),
                day_k: lerp(a.day_k, b.day_k, t),
            })
        })
        .unwrap_or(TOD_KEYS[TOD_KEYS.len() - 1])
}

/// Lighting for `hour`: direction toward the light (the sun above the
/// horizon, the mirrored moon below), horizon haze + glow, zenith and day_k.
/// xyz is unit by construction; w is the scalar irradiance — moonlight fades
/// in as the sun sinks, so the direction flip at sunset carries no pop.
fn tod_light(hour: f32) -> ([f32; 4], [f32; 4], [f32; 3], f32) {
    let z = sun_z(hour);
    let key = tod_key(z);
    let mut irradiance = key.irradiance;
    let dir = if z >= 0.0 {
        let horiz = (1.0 - z * z).sqrt();
        let az = sun_azimuth(hour);
        [az.cos() * horiz, az.sin() * horiz, z]
    } else {
        let mz = (-z).clamp(TOD_MOON_MIN_Z, TOD_MOON_MAX_Z);
        let horiz = (1.0 - mz * mz).sqrt();
        let az = sun_azimuth(hour) + std::f32::consts::PI;
        irradiance *= smoothstep(0.0, -TOD_MOON_FADE_Z, z);
        [az.cos() * horiz, az.sin() * horiz, mz]
    };
    (
        [dir[0], dir[1], dir[2], irradiance],
        key.horizon,
        key.zenith,
        key.day_k,
    )
}

/// `13:00 · day` for the menu label and the console echo, plus the active
/// preset token ("" = custom hour, no button highlighted).
fn tod_label(hour: f32) -> (String, &'static str) {
    let mut h = hour.floor() as i32;
    let mut m = ((hour - hour.floor()) * 60.0).round() as i32;
    if m >= 60 {
        h = (h + 1) % 24;
        m = 0;
    }
    let preset = TOD_PRESETS
        .iter()
        .find(|(_, ph)| (*ph - hour).abs() < 0.005)
        .map(|(name, _)| *name);
    let label = match preset {
        Some(name) => format!("{h:02}:{m:02} · {name}"),
        None => format!("{h:02}:{m:02} · custom"),
    };
    (label, preset.unwrap_or(""))
}

/// Uniform hour in [0, 24) from wall-clock sub-second nanos (a dev command;
/// no better entropy needed).
fn random_hour() -> f32 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    (nanos as f32 / 1_000_000_000.0) * 24.0
}

/// `21` / `21.5` / `21:30` → hour in [0, 24), wrapped.
fn parse_hour_arg(arg: &str) -> Option<f32> {
    let hour = if let Some((h, m)) = arg.split_once(':') {
        let minutes: f32 = m.parse().ok()?;
        if !(0.0..60.0).contains(&minutes) {
            return None;
        }
        h.parse::<f32>().ok()? + minutes / 60.0
    } else {
        arg.parse().ok()?
    };
    Some(hour.rem_euclid(24.0))
}

/// The frame's time of day, read fresh from `cl_tod_hour` so the console and
/// the fastpanel slider take effect on the next frame: out-of-range hours
/// wrap into [0, 24) (like the `tod +/-` arithmetic) and a non-numeric or
/// non-finite value falls back to the `day` default.
fn read_tod_hour(api: &EngineApi) -> f32 {
    let raw = api.cvar.get_f32_or(CVAR_TOD_HOUR, TOD_DAY_HOUR);
    if raw.is_finite() {
        raw.rem_euclid(24.0)
    } else {
        TOD_DAY_HOUR
    }
}

const DEFAULT_FOV_Y: f32 = 75.0_f32.to_radians();

/// CPU time per frame spent advancing a staged scene load
/// (`SceneLoad::step` always finishes the work item it started, so a single
/// slow item can overshoot the budget).
const LOAD_BUDGET: Duration = Duration::from_millis(8);

/// Frames between selecting a test and opening its staged load: the loading
/// screen gets a presented frame before the load's budget starts spending
/// (it stays visible for the whole load).
const LOAD_DELAY_FRAMES: u8 = 2;

/// A staged scene load the client drives a few milliseconds per frame, plus
/// the last progress it pushed to the menu (`set_progress` fires only on
/// `(stage, done)` changes).
struct ActiveLoad {
    load: SceneLoad,
    last_pushed: Option<(LoadStage, u32)>,
}

struct ClientState {
    api: Option<&'static EngineApi>,
    /// Client-world component ids (resolved before the first spawn).
    transform_id: u64,
    camera_id: u64,
    cam_entity: EntityId,
    cam: FlyCam,
    menu_visible: bool,
    /// Show the menu on the first frame (UI/RmlUi is ready by then, not during `client_init`).
    menu_pending: bool,
    esc_was_down: bool,
    /// `v1:host:start_listen_map` sent and the listen server is not up yet.
    join_started: bool,
    /// Last selected test, kept for `test_restart`.
    selected: Option<&'static TestScene>,
    /// The selected test's scene is still to load (once the client is in game).
    pending: bool,
    /// Frames left before a pending load (see [`LOAD_DELAY_FRAMES`]).
    load_countdown: u8,
    /// The staged load in flight (opened once the client is in game).
    load: Option<ActiveLoad>,
    /// The prediction test's board (`test prediction` only; `None` otherwise).
    board: Option<board::Board>,
    /// Client-side prediction for the board's three inputs.
    pred: prediction::Prediction,
    /// Pawn entity the camera is parented to (prediction test; `None` =
    /// free camera). The engine's view root requires the camera to be in the
    /// pawn's subtree, and the native simorg stamp runs on the view pawn.
    cam_attached: Option<EntityId>,
    /// `client_scene_flushed` ran since the last frame: every entity is gone.
    flushed: bool,
    current: Option<GltfScene>,
}

impl Default for ClientState {
    fn default() -> Self {
        Self {
            api: None,
            transform_id: 0,
            camera_id: 0,
            cam_entity: 0,
            cam: FlyCam::new([0.0, 0.0, 1.7], 0.0, 0.0),
            // The document loads hidden; `menu_visible` must start `false` or
            // the first-frame `set_menu(true)` becomes a cached-flag no-op
            // and the menu never shows.
            menu_visible: false,
            menu_pending: true,
            esc_was_down: false,
            join_started: false,
            selected: None,
            pending: false,
            load_countdown: 0,
            load: None,
            board: None,
            pred: prediction::Prediction::default(),
            cam_attached: None,
            flushed: false,
            current: None,
        }
    }
}

thread_local! {
    static STATE: RefCell<ClientState> = RefCell::new(ClientState::default());
}

fn with_state<R>(f: impl FnOnce(&mut ClientState) -> R) -> Option<R> {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        if st.api.is_none() {
            return None;
        }
        Some(f(&mut st))
    })
}

fn console_open(api: &EngineApi) -> bool {
    api.cvar.get_f32_or("cl_console_show", 0.0) != 0.0
}

/// Camera orientation quaternion for a yaw/pitch pair (engine Z-up, +Y forward).
fn cam_rotation(yaw: f32, pitch: f32) -> Quat {
    Quat::from_rotation_z(-yaw) * Quat::from_rotation_x(pitch)
}

/// Run one menu Lua snippet (`TestMenu.*`), quoting string literals.
fn run_lua(api: &EngineApi, code: String) {
    if let Err(e) = api.ui.lua_eval(&code) {
        log::warn!("[showcase-cl] menu lua: {e}");
    }
}

/// A single-quoted Lua string literal with `\` and `'` escaped.
fn lua_str(text: &str) -> String {
    let mut quoted = String::with_capacity(text.len() + 2);
    quoted.push('\'');
    for c in text.chars() {
        match c {
            '\\' => quoted.push_str("\\\\"),
            '\'' => quoted.push_str("\\'"),
            _ => quoted.push(c),
        }
    }
    quoted.push('\'');
    quoted
}

/// Show the loading screen for a test and hide the menu behind it
/// (`LoadingScreen.begin_load`). Document visibility is engine state, so the
/// swap happens here; the Lua side only fills the card.
fn begin_load(api: &EngineApi, st: &mut ClientState, entry: &TestScene) {
    run_lua(
        api,
        format!(
            "if LoadingScreen then LoadingScreen.begin_load({}, {}) end",
            lua_str(entry.name),
            lua_str(entry.file)
        ),
    );
    let _ = api.ui.show(LOADING_DOC);
    set_menu(api, st, false);
}

/// Loading progress for the loading screen (`LoadingScreen.set_progress`),
/// label per stage.
fn set_progress(api: &EngineApi, progress: LoadProgress) {
    let label = match progress.stage {
        LoadStage::Buffers => "Reading geometry".to_owned(),
        LoadStage::Images => format!("Textures {} / {}", progress.done, progress.total),
        LoadStage::Geometry => format!("Geometry {} / {}", progress.done, progress.total),
        LoadStage::Materials => format!("Materials {} / {}", progress.done, progress.total),
        LoadStage::Meshes => format!("Meshes {} / {}", progress.done, progress.total),
        LoadStage::Entities => "Entities".to_owned(),
    };
    run_lua(
        api,
        format!(
            "if LoadingScreen then LoadingScreen.set_progress({}, {}) end",
            progress.fraction(),
            lua_str(&label)
        ),
    );
}

/// End the loading screen: hide the document and return to the menu. A
/// successful load stays in the scene (menu stays hidden); a failure shows
/// the menu again with the error on its status line.
fn end_load(api: &EngineApi, st: &mut ClientState, ok: bool, error_text: &str) {
    let _ = api.ui.hide(LOADING_DOC);
    run_lua(
        api,
        "if LoadingScreen then LoadingScreen.end_load() end".to_owned(),
    );
    if ok {
        set_menu(api, st, false);
    } else {
        run_lua(
            api,
            format!(
                "if TestMenu then TestMenu.set_status({}) end",
                lua_str(error_text)
            ),
        );
        set_menu(api, st, true);
    }
}

/// Push the test list into the menu Lua model (`TestMenu.set_tests`).
fn push_tests(api: &EngineApi) {
    run_lua(
        api,
        format!(
            "if TestMenu then TestMenu.set_tests({{{}}}) end",
            scenes::lua_rows()
        ),
    );
}

/// Push the time-of-day label + active preset into the menu Lua model
/// (`TestMenu.set_tod`); buffered there like the rest of the menu state, so
/// it lands even while the menu is hidden.
fn push_tod(api: &EngineApi, hour: f32) {
    let (label, active) = tod_label(hour);
    run_lua(
        api,
        format!(
            "if TestMenu then TestMenu.set_tod({}, {}) end",
            lua_str(&label),
            lua_str(active)
        ),
    );
}

/// Menu visibility ↔ relative mouse. The fly camera owns the mouse only while
/// the menu is hidden.
fn sync_mlook(api: &EngineApi, menu_visible: bool) {
    let want = api.net.in_game() && !menu_visible && !console_open(api);
    api.input.set_relative_mouse(want);
}

fn set_menu(api: &EngineApi, st: &mut ClientState, visible: bool) {
    if st.menu_visible != visible {
        st.menu_visible = visible;
        let _ = if visible {
            api.ui.show(MENU_DOC)
        } else {
            api.ui.hide(MENU_DOC)
        };
    }
    if visible {
        push_tests(api);
    }
    sync_mlook(api, visible);
}

/// Make sure a listen server exists for the scene: the host starts the
/// (empty) showcase world and connects the local client; `InitDone` flips
/// `in_game()`. Returns false when the join could not be started.
fn ensure_join_started(api: &EngineApi, st: &mut ClientState) -> bool {
    if api.net.in_game() || api.net.server_enabled() || st.join_started {
        return true;
    }
    let rc = api.host.start_listen_map(SHOWCASE_MAP, -1);
    if rc != 0 {
        log::warn!(
            "[showcase-cl] start_listen_map '{SHOWCASE_MAP}' failed ({rc}) — staying in menu"
        );
        return false;
    }
    st.join_started = true;
    log::info!("[showcase-cl] listen map '{SHOWCASE_MAP}' starting");
    true
}

/// Destroy the loaded scene and release what the loader keeps for it.
fn unload_current(api: &EngineApi, st: &mut ClientState) {
    if let Some(board) = st.board.take() {
        board.destroy(api);
        detach_camera(api, st);
        // Pending timed cmds are flushed by the engine's outbound drain; no
        // synthetic cmds needed here.
    }
    if let Some(scene) = st.current.take() {
        unload_scene(api, &scene);
    }
}

/// Select a test: unload the previous scene, park the camera on the test's
/// start pose and start the staged load as soon as the client is in game.
fn select_test(api: &EngineApi, st: &mut ClientState, entry: &'static TestScene) {
    if !ensure_join_started(api, st) {
        return;
    }
    abort_load(api, st);
    unload_current(api, st);
    st.cam = FlyCam::new(entry.camera.position, entry.camera.yaw, entry.camera.pitch);
    st.selected = Some(entry);
    st.pending = true;
    st.load_countdown = LOAD_DELAY_FRAMES;
    begin_load(api, st, entry);
}

/// Drop an in-flight staged load, destroying whatever of the scene already
/// exists (the loader's `Drop` releases its texture-store entries).
fn abort_load(api: &EngineApi, st: &mut ClientState) {
    if let Some(mut active) = st.load.take() {
        active.load.abort(api);
    }
}

/// Open the staged load for the selected test once the client is in game
/// and the menu had a presented frame.
fn open_pending_load(api: &EngineApi, st: &mut ClientState) {
    if !st.pending || !api.net.in_game() {
        return;
    }
    if st.load_countdown > 0 {
        st.load_countdown -= 1;
        return;
    }
    st.pending = false;
    let Some(entry) = st.selected else {
        return;
    };
    // The prediction test has no glTF: its board is built in one go here and
    // lives until `unload_current` / a scene flush.
    if entry.kind == scenes::TestKind::Prediction {
        match board::Board::new(api) {
            Ok(board) => {
                st.board = Some(board);
                st.pred = prediction::Prediction::default();
                log::info!("[showcase-cl] test '{}' board ready", entry.name);
                end_load(api, st, true, "");
            }
            Err(e) => {
                log::error!("[showcase-cl] test '{}' board failed: {e}", entry.name);
                end_load(api, st, false, &e);
            }
        }
        return;
    }
    // Bistro ships `Textures/*.ktx2` next to its PNGs (`prepare_bistro.py`):
    // ASTC blocks go straight into the texture arrays, no PNG decode.
    // Emissive factors are authored for a tonemapped look: unscaled, the lamp
    // glass outshines daylight. A quarter of a sunlit white surface keeps the
    // lamps unremarkable by day and, with the dark night of the time-of-day
    // table, makes them the brightest thing in it.
    let mut opts = GltfLoadOptions::new()
        .with_prefer_ktx2(true)
        .with_emissive_scale(0.25)
        .with_scale(entry.root_scale);
    if let Some(anim_dir) = entry.animations_dir {
        opts = opts.with_animations_dir(anim_dir);
    }
    match SceneLoad::open(Path::new(entry.dir), entry.file, &opts) {
        Ok(load) => {
            st.load = Some(ActiveLoad {
                load,
                last_pushed: None,
            })
        }
        Err(e) => {
            log::error!("[showcase-cl] test '{}' load failed: {e:?}", entry.name);
            // Back to the menu; the list stays usable for another pick.
            end_load(api, st, false, &short_error(&e));
        }
    }
}

/// Advance the staged load within this frame's budget and report progress /
/// completion to the menu.
fn drive_load(api: &EngineApi, st: &mut ClientState) {
    let stepped = st
        .load
        .as_mut()
        .map(|active| active.load.step(api, LOAD_BUDGET));
    let Some(result) = stepped else {
        return;
    };
    match result {
        None => {
            // Budget spent: push progress, but only when it changed.
            if let Some(active) = st.load.as_mut() {
                let progress = active.load.progress();
                if active.last_pushed != Some((progress.stage, progress.done)) {
                    active.last_pushed = Some((progress.stage, progress.done));
                    set_progress(api, progress);
                }
            }
        }
        Some(Ok(scene)) => {
            let name = st.selected.map(|e| e.name).unwrap_or("?");
            log::info!(
                "[showcase-cl] test '{name}' loaded ({} entities)",
                scene.entities.len()
            );
            st.current = Some(scene);
            st.load = None;
            end_load(api, st, true, "");
        }
        Some(Err(e)) => {
            let name = st.selected.map(|e| e.name).unwrap_or("?");
            log::error!("[showcase-cl] test '{name}' load failed: {e:?}");
            st.load = None;
            end_load(api, st, false, &short_error(&e));
        }
    }
}

/// Short single-line load-failure text for the menu's status line.
fn short_error(error: &GltfError) -> String {
    const MAX_CHARS: usize = 160;
    let text = error.to_string();
    if text.chars().count() <= MAX_CHARS {
        return text;
    }
    let mut short: String = text.chars().take(MAX_CHARS).collect();
    short.push('…');
    short
}

/// Console `test <name>` — menu buttons run `cmd('test <name>')`.
extern "C" fn cmd_test(
    argc: i32,
    argv_ptrs: *const *const u8,
    argv_lens: *const usize,
    _user: *mut c_void,
) {
    let name = cmd_arg_at(argc, argv_ptrs, argv_lens, 0).unwrap_or_default();
    let name = name.trim();
    let Some(entry) = scenes::find(name) else {
        log::info!(
            "[showcase-cl] unknown test '{name}' — available: {}",
            scenes::TESTS
                .iter()
                .map(|t| t.name)
                .collect::<Vec<_>>()
                .join(", ")
        );
        return;
    };
    with_state(|st| {
        if let Some(api) = st.api {
            select_test(api, st, entry);
        }
    });
}

/// Console `test_restart` — reload the current test and respawn the camera on
/// its start pose.
extern "C" fn cmd_test_restart(
    _argc: i32,
    _argv_ptrs: *const *const u8,
    _argv_lens: *const usize,
    _user: *mut c_void,
) {
    with_state(|st| {
        let Some(api) = st.api else {
            return;
        };
        match st.selected {
            Some(entry) => select_test(api, st, entry),
            None => log::info!("[showcase-cl] test_restart: no test selected"),
        }
    });
}

/// Console `togglemenu` — same as Esc.
extern "C" fn cmd_toggle_menu(
    _argc: i32,
    _argv_ptrs: *const *const u8,
    _argv_lens: *const usize,
    _user: *mut c_void,
) {
    with_state(|st| {
        let Some(api) = st.api else {
            return;
        };
        if st.selected.is_some() {
            set_menu(api, st, !st.menu_visible);
        }
    });
}

/// Console `cam x y z yaw_deg pitch_deg` — place the fly camera (dev aid for
/// framing screenshots).
extern "C" fn cmd_cam(
    argc: i32,
    argv_ptrs: *const *const u8,
    argv_lens: *const usize,
    _user: *mut c_void,
) {
    let args: Vec<String> = (0..argc as usize)
        .filter_map(|i| cmd_arg_at(argc, argv_ptrs, argv_lens, i))
        .collect();
    if let Some(cam) = FlyCam::from_args(&args) {
        with_state(|st| st.cam = cam);
    } else {
        log::info!("[showcase-cl] cam <x> <y> <z> <yaw_deg> <pitch_deg>");
    }
}

/// Console `tod [preset|random|+|-|HH[:MM]]` — time of day for the sun/sky
/// model; menu buttons run `cmd('tod <token>')`. Bare `tod` prints the time.
/// The hour lives in the `cl_tod_hour` cvar, so this writes the new value
/// back and anything else that touches the cvar (console, fastpanel slider)
/// drives the same sun/sky.
extern "C" fn cmd_tod(
    argc: i32,
    argv_ptrs: *const *const u8,
    argv_lens: *const usize,
    _user: *mut c_void,
) {
    let arg = cmd_arg_at(argc, argv_ptrs, argv_lens, 0)
        .map(|a| a.trim().to_owned())
        .filter(|a| !a.is_empty());
    with_state(|st| {
        let Some(api) = st.api else {
            return;
        };
        let hour = read_tod_hour(api);
        let Some(arg) = arg else {
            let (label, _) = tod_label(hour);
            log::info!("[showcase-cl] tod {label}");
            return;
        };
        let new_hour = match arg.as_str() {
            "+" | "+1" | "+hour" => Some((hour + 1.0).rem_euclid(24.0)),
            "-" | "-1" | "-hour" => Some((hour - 1.0).rem_euclid(24.0)),
            "random" => Some(random_hour()),
            _ => TOD_PRESETS
                .iter()
                .find(|(name, _)| *name == arg.as_str())
                .map(|(_, hour)| *hour)
                .or_else(|| parse_hour_arg(&arg)),
        };
        let Some(hour) = new_hour else {
            log::info!(
                "[showcase-cl] usage: tod [dawn|morning|day|evening|sunset|night|random|+|-|HH[:MM]]"
            );
            return;
        };
        let _ = api.cvar.set(CVAR_TOD_HOUR, &hour.to_string());
        let (label, _) = tod_label(hour);
        log::info!("[showcase-cl] tod {label}");
        push_tod(api, hour);
    });
}

/// Extract one UTF-8 argv slot from the engine cmd callback.
fn cmd_arg_at(
    argc: i32,
    argv_ptrs: *const *const u8,
    argv_lens: *const usize,
    i: usize,
) -> Option<String> {
    if i >= argc as usize || argv_ptrs.is_null() || argv_lens.is_null() {
        return None;
    }
    unsafe {
        let ptr = *argv_ptrs.add(i);
        let len = *argv_lens.add(i);
        if ptr.is_null() || len == 0 {
            return Some(String::new());
        }
        let bytes = std::slice::from_raw_parts(ptr, len);
        Some(String::from_utf8_lossy(bytes).into_owned())
    }
}

/// Component id of `AnimationPlayer` in the client world (idempotent name
/// registration — the glTF loader registers the same name at scene load).
fn anim_player_id(api: &EngineApi) -> Option<u64> {
    api.client_world
        .register_component(
            "AnimationPlayer",
            std::mem::size_of::<AnimationPlayer>(),
            std::mem::align_of::<AnimationPlayer>(),
        )
        .ok()
}

/// Apply `f` to the `AnimationPlayer` of every player entity (the fox, and
/// anything else a scene attached a player to). Returns the entity count.
fn for_each_animation_player(api: &EngineApi, id: u64, f: impl Fn(&mut AnimationPlayer)) -> usize {
    let entities = api.client_world.query(&[id], &[]);
    for entity in &entities {
        if let Some(mut player) = api.client_world.get::<AnimationPlayer>(*entity, id) {
            f(&mut player);
            api.client_world.set(*entity, id, player);
        }
    }
    entities.len()
}

/// Resolve a clip argument (index or clip name) against a player's clips.
fn anim_clip_index(api: &EngineApi, player: &AnimationPlayer, arg: &str) -> Option<usize> {
    if let Ok(index) = arg.parse::<usize>() {
        return (index < player.clip_count as usize).then_some(index);
    }
    let handles: Vec<u32> = player.clips[..player.clip_count as usize].to_vec();
    let index = api.anim.clip_find(&handles, arg);
    (index >= 0).then(|| index as usize)
}

/// Console `anim` — skeletal animation playback on the loaded scene's
/// `AnimationPlayer` entities (the fox):
///
/// - `anim` — print each player's state and the engine's resource pools;
/// - `anim <clip>` — switch to a clip (name like `run` or an index), no fade;
/// - `anim pause` / `anim play` — hold / resume (a held palette stays put);
/// - `anim speed <x>` — playback rate multiplier;
/// - `anim at <clip> <seconds>` — seek to a clip time and hold that pose;
/// - `anim fade <clip> <seconds>` — crossfade to a clip over the duration
///   (the outgoing clip runs on, the incoming one starts from its first frame).
extern "C" fn cmd_anim(
    argc: i32,
    argv_ptrs: *const *const u8,
    argv_lens: *const usize,
    _user: *mut c_void,
) {
    let args: Vec<String> = (0..argc as usize)
        .filter_map(|i| cmd_arg_at(argc, argv_ptrs, argv_lens, i))
        .map(|a| a.trim().to_owned())
        .filter(|a| !a.is_empty())
        .collect();
    with_state(|st| {
        let Some(api) = st.api else {
            return;
        };
        let Some(id) = anim_player_id(api) else {
            return;
        };
        let matched = for_each_animation_player(api, id, |player| {
            match args.first().map(String::as_str) {
                None | Some("stats") => {}
                Some("pause") => player.playing = 0,
                Some("play") => player.playing = 1,
                Some("speed") => {
                    if let Some(x) = args.get(1).and_then(|s| s.parse::<f32>().ok()) {
                        player.speed = x;
                    }
                }
                Some("at") => {
                    let Some(arg) = args.get(1) else {
                        return;
                    };
                    if let Some(index) = anim_clip_index(api, player, arg) {
                        player.clip = index as u8;
                        player.playing = 0;
                        player.time = args
                            .get(2)
                            .and_then(|s| s.parse::<f32>().ok())
                            .unwrap_or(player.time);
                    }
                }
                Some("fade") => {
                    let (Some(arg), Some(secs)) =
                        (args.get(1), args.get(2).and_then(|s| s.parse::<f32>().ok()))
                    else {
                        return;
                    };
                    if let Some(index) = anim_clip_index(api, player, arg) {
                        if secs <= 0.0 {
                            player.clip = index as u8;
                            player.fade_duration = 0.0;
                            player.fade_weight = 0.0;
                            player.playing = 1;
                            return;
                        }
                        player.fade_from_clip = player.clip;
                        player.fade_from_time = player.time;
                        player.clip = index as u8;
                        player.time = 0.0;
                        player.fade_weight = 0.0;
                        player.fade_duration = secs;
                        player.playing = 1;
                    }
                }
                Some(clip) => {
                    // Bare clip name/index: instant switch, keep playing.
                    if let Some(index) = anim_clip_index(api, player, clip) {
                        player.clip = index as u8;
                        player.fade_duration = 0.0;
                        player.fade_weight = 0.0;
                    }
                }
            }
        });
        if matched == 0 {
            log::info!(
                "[showcase-cl] anim: no AnimationPlayer in the client world (load `test fox`)"
            );
            return;
        }
        match args.first().map(String::as_str) {
            None | Some("stats") => {
                // `anim` / `anim stats`: the players' state + engine pools.
                if let Some(player) = api
                    .client_world
                    .query(&[id], &[])
                    .first()
                    .and_then(|e| api.client_world.get::<AnimationPlayer>(*e, id))
                {
                    log::info!(
                        "[showcase-cl] player: clip {} / {} time {:.2} s speed {} playing {} fade {:.2}/{}",
                        player.clip,
                        player.clip_count,
                        player.time,
                        player.speed,
                        player.playing,
                        player.fade_weight,
                        player.fade_duration,
                    );
                }
                let total = api.anim.stats();
                log::info!("[showcase-cl] engine anim resources live: {total}");
            }
            Some("pause") => log::info!("[showcase-cl] anim: paused ({matched} player(s))"),
            Some("play") => log::info!("[showcase-cl] anim: playing ({matched} player(s))"),
            Some("speed") => {
                if let Some(x) = args.get(1).and_then(|s| s.parse::<f32>().ok()) {
                    log::info!("[showcase-cl] anim: speed {x}");
                } else {
                    log::info!("[showcase-cl] usage: anim speed <multiplier>");
                }
            }
            Some("at") => {
                let (clip, secs) = (
                    args.get(1).cloned().unwrap_or_default(),
                    args.get(2).cloned().unwrap_or_default(),
                );
                log::info!("[showcase-cl] anim: seek '{clip}' '{secs}' ({matched} player(s))");
            }
            Some("fade") => {
                let (clip, secs) = (
                    args.get(1).cloned().unwrap_or_default(),
                    args.get(2).cloned().unwrap_or_default(),
                );
                log::info!(
                    "[showcase-cl] anim: fade '{clip}' over '{secs}' s ({matched} player(s))"
                );
            }
            Some(clip) => log::info!("[showcase-cl] anim: clip '{clip}' ({matched} player(s))"),
        }
    });
}

fn register_cmds(api: &EngineApi) {
    let _ = api.cmd.register("test", cmd_test, std::ptr::null_mut());
    let _ = api
        .cmd
        .register("test_restart", cmd_test_restart, std::ptr::null_mut());
    let _ = api
        .cmd
        .register("togglemenu", cmd_toggle_menu, std::ptr::null_mut());
    let _ = api.cmd.register("cam", cmd_cam, std::ptr::null_mut());
    let _ = api.cmd.register("tod", cmd_tod, std::ptr::null_mut());
    let _ = api.cmd.register("anim", cmd_anim, std::ptr::null_mut());
}

/// Declare the client cvars with their defaults and the ARCHIVE save flag
/// (`configs/config.cfg`); a value that already exists (saved config,
/// command line) is left alone — only the flags are added. Runs from
/// `client_init`, before the rc file execs the configs, so a saved value
/// overrides these defaults.
fn register_cvars(api: &EngineApi) {
    let archive = deerpunk_engine_api::cvar::ARCHIVE;
    for (name, default) in [
        (CVAR_LOOK_SMOOTHING, LOOK_SMOOTHING),
        (CVAR_MOVE_SMOOTHING, MOVE_SMOOTHING),
        (CVAR_TOD_HOUR, TOD_DAY_HOUR),
    ] {
        let _ = api.cvar.register(name, &default.to_string(), archive);
    }
}

/// Register engine component types by name in the client world and spawn the
/// camera entity.
fn ensure_view_entities(api: &EngineApi, st: &mut ClientState) {
    if st.cam_entity != 0 {
        return;
    }
    let w = &api.client_world;
    let register = |name: &str, size: usize, align: usize| {
        w.register_component(name, size, align)
            .unwrap_or_else(|e| panic!("register client component {name}: {e}"))
    };
    st.transform_id = register(
        "TransformComponent",
        std::mem::size_of::<TransformComponent>(),
        std::mem::align_of::<TransformComponent>(),
    );
    st.camera_id = register(
        "CameraComponent",
        std::mem::size_of::<CameraComponent>(),
        std::mem::align_of::<CameraComponent>(),
    );

    let cam = w.spawn();
    w.set(
        cam,
        st.transform_id,
        TransformComponent {
            position: Vec3::from(st.cam.position),
            rotation: cam_rotation(st.cam.yaw, st.cam.pitch),
            scale: Vec3::ONE,
        },
    );
    w.set(
        cam,
        st.camera_id,
        CameraComponent {
            fov_y: DEFAULT_FOV_Y,
            ..CameraComponent::default()
        },
    );
    st.cam_entity = cam;
}

/// Write the fly camera pose into the client-world camera entity. While the
/// camera is parented to the prediction pawn, the fly pose is the *desired
/// world* pose: convert it to local against the pawn's pose so the fixed
/// overhead view survives parenting. The pawn's position comes from
/// `pred.predicted_position()` — the host stamps the simorg transform only
/// after this callback, so the pawn component's own position is one frame
/// stale here.
fn write_camera(api: &EngineApi, st: &mut ClientState) {
    if st.cam_entity == 0 || st.transform_id == 0 {
        return;
    }
    let world = TransformComponent {
        position: Vec3::from(st.cam.position),
        rotation: cam_rotation(st.cam.yaw, st.cam.pitch),
        scale: Vec3::ONE,
    };
    let Some(pawn) = st.cam_attached else {
        api.client_world.set(st.cam_entity, st.transform_id, world);
        return;
    };
    // `world_pose` composes parent → local as
    // `parent_pos + parent_rot * (parent_scale * local_pos)`, so invert that.
    // No rotation/scale yet means the server hasn't replicated the pawn pose;
    // keep the last local rather than snapping to a wrong offset.
    let Some(pawn_t) = api
        .client_world
        .get::<TransformComponent>(pawn, st.transform_id)
    else {
        return;
    };
    let local = TransformComponent {
        position: pawn_t.rotation.inverse()
            * ((world.position - Vec3::from(st.pred.predicted_position())) / pawn_t.scale),
        rotation: pawn_t.rotation.inverse() * world.rotation,
        scale: world.scale / pawn_t.scale,
    };
    api.client_world.set(st.cam_entity, st.transform_id, local);
}

/// Parent the camera to the prediction pawn once (and mark the pawn as the
/// view root): the pawn subtree is required for the camera to be picked up,
/// and the view net id makes the host stamp the predicted simorg pose on it.
/// Waits for the pawn's replicated net id — without it the stamp never runs.
fn attach_camera(api: &EngineApi, st: &mut ClientState) {
    if st.cam_attached.is_some() || st.cam_entity == 0 || st.pred.pawn() == 0 {
        return;
    }
    let Some(net_id) = st.pred.pawn_net_id(api) else {
        return;
    };
    let pawn = st.pred.pawn();
    if let Err(e) = api.net.client_set_view_net_id(net_id) {
        log::error!("[showcase-cl] cannot bind predicted pawn: {e}");
        return;
    }
    api.client_world.set_parent(st.cam_entity, Some(pawn));
    st.cam_attached = Some(pawn);
    log::info!("[showcase-cl] camera parented to pawn {pawn} (view net id {net_id})");
}

/// Detach the camera from the pawn and drop the view/simorg prediction state
/// (leaving the test, or a flush is about to destroy the entities).
fn detach_camera(api: &EngineApi, st: &mut ClientState) {
    if st.cam_attached.take().is_none() {
        return;
    }
    if st.cam_entity != 0 {
        api.client_world.set_parent(st.cam_entity, None);
    }
    let _ = api.net.client_set_view_net_id(0);
    api.net.clear_simorg();
}

#[no_mangle]
pub extern "C" fn client_init(data: ClientInitData) {
    let api = install_engine(data.ctx, data.resolver);
    let _ = install_gamelib_logger(api);
    register_cmds(api);
    register_cvars(api);
    let _ = api.ui.load(MENU_DOC);
    let _ = api.ui.load(LOADING_DOC);
    let _ = api.renderer.set_procedural_sky(true);
    STATE.with(|cell| cell.borrow_mut().api = Some(api));
    log::info!("[showcase-cl] init OK");
}

#[no_mangle]
pub extern "C" fn client_frame(delta_time: f32) {
    with_state(|st| {
        let Some(api) = st.api else {
            return;
        };

        // First frame: the engine UI is up — show the menu. A `test` command
        // from the command line may already have started a load (the loading
        // screen owns the screen then); set_menu no-ops in that case and the
        // buffered list/tod land when the menu is shown again.
        if st.menu_pending {
            st.menu_pending = false;
            if !st.pending {
                set_menu(api, st, true);
            }
            push_tests(api);
            push_tod(api, read_tod_hour(api));
            sync_mlook(api, st.menu_visible);
        }

        // The engine flushed the client scene (connect, disconnect): release
        // what the loader kept for the scene it destroyed and show the menu.
        // A killed staged load restarts through the pending path once a game
        // is up again.
        if st.flushed {
            st.flushed = false;
            // The pawn the camera was attached to is gone: drop the view
            // root and the predicted simorg so a re-entered test can't
            // resurrect a stale prediction pose.
            let _ = api.net.client_set_view_net_id(0);
            api.net.clear_simorg();
            // Board (if any) was kept alive by `client_scene_flushed` — no
            // engine calls are allowed in that callback. Destroy it here with
            // engine calls: dead ids are skipped, materials and pins release.
            unload_current(api, st);
            // A pending load (one was in flight, or one was selected) keeps
            // the loading screen up and just restarts through begin_load;
            // otherwise the menu owns the screen again.
            if st.pending {
                if let Some(entry) = st.selected {
                    begin_load(api, st, entry);
                }
            } else {
                let _ = api.ui.hide(LOADING_DOC);
                run_lua(
                    api,
                    "if LoadingScreen then LoadingScreen.end_load() end".to_owned(),
                );
                set_menu(api, st, true);
            }
        }

        // Esc toggles the menu while a test is selected or loaded; while a
        // staged load runs the loading screen owns the screen, so Esc is
        // left alone (the load either finishes into the scene or fails back
        // into the menu).
        let esc = api.input.is_key_down(KEY_ESCAPE as u32);
        let esc_edge = esc && !st.esc_was_down;
        st.esc_was_down = esc;
        if esc_edge && st.selected.is_some() && st.load.is_none() {
            set_menu(api, st, !st.menu_visible);
        }

        // Fly input only while playing with the menu hidden; the prediction
        // test parks the camera, so no fly there either.
        if api.net.in_game()
            && !st.pending
            && !st.menu_visible
            && !console_open(api)
            && st.board.is_none()
        {
            let mdx = api.input.mouse_dx();
            let mdy = api.input.mouse_dy();
            st.cam.look(mdx, mdy);

            let key = |k: u32| -> f32 {
                if api.input.is_key_down(k) {
                    1.0
                } else {
                    0.0
                }
            };
            let wheel = api.input.take_mouse_wheel();
            let axes = MoveAxes {
                forward: key(KEY_W as u32) - key(KEY_S as u32),
                right: key(KEY_D as u32) - key(KEY_A as u32),
                up: key(KEY_E as u32) - key(KEY_Q) + wheel,
                fast: api.input.is_key_down(KEY_LSHIFT as u32),
            };
            let smoothing = Smoothing::from_values(
                api.cvar.get_f32_or(CVAR_LOOK_SMOOTHING, LOOK_SMOOTHING),
                api.cvar.get_f32_or(CVAR_MOVE_SMOOTHING, MOVE_SMOOTHING),
            );
            st.cam.advance(&axes, smoothing, delta_time);
        }
    });
}

/// Host calls this right before scene extract: keep the camera entity in
/// sync, open and advance the staged load, push the current hour's
/// sun/sky.
#[no_mangle]
pub extern "C" fn client_pre_render(delta_time: f32) {
    with_state(|st| {
        let Some(api) = st.api else {
            return;
        };
        ensure_view_entities(api, st);
        open_pending_load(api, st);
        drive_load(api, st);
        // Prediction test: advance the simulation with the frame's dt, then
        // hand the board the predicted replicated entity ids (the engine
        // renders them natively; the board only attaches local render
        // resources to them).
        if let Some(board) = st.board.as_mut() {
            let input_enabled = api.net.in_game() && !st.menu_visible && !console_open(api);
            st.pred
                .frame(api, delta_time, input_enabled, st.transform_id);
            board.update(api, st.pred.entities());
            attach_camera(api, st);
        }
        write_camera(api, st);
        // Time-of-day sun/sky: the renderer keeps no state for these between
        // frames, so the current hour's look is pushed every frame — read
        // fresh from `cl_tod_hour` so console / fastpanel changes apply at
        // once.
        let (sun, horizon, zenith, day_k) = tod_light(read_tod_hour(api));
        let _ = api.renderer.set_scene_lighting(&sun, &horizon);
        let _ = api.renderer.set_sky_palette(day_k, &zenith);
    });
}

/// The host destroyed every client entity (disconnect, reconnect). Only
/// gamelib state is touched here; engine calls wait for the next frame.
#[no_mangle]
pub extern "C" fn client_scene_flushed() {
    with_state(|st| {
        st.cam_entity = 0;
        st.cam_attached = None;
        st.join_started = false;
        st.flushed = true;
        // The board is kept until the next `client_frame`: dropping it here
        // would leak its materials and leave the sphere meshes pinned, and
        // this callback allows no engine calls to release them. The flushed
        // branch runs `unload_current` → `board.destroy` next frame (dead ids
        // are skipped there).
        st.pred = prediction::Prediction::default();
        // An active staged load dies with the scene: the engine already
        // destroyed every client entity, so a plain drop is the full cleanup
        // (its `Drop` releases the loader's texture entries; no engine calls
        // in this callback). The test restarts through the pending path.
        if st.load.is_some() {
            st.pending = true;
            st.load = None;
        }
    });
}

#[no_mangle]
pub extern "C" fn client_shutdown() {}
