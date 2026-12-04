//! deerpunk showcase client — renderer test scene menu, glTF scene loading,
//! free camera, fixed sun lighting.
//!
//! Shape follows the ohmyblock client gamelib (`crates/client`): the host
//! loads this cdylib and calls `client_init` / `client_frame` /
//! `client_pre_render` / `client_scene_flushed` / `client_shutdown`.
//!
//! Scene lifetime: the engine destroys every client entity whenever the
//! client (re)connects or disconnects (`flush_client_scene`), so a test scene
//! is loaded only once the client is in game, and `client_scene_flushed`
//! drops the handles to entities the engine already destroyed.

mod flycam;
mod scenes;

use std::cell::RefCell;
use std::ffi::c_void;
use std::path::Path;
use std::time::Duration;

use deerpunk_engine_api::input::{KEY_A, KEY_D, KEY_E, KEY_ESCAPE, KEY_LSHIFT, KEY_S, KEY_W};
use deerpunk_engine_common::components::{CameraComponent, PointLight, TransformComponent};
use deerpunk_engine_common::components::{AnimationPlayer, CameraComponent, TransformComponent};
use deerpunk_engine_ffi::ClientInitData;
use deerpunk_engine_gltf::{
    unload_scene, GltfError, GltfLoadOptions, GltfScene, LoadProgress, LoadStage, SceneLoad,
};
use deerpunk_engine_sdk::{install_engine, install_gamelib_logger, EngineApi, EntityId};
use glam::{Quat, Vec3};

use crate::flycam::{FlyCam, MoveAxes};
use crate::scenes::TestScene;

/// RmlUi document under `gamedir/ui/widgets/<name>.rml`.
const MENU_DOC: &str = "main_menu";
/// Listen-server world name. The showcase server treats any name as an empty
/// map (no terrain, nothing spawned server-side).
const SHOWCASE_MAP: &str = "showcase";
/// USB HID scancode for Q — the SDK has no `KEY_Q` constant.
const KEY_Q: u32 = 20;

/// Fixed midday sun (direction toward the sun, intensity in w) + cool ambient
/// fill. The Bistro carries no lights of its own.
const SUN_DIR: [f32; 4] = [0.55, 0.3, 0.78, 1.0];
const AMBIENT: [f32; 4] = [0.25, 0.28, 0.33, 0.0];

/// Camera-attached fill light: mild, so the sun stays dominant.
const FILL_LIGHT: PointLight = PointLight {
    color: [1.0, 0.95, 0.88],
    intensity: 0.6,
    range: 30.0,
    _pad: [0.0; 3],
};

const DEFAULT_FOV_Y: f32 = 75.0_f32.to_radians();

/// CPU time per frame spent advancing a staged scene load
/// (`SceneLoad::step` always finishes the work item it started, so a single
/// slow item can overshoot the budget).
const LOAD_BUDGET: Duration = Duration::from_millis(8);

/// Frames between selecting a test and opening its staged load: the menu
/// gets a presented frame to show its loading panel first (it stays visible
/// during the load).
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
    light_id: u64,
    cam_entity: EntityId,
    light_entity: EntityId,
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
            light_id: 0,
            cam_entity: 0,
            light_entity: 0,
            cam: FlyCam::new([0.0, 0.0, 1.7], 0.0, 0.0),
            menu_visible: true,
            menu_pending: true,
            esc_was_down: false,
            join_started: false,
            selected: None,
            pending: false,
            load_countdown: 0,
            load: None,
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

/// Switch the menu to its loading state for a test (`TestMenu.begin_load`).
fn begin_load(api: &EngineApi, entry: &TestScene) {
    run_lua(
        api,
        format!(
            "if TestMenu then TestMenu.begin_load({}, {}) end",
            lua_str(entry.name),
            lua_str(entry.file)
        ),
    );
}

/// Loading progress for the menu (`TestMenu.set_progress`), label per stage.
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
            "if TestMenu then TestMenu.set_progress({}, {}) end",
            progress.fraction(),
            lua_str(&label)
        ),
    );
}

/// Finish the menu's loading state (`TestMenu.end_load`); `error_text` is
/// shown when `ok` is false.
fn end_load(api: &EngineApi, ok: bool, error_text: &str) {
    run_lua(
        api,
        format!(
            "if TestMenu then TestMenu.end_load({}, {}) end",
            ok,
            lua_str(error_text)
        ),
    );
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
    log::info!("[showcase-cl] listen map '{SHOWCASE_MAP}' starting (empty server world)");
    true
}

/// Destroy the loaded scene and release what the loader keeps for it.
fn unload_current(api: &EngineApi, st: &mut ClientState) {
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
    begin_load(api, entry);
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
    // Bistro ships `Textures/*.ktx2` next to its PNGs (`prepare_bistro.py`):
    // ASTC blocks go straight into the texture arrays, no PNG decode.
    let opts = GltfLoadOptions::new().with_prefer_ktx2(true);
    match SceneLoad::open(Path::new(entry.dir), entry.file, &opts) {
        Ok(load) => {
            st.load = Some(ActiveLoad {
                load,
                last_pushed: None,
            })
        }
        Err(e) => {
            log::error!("[showcase-cl] test '{}' load failed: {e:?}", entry.name);
            // Keep the menu open; the list stays usable for another pick.
            end_load(api, false, &short_error(&e));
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
            end_load(api, true, "");
            set_menu(api, st, false);
        }
        Some(Err(e)) => {
            let name = st.selected.map(|e| e.name).unwrap_or("?");
            log::error!("[showcase-cl] test '{name}' load failed: {e:?}");
            st.load = None;
            end_load(api, false, &short_error(&e));
        }
    }
}

/// Short single-line text for `TestMenu.end_load` failures.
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

fn register_cmds(api: &EngineApi) {
    let _ = api.cmd.register("test", cmd_test, std::ptr::null_mut());
    let _ = api
        .cmd
        .register("test_restart", cmd_test_restart, std::ptr::null_mut());
    let _ = api
        .cmd
        .register("togglemenu", cmd_toggle_menu, std::ptr::null_mut());
    let _ = api.cmd.register("cam", cmd_cam, std::ptr::null_mut());
    let _ = api.cmd.register("anim", cmd_anim, std::ptr::null_mut());
}

/// Register engine component types by name in the client world and spawn the
/// camera + camera-attached fill light entities.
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
    st.light_id = register(
        "PointLight",
        std::mem::size_of::<PointLight>(),
        std::mem::align_of::<PointLight>(),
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

    let light = w.spawn();
    w.set(
        light,
        st.transform_id,
        TransformComponent {
            position: Vec3::from(st.cam.position),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        },
    );
    w.set(light, st.light_id, FILL_LIGHT);
    st.light_entity = light;
}

/// Write the fly camera pose into the client-world camera entity.
fn write_camera(api: &EngineApi, st: &mut ClientState) {
    if st.cam_entity == 0 || st.transform_id == 0 {
        return;
    }
    api.client_world.set(
        st.cam_entity,
        st.transform_id,
        TransformComponent {
            position: Vec3::from(st.cam.position),
            rotation: cam_rotation(st.cam.yaw, st.cam.pitch),
            scale: Vec3::ONE,
        },
    );
}

#[no_mangle]
pub extern "C" fn client_init(data: ClientInitData) {
    let api = install_engine(data.ctx, data.resolver);
    let _ = install_gamelib_logger(api);
    register_cmds(api);
    let _ = api.ui.load(MENU_DOC);
    STATE.with(|cell| cell.borrow_mut().api = Some(api));
    log::info!("[showcase-cl] init OK");
}

#[no_mangle]
pub extern "C" fn client_frame(delta_time: f32) {
    with_state(|st| {
        let Some(api) = st.api else {
            return;
        };

        // First frame: the engine UI is up — show the menu.
        if st.menu_pending {
            st.menu_pending = false;
            let _ = api.ui.show(MENU_DOC);
            push_tests(api);
            sync_mlook(api, st.menu_visible);
        }

        // The engine flushed the client scene (connect, disconnect): release
        // what the loader kept for the scene it destroyed and show the menu.
        // A killed staged load restarts through the pending path once a game
        // is up again.
        if st.flushed {
            st.flushed = false;
            unload_current(api, st);
            set_menu(api, st, true);
            if st.pending {
                if let Some(entry) = st.selected {
                    begin_load(api, entry);
                }
            }
        }

        // Esc toggles the menu while a test is selected or loaded.
        let esc = api.input.is_key_down(KEY_ESCAPE as u32);
        let esc_edge = esc && !st.esc_was_down;
        st.esc_was_down = esc;
        if esc_edge && st.selected.is_some() {
            set_menu(api, st, !st.menu_visible);
        }

        // Fly input only while playing with the menu hidden.
        if api.net.in_game() && !st.menu_visible && !console_open(api) {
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
            st.cam.advance(&axes, delta_time);
        }
    });
}

/// Host calls this right before scene extract: keep the camera and the fill
/// light in sync, open and advance the staged load, re-assert the fixed sun.
#[no_mangle]
pub extern "C" fn client_pre_render(_delta_time: f32) {
    with_state(|st| {
        let Some(api) = st.api else {
            return;
        };
        ensure_view_entities(api, st);
        open_pending_load(api, st);
        drive_load(api, st);
        write_camera(api, st);
        if st.light_entity != 0 && st.transform_id != 0 {
            api.client_world.set(
                st.light_entity,
                st.transform_id,
                TransformComponent {
                    position: Vec3::from(st.cam.position),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ONE,
                },
            );
        }
        let _ = api.renderer.set_scene_lighting(&SUN_DIR, &AMBIENT);
    });
}

/// The host destroyed every client entity (disconnect, reconnect). Only
/// gamelib state is touched here; engine calls wait for the next frame.
#[no_mangle]
pub extern "C" fn client_scene_flushed() {
    with_state(|st| {
        st.cam_entity = 0;
        st.light_entity = 0;
        st.join_started = false;
        st.flushed = true;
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
