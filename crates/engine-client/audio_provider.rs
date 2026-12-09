//! Gamelib audio provider adapter (`v1:audio:set_provider`).
//!
//! [`GamelibAudio`] implements [`AudioBackend`] by forwarding every sound
//! event to the DLL-registered [`AudioProvider`] vtable, and mounts the
//! provider's `mix` callback onto the engine's SDL output so the DLL's PCM
//! and the engine's default backend share one device. The vtable is copied
//! at registration; only `shutdown` detaches anything, `Drop` never calls
//! into the DLL (it may already be unloaded).

use std::cell::Cell;
use std::ffi::c_void;
use std::path::Path;

use deerpunk_engine_common::resource::ResourceManager;
use deerpunk_engine_ffi::audio_provider::{
    AudioProvider, AudioProviderAttached, AudioProviderInit, AudioProviderListener,
    AudioProviderMixFn, AudioProviderParam,
};
use serde_json::Value;

use crate::audio::{AttachedSounds, AudioBackend, AudioEventInfo, AudioInitContext, AudioListener};
use crate::audio_output::{AudioOutputHandle, MixFn};

/// Stack room for named params before they spill into a heap scratch vector.
const STACK_PARAMS: usize = 4;

/// Raw provider context pointer. The ABI contract says `mix` runs on the
/// audio thread, so it must be able to cross one.
#[derive(Clone, Copy)]
struct SendCtx(*mut c_void);
unsafe impl Send for SendCtx {}

/// Runs one provider `mix` call (helper so the mixer closure captures the
/// whole [`SendCtx`], not its raw-pointer field).
fn mix_block(mix: AudioProviderMixFn, ctx: SendCtx, block: &mut [[f32; 2]]) {
    mix(ctx.0, block.as_mut_ptr() as *mut f32, block.len() as u32);
}

const NULL_PARAM: AudioProviderParam = AudioProviderParam {
    name: std::ptr::null(),
    name_len: 0,
    value: 0.0,
};

pub struct GamelibAudio {
    provider: AudioProvider,
    output: AudioOutputHandle,
    /// Per-frame `(key, origin)` scratch — reused, never reallocated in
    /// steady state.
    attached_scratch: Vec<AudioProviderAttached>,
    /// Spill room for play calls with more than [`STACK_PARAMS`] params.
    params_scratch: Vec<AudioProviderParam>,
    /// `list_events` warns about malformed JSON once, not per poll.
    warned_bad_events: Cell<bool>,
}

impl GamelibAudio {
    /// Copies the vtable out of the registration call. The caller (host)
    /// performed the single raw-pointer deref.
    pub fn new(provider: AudioProvider) -> Self {
        Self {
            provider,
            output: AudioOutputHandle::detached(),
            attached_scratch: Vec::new(),
            params_scratch: Vec::new(),
            warned_bad_events: Cell::new(false),
        }
    }

    /// Marshals `params` as `AudioProviderParam`s valid for this call. Up to
    /// [`STACK_PARAMS`] fit the caller's stack array; larger sets spill into
    /// the heap scratch.
    fn marshal_params<'a>(
        params: &[(&str, f32)],
        stack: &'a mut [AudioProviderParam; STACK_PARAMS],
        heap: &'a mut Vec<AudioProviderParam>,
    ) -> &'a [AudioProviderParam] {
        let marshal = |(name, value): &(&str, f32)| AudioProviderParam {
            name: name.as_bytes().as_ptr(),
            name_len: name.len(),
            value: *value,
        };
        if params.len() <= stack.len() {
            for (slot, param) in stack.iter_mut().zip(params) {
                *slot = marshal(param);
            }
            &stack[..params.len()]
        } else {
            heap.clear();
            heap.extend(params.iter().map(marshal));
            heap
        }
    }
}

impl AudioBackend for GamelibAudio {
    fn init(&mut self, ctx: &AudioInitContext) -> bool {
        self.output = ctx.output.clone();
        let gamedir = ctx.gamedir.to_string_lossy();
        let init = AudioProviderInit {
            gamedir: gamedir.as_bytes().as_ptr(),
            gamedir_len: gamedir.len(),
            sample_rate: ctx.output.sample_rate(),
            channels: ctx.output.channels(),
        };
        let ready = (self.provider.init)(self.provider.ctx, &init) == 1;
        if ready {
            // The provider mixes straight into the SDL callback from now on;
            // `shutdown` detaches before the DLL can go away.
            if let Some(mix) = self.provider.mix {
                let ctx = SendCtx(self.provider.ctx);
                // The helper call (not a direct `ctx.0` use) makes the
                // closure capture the `Send` wrapper whole.
                let mixer: MixFn = Box::new(move |block: &mut [[f32; 2]]| {
                    mix_block(mix, ctx, block);
                });
                self.output.set_mixer(Some(mixer));
            }
        }
        ready
    }

    fn update(&mut self, listener: &AudioListener, attached: AttachedSounds, volume: f32) {
        self.attached_scratch.clear();
        self.attached_scratch
            .extend(attached.iter().map(|(key, origin)| AudioProviderAttached {
                key: *key,
                origin: *origin,
            }));
        let l = AudioProviderListener {
            position: listener.position,
            forward: listener.forward,
            up: listener.up,
        };
        (self.provider.update)(
            self.provider.ctx,
            &l,
            self.attached_scratch.as_ptr(),
            self.attached_scratch.len(),
            volume,
        );
    }

    fn play_event_2d(
        &mut self,
        _assets: &ResourceManager,
        event: &str,
        volume: f32,
        params: &[(&str, f32)],
        instance_id: u32,
    ) {
        let event = event.as_bytes();
        let mut stack = [NULL_PARAM; STACK_PARAMS];
        let marshalled = Self::marshal_params(params, &mut stack, &mut self.params_scratch);
        (self.provider.play_2d)(
            self.provider.ctx,
            event.as_ptr(),
            event.len(),
            volume,
            marshalled.as_ptr(),
            marshalled.len(),
            instance_id,
        );
    }

    fn play_event_3d(
        &mut self,
        _assets: &ResourceManager,
        event: &str,
        origin: [f32; 3],
        volume: f32,
        params: &[(&str, f32)],
    ) {
        let event = event.as_bytes();
        let mut stack = [NULL_PARAM; STACK_PARAMS];
        let marshalled = Self::marshal_params(params, &mut stack, &mut self.params_scratch);
        (self.provider.play_3d)(
            self.provider.ctx,
            event.as_ptr(),
            event.len(),
            origin.as_ptr(),
            volume,
            marshalled.as_ptr(),
            marshalled.len(),
        );
    }

    fn start_attached(
        &mut self,
        _assets: &ResourceManager,
        key: u64,
        event: &str,
        origin: [f32; 3],
        volume: f32,
    ) {
        let event = event.as_bytes();
        (self.provider.start_attached)(
            self.provider.ctx,
            key,
            event.as_ptr(),
            event.len(),
            origin.as_ptr(),
            volume,
        );
    }

    fn stop_attached(&mut self, key: u64) {
        (self.provider.stop_attached)(self.provider.ctx, key);
    }

    fn stop_instance(&mut self, instance_id: u32) {
        (self.provider.stop_instance)(self.provider.ctx, instance_id);
    }

    fn set_world_scene(&mut self, mesh: &deerpunk_engine_common::resource::mesh::Mesh) {
        if let Some(set_world_scene) = self.provider.set_world_scene {
            set_world_scene(self.provider.ctx, mesh as *const _ as *const c_void);
        }
    }

    fn shutdown(&mut self) {
        // Detach the mixer first: no `mix` call may run once the DLL is gone.
        self.output.set_mixer(None);
        (self.provider.shutdown)(self.provider.ctx);
    }

    fn list_events(&self) -> Vec<AudioEventInfo> {
        let Some(list_events) = self.provider.list_events else {
            return Vec::new();
        };
        // Two-call protocol: length first, then fetch.
        let full_len = list_events(self.provider.ctx, std::ptr::null_mut(), 0);
        if full_len == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u8; full_len];
        let written = list_events(self.provider.ctx, buf.as_mut_ptr(), buf.len()).min(full_len);
        buf.truncate(written);
        let Ok(value) = serde_json::from_slice::<Value>(&buf) else {
            if !self.warned_bad_events.get() {
                self.warned_bad_events.set(true);
                log::warn!(
                    "[audio] provider list_events returned malformed JSON ({written} bytes)"
                );
            }
            return Vec::new();
        };
        value
            .as_array()
            .map(|events| {
                events
                    .iter()
                    .filter_map(|e| {
                        Some(AudioEventInfo {
                            path: e.get("path")?.as_str()?.to_owned(),
                            bank: e
                                .get("bank")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned(),
                            is_3d: e.get("is_3d").and_then(Value::as_bool).unwrap_or(false),
                            oneshot: e.get("oneshot").and_then(Value::as_bool).unwrap_or(false),
                            params: e
                                .get("params")
                                .and_then(Value::as_array)
                                .map(|ps| {
                                    ps.iter()
                                        .filter_map(Value::as_str)
                                        .map(str::to_owned)
                                        .collect()
                                })
                                .unwrap_or_default(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

impl Drop for GamelibAudio {
    fn drop(&mut self) {
        // No call into the DLL here — `shutdown` already detached the mixer,
        // and the library may be unloaded before the backend drops.
        self.output.set_mixer(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Every fake callback appends a line here; tests assert on the records.
    /// Thread-local: each test runs on its own thread, so parallel tests
    /// never see each other's calls.
    thread_local! {
        static CALLS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    fn record(line: String) {
        CALLS.with(|log| log.borrow_mut().push(line));
    }

    fn calls() -> Vec<String> {
        CALLS.with(|log| log.borrow().clone())
    }

    fn calls_clear() {
        CALLS.with(|log| log.borrow_mut().clear());
    }

    const CTX: usize = 0x11;

    fn ctx() -> *mut c_void {
        CTX as *mut c_void
    }

    fn read_str(ptr: *const u8, len: usize) -> String {
        if ptr.is_null() || len == 0 {
            return String::new();
        }
        String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(ptr, len) }).into_owned()
    }

    fn read_params(params: *const AudioProviderParam, len: usize) -> Vec<(String, f32)> {
        unsafe { std::slice::from_raw_parts(params, len) }
            .iter()
            .map(|p| (read_str(p.name, p.name_len), p.value))
            .collect()
    }

    extern "C" fn fake_init(c: *mut c_void, init: *const AudioProviderInit) -> u8 {
        let init = unsafe { &*init };
        record(format!(
            "init ctx={:#x} gamedir={} rate={} ch={}",
            c as usize,
            read_str(init.gamedir, init.gamedir_len),
            init.sample_rate,
            init.channels
        ));
        1
    }

    extern "C" fn fake_update(
        c: *mut c_void,
        listener: *const AudioProviderListener,
        attached: *const AudioProviderAttached,
        attached_len: usize,
        volume: f32,
    ) {
        let listener = unsafe { &*listener };
        let attached = unsafe { std::slice::from_raw_parts(attached, attached_len) };
        record(format!(
            "update ctx={:#x} pos={:?} vol={} attached={:?}",
            c as usize,
            listener.position,
            volume,
            attached
                .iter()
                .map(|a| (a.key, a.origin))
                .collect::<Vec<_>>()
        ));
    }

    extern "C" fn fake_play_3d(
        c: *mut c_void,
        event: *const u8,
        event_len: usize,
        origin: *const f32,
        volume: f32,
        params: *const AudioProviderParam,
        params_len: usize,
    ) {
        let origin = unsafe { std::slice::from_raw_parts(origin, 3) };
        record(format!(
            "play3d ctx={:#x} event={} origin={:?} vol={} params={:?}",
            c as usize,
            read_str(event, event_len),
            origin,
            volume,
            read_params(params, params_len)
        ));
    }

    extern "C" fn fake_play_2d(
        c: *mut c_void,
        event: *const u8,
        event_len: usize,
        volume: f32,
        params: *const AudioProviderParam,
        params_len: usize,
        instance_id: u32,
    ) {
        record(format!(
            "play2d ctx={:#x} event={} vol={} id={} params={:?}",
            c as usize,
            read_str(event, event_len),
            volume,
            instance_id,
            read_params(params, params_len)
        ));
    }

    extern "C" fn fake_start_attached(
        c: *mut c_void,
        key: u64,
        event: *const u8,
        event_len: usize,
        origin: *const f32,
        volume: f32,
    ) {
        let origin = unsafe { std::slice::from_raw_parts(origin, 3) };
        record(format!(
            "start ctx={:#x} key={} event={} origin={:?} vol={}",
            c as usize,
            key,
            read_str(event, event_len),
            origin,
            volume
        ));
    }

    extern "C" fn fake_key(c: *mut c_void, key: u64) {
        record(format!("key ctx={:#x} key={}", c as usize, key));
    }

    extern "C" fn fake_instance(c: *mut c_void, instance_id: u32) {
        record(format!("instance ctx={:#x} id={}", c as usize, instance_id));
    }

    extern "C" fn fake_world_scene(c: *mut c_void, mesh: *const c_void) -> u8 {
        record(format!(
            "scene ctx={:#x} mesh={:?}",
            c as usize, mesh as usize
        ));
        1
    }

    extern "C" fn fake_mix(c: *mut c_void, out: *mut f32, frames: u32) {
        let samples = unsafe { std::slice::from_raw_parts_mut(out, frames as usize * 2) };
        for s in samples {
            *s += 0.25;
        }
        record(format!("mix ctx={:#x} frames={}", c as usize, frames));
    }

    extern "C" fn fake_list_events(c: *mut c_void, buf: *mut u8, cap: usize) -> usize {
        let json = br#"[{"path":"sfx/explode","bank":"game","is_3d":true,"oneshot":true,"params":["surface"]},{"path":"music/loop","bank":"music","is_3d":false,"oneshot":false,"params":[]}]"#;
        record(format!("list ctx={:#x} cap={}", c as usize, cap));
        if buf.is_null() || cap == 0 {
            return json.len();
        }
        let n = json.len().min(cap);
        unsafe { std::ptr::copy_nonoverlapping(json.as_ptr(), buf, n) };
        json.len()
    }

    extern "C" fn fake_shutdown(c: *mut c_void) {
        record(format!("shutdown ctx={:#x}", c as usize));
    }

    /// A provider with every callback filled; `mix`/`list_events` on.
    fn fake_provider() -> AudioProvider {
        AudioProvider {
            ctx: ctx(),
            init: fake_init,
            update: fake_update,
            play_2d: fake_play_2d,
            play_3d: fake_play_3d,
            start_attached: fake_start_attached,
            stop_attached: fake_key,
            stop_instance: fake_instance,
            set_world_scene: Some(fake_world_scene),
            mix: Some(fake_mix),
            list_events: Some(fake_list_events),
            shutdown: fake_shutdown,
        }
    }

    fn backend(provider: AudioProvider) -> (GamelibAudio, AudioOutputHandle) {
        let output = AudioOutputHandle::detached();
        (GamelibAudio::new(provider), output)
    }

    #[test]
    fn init_attaches_mixer_and_mix_lands_in_the_block() {
        calls_clear();
        let (mut backend, output) = backend(fake_provider());
        let ctx = AudioInitContext {
            gamedir: Path::new("/game/dir"),
            output: output.clone(),
        };
        assert!(backend.init(&ctx));
        assert_eq!(
            calls().last().unwrap(),
            "init ctx=0x11 gamedir=/game/dir rate=48000 ch=2"
        );
        assert!(output.test_mixer_attached());

        // The mixer callback runs in the shared render state and adds onto
        // the (source-less, zeroed) block.
        let mut out = vec![9.0f32; 6]; // 3 frames — overwritten by render
        output.test_render(&mut out);
        assert_eq!(out, [0.25, 0.25, 0.25, 0.25, 0.25, 0.25]);
        assert!(calls().iter().any(|c| c == "mix ctx=0x11 frames=3"));
    }

    #[test]
    fn play_3d_delivers_event_origin_volume_params() {
        calls_clear();
        let (mut backend, _output) = backend(fake_provider());
        let assets = ResourceManager::new();
        backend.play_event_3d(
            &assets,
            "sfx/explode",
            [1.0, 2.0, 3.0],
            0.8,
            &[("surface", 2.0)],
        );
        assert_eq!(
            calls().last().unwrap(),
            "play3d ctx=0x11 event=sfx/explode origin=[1.0, 2.0, 3.0] vol=0.8 params=[(\"surface\", 2.0)]"
        );
    }

    #[test]
    fn play_2d_carries_instance_id_and_params() {
        calls_clear();
        let (mut backend, _output) = backend(fake_provider());
        let assets = ResourceManager::new();
        backend.play_event_2d(&assets, "ui/click", 0.5, &[], 7);
        assert_eq!(
            calls().last().unwrap(),
            "play2d ctx=0x11 event=ui/click vol=0.5 id=7 params=[]"
        );
    }

    #[test]
    fn update_delivers_listener_attached_slice_and_volume() {
        calls_clear();
        let (mut backend, _output) = backend(fake_provider());
        let listener = AudioListener {
            position: [4.0, 5.0, 6.0],
            forward: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
        };
        let attached = [(3u64, [7.0, 8.0, 9.0]), (4, [0.0; 3])];
        backend.update(&listener, &attached, 0.7);
        assert_eq!(
            calls().last().unwrap(),
            "update ctx=0x11 pos=[4.0, 5.0, 6.0] vol=0.7 attached=[(3, [7.0, 8.0, 9.0]), (4, [0.0, 0.0, 0.0])]"
        );
    }

    #[test]
    fn start_stop_and_world_scene_forward_raw_values() {
        calls_clear();
        let (mut backend, _output) = backend(fake_provider());
        let assets = ResourceManager::new();
        backend.start_attached(&assets, 42, "sfx/loop", [1.0, 1.0, 1.0], 1.0);
        backend.stop_attached(42);
        backend.stop_instance(9);
        let mesh = deerpunk_engine_common::resource::mesh::Mesh {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            lightmap_uvs: Vec::new(),
            lightmap_styles: Vec::new(),
            atlas_rects: Vec::new(),
            atlas_tile: Vec::new(),
            vertex_bytes: Vec::new(),
            vertex_size: 0,
            indices: Vec::new(),
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
            content_id: 0,
            gpu_revision: 0,
            allocator_id: 0,
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
        };
        backend.set_world_scene(&mesh);
        let log = calls();
        assert!(
            log.contains(
                &"start ctx=0x11 key=42 event=sfx/loop origin=[1.0, 1.0, 1.0] vol=1".to_owned()
            ),
            "{log:?}"
        );
        assert!(log.contains(&"key ctx=0x11 key=42".to_owned()));
        assert!(log.contains(&"instance ctx=0x11 id=9".to_owned()));
        let scene = log.iter().find(|c| c.starts_with("scene")).unwrap();
        assert!(scene.starts_with("scene ctx=0x11 mesh="));
        assert!(!scene.ends_with("mesh=0"), "mesh pointer must be forwarded");
    }

    #[test]
    fn shutdown_detaches_mixer_then_calls_into_the_dll() {
        calls_clear();
        let (mut backend, output) = backend(fake_provider());
        let ctx = AudioInitContext {
            gamedir: Path::new("/game/dir"),
            output: output.clone(),
        };
        backend.init(&ctx);
        assert!(output.test_mixer_attached());
        calls_clear();
        backend.shutdown();
        assert!(
            !output.test_mixer_attached(),
            "mixer must detach before shutdown"
        );
        assert_eq!(calls().last().unwrap(), "shutdown ctx=0x11");
    }

    #[test]
    fn drop_only_detaches_the_mixer() {
        calls_clear();
        let (backend, output) = backend(fake_provider());
        let ctx = AudioInitContext {
            gamedir: Path::new("/game/dir"),
            output: output.clone(),
        };
        let mut backend = backend;
        backend.init(&ctx);
        calls_clear();
        drop(backend);
        assert!(!output.test_mixer_attached());
        assert!(calls().is_empty(), "drop must not call into the DLL");
    }

    #[test]
    fn list_events_parses_the_two_call_protocol() {
        calls_clear();
        let (backend, _output) = backend(fake_provider());
        let events = backend.list_events();
        assert_eq!(
            events,
            vec![
                AudioEventInfo {
                    path: "sfx/explode".into(),
                    bank: "game".into(),
                    is_3d: true,
                    oneshot: true,
                    params: vec!["surface".into()],
                },
                AudioEventInfo {
                    path: "music/loop".into(),
                    bank: "music".into(),
                    is_3d: false,
                    oneshot: false,
                    params: vec![],
                },
            ]
        );
        // First call had the null probe buffer.
        assert_eq!(calls().first().unwrap(), "list ctx=0x11 cap=0");
    }

    #[test]
    fn list_events_without_callback_is_empty() {
        let mut provider = fake_provider();
        provider.list_events = None;
        let (backend, _output) = backend(provider);
        assert!(backend.list_events().is_empty());
    }

    #[test]
    fn more_than_four_params_spill_into_heap_scratch() {
        calls_clear();
        let (mut backend, _output) = backend(fake_provider());
        let assets = ResourceManager::new();
        let names: Vec<String> = (0..6).map(|i| format!("p{i}")).collect();
        let params: Vec<(&str, f32)> = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i as f32))
            .collect();
        backend.play_event_2d(&assets, "e", 1.0, &params, 0);
        let line = calls().last().unwrap().clone();
        assert!(line.contains(r#"params=[("p0", 0.0), ("p1", 1.0), ("p2", 2.0), ("p3", 3.0), ("p4", 4.0), ("p5", 5.0)]"#), "{line}");
    }
}
