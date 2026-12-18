use crate::Resolver;
use deerpunk_engine_ffi::audio_provider::AudioProvider;

fn resolve(r: Resolver, name: &str) -> Option<*const ()> {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

/// One named parameter of a `v1:audio:play_3d` call.
///
/// Shared `#[repr(C)]` record: the gamelib-side wrapper builds the slice in
/// DLL memory and the host trampoline reads it back, so the layout is hashed
/// into [`crate::version::gamelib_abi_fingerprint`] like the other
/// host ⇄ gamelib payload types.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AudioParam {
    pub name: *const u8,
    pub name_len: usize,
    pub value: f32,
}

pub struct AudioApi {
    ctx: *mut u8,
    play_2d_fn: extern "C" fn(*mut u8, *const u8, usize, u32) -> u32,
    play_3d_fn: extern "C" fn(
        *mut u8,
        *const u8,
        usize,
        f32,
        f32,
        f32,
        u32,
        *const AudioParam,
        usize,
    ) -> u32,
    start_attached_fn: extern "C" fn(*mut u8, u64, *const u8, usize, f32, f32, f32, u32) -> u32,
    stop_sound_fn: extern "C" fn(*mut u8, u32) -> i32,
    // Client-only (audio scene from the client world): absent on a dedicated
    // host, so it resolves lazily (`None`) and `new` never fails.
    set_world_mesh_fn: Option<extern "C" fn(*mut u8, u64) -> i32>,
    // Client-only (installs a client audio device provider).
    set_provider_fn: Option<extern "C" fn(*mut u8, *const AudioProvider) -> i32>,
}

unsafe impl Send for AudioApi {}
unsafe impl Sync for AudioApi {}

impl AudioApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            play_2d_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:audio:play_2d").expect("v1:audio:play_2d"))
            },
            play_3d_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:audio:play_3d").expect("v1:audio:play_3d"))
            },
            start_attached_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:audio:start_attached").expect("v1:audio:start_attached"),
                )
            },
            stop_sound_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:audio:stop_sound").expect("v1:audio:stop_sound"),
                )
            },
            set_world_mesh_fn: resolve(r, "v1:audio:set_world_mesh")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            set_provider_fn: resolve(r, "v1:audio:set_provider")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
        }
    }

    /// One-shot 2D; returns server **`sound_id`** (for [`Self::stop_sound`] if needed).
    pub fn play_2d(&self, event: &str, volume: f32) -> u32 {
        let ev = event.as_bytes();
        (self.play_2d_fn)(
            self.ctx,
            ev.as_ptr(),
            ev.len(),
            (volume * 255.0).clamp(0.0, 255.0) as u32,
        )
    }

    /// One-shot 3D at `origin`. Forwards up to 8 named parameters (the
    /// `SoundPlayRpc` wire cap; extras are dropped).
    pub fn play_3d(
        &self,
        event: &str,
        origin: [f32; 3],
        volume: f32,
        params: &[(&str, f32)],
    ) -> u32 {
        let ev = event.as_bytes();
        let mut abi_params = [AudioParam {
            name: std::ptr::null(),
            name_len: 0,
            value: 0.0,
        }; 8];
        let count = params.len().min(abi_params.len());
        for (slot, (name, value)) in abi_params.iter_mut().zip(params).take(count) {
            let bytes = name.as_bytes();
            *slot = AudioParam {
                name: bytes.as_ptr(),
                name_len: bytes.len(),
                value: *value,
            };
        }
        (self.play_3d_fn)(
            self.ctx,
            ev.as_ptr(),
            ev.len(),
            origin[0],
            origin[1],
            origin[2],
            (volume * 255.0).clamp(0.0, 255.0) as u32,
            abi_params.as_ptr(),
            count,
        )
    }

    /// Looping sound; `entity` is server entity for `net_id` follow. Returns **`sound_id`**.
    pub fn start_attached(&self, entity: u64, event: &str, origin: [f32; 3], volume: f32) -> u32 {
        let ev = event.as_bytes();
        (self.start_attached_fn)(
            self.ctx,
            entity,
            ev.as_ptr(),
            ev.len(),
            origin[0],
            origin[1],
            origin[2],
            (volume * 255.0).clamp(0.0, 255.0) as u32,
        )
    }

    pub fn stop_sound(&self, sound_id: u32) {
        let _ = (self.stop_sound_fn)(self.ctx, sound_id);
    }

    /// Install client-world entity mesh as the audio simulation scene (mesh-only).
    pub fn set_world_mesh(&self, entity: u64) -> bool {
        (crate::optional_fn(&self.set_world_mesh_fn, "v1:audio:set_world_mesh"))(self.ctx, entity)
            == 0
    }

    /// Replace the client audio backend with the gamelib's provider. `true`
    /// when the provider took over (a null pointer restores the engine
    /// default and always succeeds).
    pub fn set_provider(&self, provider: *const AudioProvider) -> bool {
        (crate::optional_fn(&self.set_provider_fn, "v1:audio:set_provider"))(self.ctx, provider)
            == 0
    }

    /// @deprecated — use [`Self::stop_sound`].
    pub fn stop_attached(&self, sound_id: u32) {
        self.stop_sound(sound_id);
    }
}
