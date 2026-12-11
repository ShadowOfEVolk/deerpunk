//! Particle SDK: emit bursts onto the authoritative net path and register the
//! client's world ray hook for `collide_world` affectors.
//!
//! Thin typed wrappers over the existing `v1:particles:*` MethodDB binds — the
//! host owns the effect catalog and the simulation. Neither bind resolves on
//! every host (`emit` is a server-facade method, `set_world_collider` a host
//! method), so both report [`ParticlesError::Unsupported`] where the bind is
//! absent (a client gamelib, or a host that predates particles) instead of
//! panicking during [`EngineApi`](super::EngineApi) construction.

use std::ffi::c_void;

use crate::{fn_from_erased, resolve_fn_opt, Resolver};

/// Ray hook for `collide_world` affectors; see
/// [`ParticleRaycastFn`] in `deerpunk_engine_ffi` for the exact contract.
pub use deerpunk_engine_ffi::ParticleRaycastFn;

type EmitFn = extern "C" fn(
    *mut u8,
    // effect `&str`
    *const u8,
    usize,
    // pos + vel
    f32,
    f32,
    f32,
    f32,
    f32,
    f32,
    // payload_json `&str`
    *const u8,
    usize,
) -> u32;

type SetWorldColliderFn = extern "C" fn(*mut u8, ParticleRaycastFn, *mut c_void) -> u32;

/// Particle API failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticlesError {
    /// This host exposes no bind for the call (client gamelib, older host).
    Unsupported,
}

impl std::fmt::Display for ParticlesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported => f.write_str("particle method unsupported by this host"),
        }
    }
}

impl std::error::Error for ParticlesError {}

/// Typed handle to the host particle system, obtained from
/// [`EngineApi::particles`](super::EngineApi).
pub struct ParticlesApi {
    ctx: *mut u8,
    emit_fn: Option<EmitFn>,
    set_world_collider_fn: Option<SetWorldColliderFn>,
}

unsafe impl Send for ParticlesApi {}
unsafe impl Sync for ParticlesApi {}

impl ParticlesApi {
    pub(crate) fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            emit_fn: resolve_fn_opt(r, "v1:particles:emit")
                .map(|p| unsafe { fn_from_erased::<EmitFn>(p) }),
            set_world_collider_fn: resolve_fn_opt(r, "v1:particles:set_world_collider")
                .map(|p| unsafe { fn_from_erased::<SetWorldColliderFn>(p) }),
        }
    }

    /// Emit a burst of `effect` (client catalog name) at `pos` with inherited
    /// `vel` on every play-phase client. `payload_json` is a serialized
    /// `SpawnPayload` (`{}` = template defaults). Returns non-zero when the
    /// host accepted it; `0` means it was rejected (bad JSON, unknown effect,
    /// or no client) — the reject reason is logged by the host.
    pub fn emit(
        &self,
        effect: &str,
        pos: [f32; 3],
        vel: [f32; 3],
        payload_json: &str,
    ) -> Result<u32, ParticlesError> {
        let f = self.emit_fn.ok_or(ParticlesError::Unsupported)?;
        let ev = effect.as_bytes();
        let pj = payload_json.as_bytes();
        Ok(f(
            self.ctx,
            ev.as_ptr(),
            ev.len(),
            pos[0],
            pos[1],
            pos[2],
            vel[0],
            vel[1],
            vel[2],
            pj.as_ptr(),
            pj.len(),
        ))
    }

    /// Register the client's world ray hook for `collide_world` affectors.
    /// Must be called before the particle catalog loads — a `collide_world`
    /// effect is a hard load error without it. `user_data` passes through and
    /// must stay alive for the session (no drop callback).
    pub fn set_world_collider(
        &self,
        raycast: ParticleRaycastFn,
        user_data: *mut c_void,
    ) -> Result<u32, ParticlesError> {
        let f = self
            .set_world_collider_fn
            .ok_or(ParticlesError::Unsupported)?;
        Ok(f(self.ctx, raycast, user_data))
    }
}
