//! `v1:lightgrid:*` — the client light grid a gamelib bakes and pushes.
//!
//! Geometry is `deerpunk_engine_ffi::lightgrid`; chunk `c` spans
//! `[c * chunk_size, (c + 1) * chunk_size)`, aligned to origin zero, X fastest,
//! probes at cell centers. Every method returns `false` when the host rejects
//! the call (unknown slot, invalid color, wrong probe count, …).

use crate::{fn_from_erased, Resolver};
use deerpunk_engine_ffi::lightgrid::{
    LightGridChunkCoord, LightGridConfig, LightGridLayer, LightGridRgb, LightGridSample,
    LightGridSlotUpdate,
};
pub use deerpunk_engine_ffi::lightgrid::{LIGHTGRID_FILTER_NEAREST, LIGHTGRID_FILTER_TRILINEAR};

type GetConfigFn = extern "C" fn(*mut u8, *mut LightGridConfig) -> bool;
type SampleFn = extern "C" fn(*mut u8, f32, f32, f32, u32, *mut LightGridSample) -> bool;
type SetSlotFn = extern "C" fn(*mut u8, u32, LightGridRgb) -> bool;
type SetSlotsFn = extern "C" fn(*mut u8, *const LightGridSlotUpdate, usize) -> bool;
type UploadChunkFn =
    extern "C" fn(*mut u8, LightGridChunkCoord, *const LightGridLayer, usize) -> bool;
type RemoveChunkFn = extern "C" fn(*mut u8, LightGridChunkCoord) -> bool;
type ClearFn = extern "C" fn(*mut u8) -> bool;

fn resolve(r: Resolver, name: &str) -> Option<*const ()> {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

pub struct LightGridApi {
    ctx: *mut u8,
    get_config_fn: Option<GetConfigFn>,
    sample_fn: Option<SampleFn>,
    set_slot_fn: Option<SetSlotFn>,
    set_slots_fn: Option<SetSlotsFn>,
    upload_chunk_fn: Option<UploadChunkFn>,
    update_chunk_fn: Option<UploadChunkFn>,
    remove_chunk_fn: Option<RemoveChunkFn>,
    clear_fn: Option<ClearFn>,
}

unsafe impl Send for LightGridApi {}
unsafe impl Sync for LightGridApi {}

impl LightGridApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        fn erase<T: Copy>(r: Resolver, name: &str) -> Option<T> {
            resolve(r, name).map(|p| unsafe { fn_from_erased(p) })
        }
        Self {
            ctx,
            get_config_fn: erase(r, "v1:lightgrid:get_config"),
            sample_fn: erase(r, "v1:lightgrid:sample"),
            set_slot_fn: erase(r, "v1:lightgrid:set_slot"),
            set_slots_fn: erase(r, "v1:lightgrid:set_slots"),
            upload_chunk_fn: erase(r, "v1:lightgrid:upload_chunk"),
            update_chunk_fn: erase(r, "v1:lightgrid:update_chunk"),
            remove_chunk_fn: erase(r, "v1:lightgrid:remove_chunk"),
            clear_fn: erase(r, "v1:lightgrid:clear"),
        }
    }

    /// Panic at the call site when the host omits this client-only namespace
    /// (dedicated build). `new` never fails; only touching the API does.
    fn need<T: Copy>(&self, f: &Option<T>, name: &'static str) -> T {
        crate::optional_fn(f, name)
    }

    /// Current grid geometry, or `None` if the host has no client.
    pub fn get_config(&self) -> Option<LightGridConfig> {
        let mut out = LightGridConfig {
            chunk_size: 0.0,
            probe_spacing: 0.0,
            probes_per_axis: 0,
        };
        (self.need(&self.get_config_fn, "v1:lightgrid:get_config"))(self.ctx, &mut out)
            .then_some(out)
    }

    /// Sample the resulting light grid RGB at a world position: every slot
    /// layer times that slot's live multiplier (slot 0 is the reserved white
    /// unit multiplier), summed. `filter` is [`LIGHTGRID_FILTER_NEAREST`] or
    /// [`LIGHTGRID_FILTER_TRILINEAR`]. `None` only when the host rejects the
    /// call; `Some(sample)` with `valid == false` means no data there.
    pub fn sample(&self, pos: [f32; 3], filter: u32) -> Option<LightGridSample> {
        let mut out = LightGridSample {
            rgb: LightGridRgb {
                r: 0.0,
                g: 0.0,
                b: 0.0,
            },
            valid: false,
        };
        (self.need(&self.sample_fn, "v1:lightgrid:sample"))(
            self.ctx, pos[0], pos[1], pos[2], filter, &mut out,
        )
        .then_some(out)
    }

    /// Register a slot's RGB multiplier (the Light Styles analog). Slot 0 is
    /// the reserved unit layer and is rejected here; upload it as a layer.
    pub fn set_slot(&self, slot: u32, rgb: LightGridRgb) -> bool {
        (self.need(&self.set_slot_fn, "v1:lightgrid:set_slot"))(self.ctx, slot, rgb)
    }

    /// Update the colors of already-registered slots in one batch, in place.
    /// The whole batch is rejected if any entry is reserved (slot 0),
    /// unregistered, or has an invalid RGB; duplicates are last-write wins.
    pub fn set_slots(&self, updates: &[LightGridSlotUpdate]) -> bool {
        (self.need(&self.set_slots_fn, "v1:lightgrid:set_slots"))(
            self.ctx,
            updates.as_ptr(),
            updates.len(),
        )
    }

    /// Create/replace a chunk from `layers` (one probe brick per slot).
    pub fn upload_chunk(&self, coord: LightGridChunkCoord, layers: &[LightGridLayer]) -> bool {
        (self.need(&self.upload_chunk_fn, "v1:lightgrid:upload_chunk"))(
            self.ctx,
            coord,
            layers.as_ptr(),
            layers.len(),
        )
    }

    /// Update existing layers of an existing chunk.
    pub fn update_chunk(&self, coord: LightGridChunkCoord, layers: &[LightGridLayer]) -> bool {
        (self.need(&self.update_chunk_fn, "v1:lightgrid:update_chunk"))(
            self.ctx,
            coord,
            layers.as_ptr(),
            layers.len(),
        )
    }

    /// Drop a chunk. Returns whether it existed.
    pub fn remove_chunk(&self, coord: LightGridChunkCoord) -> bool {
        (self.need(&self.remove_chunk_fn, "v1:lightgrid:remove_chunk"))(self.ctx, coord)
    }

    /// Drop every chunk and slot registration.
    pub fn clear(&self) -> bool {
        (self.need(&self.clear_fn, "v1:lightgrid:clear"))(self.ctx)
    }
}
