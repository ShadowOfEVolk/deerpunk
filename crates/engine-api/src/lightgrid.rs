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

fn resolve(r: Resolver, name: &str) -> *const () {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        panic!("[engine-api] unresolved method: {name}");
    }
    ptr
}

pub struct LightGridApi {
    ctx: *mut u8,
    get_config_fn: GetConfigFn,
    sample_fn: SampleFn,
    set_slot_fn: SetSlotFn,
    set_slots_fn: SetSlotsFn,
    upload_chunk_fn: UploadChunkFn,
    update_chunk_fn: UploadChunkFn,
    remove_chunk_fn: RemoveChunkFn,
    clear_fn: ClearFn,
}

unsafe impl Send for LightGridApi {}
unsafe impl Sync for LightGridApi {}

impl LightGridApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            get_config_fn: unsafe { fn_from_erased(resolve(r, "v1:lightgrid:get_config")) },
            sample_fn: unsafe { fn_from_erased(resolve(r, "v1:lightgrid:sample")) },
            set_slot_fn: unsafe { fn_from_erased(resolve(r, "v1:lightgrid:set_slot")) },
            set_slots_fn: unsafe { fn_from_erased(resolve(r, "v1:lightgrid:set_slots")) },
            upload_chunk_fn: unsafe { fn_from_erased(resolve(r, "v1:lightgrid:upload_chunk")) },
            update_chunk_fn: unsafe { fn_from_erased(resolve(r, "v1:lightgrid:update_chunk")) },
            remove_chunk_fn: unsafe { fn_from_erased(resolve(r, "v1:lightgrid:remove_chunk")) },
            clear_fn: unsafe { fn_from_erased(resolve(r, "v1:lightgrid:clear")) },
        }
    }

    /// Current grid geometry, or `None` if the host has no client.
    pub fn get_config(&self) -> Option<LightGridConfig> {
        let mut out = LightGridConfig {
            chunk_size: 0.0,
            probe_spacing: 0.0,
            probes_per_axis: 0,
        };
        (self.get_config_fn)(self.ctx, &mut out).then_some(out)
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
        (self.sample_fn)(self.ctx, pos[0], pos[1], pos[2], filter, &mut out).then_some(out)
    }

    /// Register a slot's RGB multiplier (the Light Styles analog). Slot 0 is
    /// the reserved unit layer and is rejected here; upload it as a layer.
    pub fn set_slot(&self, slot: u32, rgb: LightGridRgb) -> bool {
        (self.set_slot_fn)(self.ctx, slot, rgb)
    }

    /// Update the colors of already-registered slots in one batch, in place.
    /// The whole batch is rejected if any entry is reserved (slot 0),
    /// unregistered, or has an invalid RGB; duplicates are last-write wins.
    pub fn set_slots(&self, updates: &[LightGridSlotUpdate]) -> bool {
        (self.set_slots_fn)(self.ctx, updates.as_ptr(), updates.len())
    }

    /// Create/replace a chunk from `layers` (one probe brick per slot).
    pub fn upload_chunk(&self, coord: LightGridChunkCoord, layers: &[LightGridLayer]) -> bool {
        (self.upload_chunk_fn)(self.ctx, coord, layers.as_ptr(), layers.len())
    }

    /// Update existing layers of an existing chunk.
    pub fn update_chunk(&self, coord: LightGridChunkCoord, layers: &[LightGridLayer]) -> bool {
        (self.update_chunk_fn)(self.ctx, coord, layers.as_ptr(), layers.len())
    }

    /// Drop a chunk. Returns whether it existed.
    pub fn remove_chunk(&self, coord: LightGridChunkCoord) -> bool {
        (self.remove_chunk_fn)(self.ctx, coord)
    }

    /// Drop every chunk and slot registration.
    pub fn clear(&self) -> bool {
        (self.clear_fn)(self.ctx)
    }
}
