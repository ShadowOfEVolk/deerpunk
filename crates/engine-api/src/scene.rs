use crate::Resolver;

fn resolve(r: Resolver, name: &str) -> *const () {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        panic!("[engine-api] unresolved method: {}", name);
    }
    ptr
}

pub use deerpunk_engine_common::material::MaterialHandle;
pub use deerpunk_engine_common::scene_submit::{SceneSlot, SceneSubmit, SceneSubmitBin};

type InsertFn = extern "C" fn(*mut u8, *const SceneSubmit) -> i32;
type UpdateAuxFn = extern "C" fn(*mut u8, u32, u32) -> i32;
type UpdateMaterialFn = extern "C" fn(*mut u8, u32, u32) -> i32;
type SetHiddenFn = extern "C" fn(*mut u8, u32, u32) -> i32;
type RemoveFn = extern "C" fn(*mut u8, u32) -> i32;
type EpochFn = extern "C" fn(*mut u8) -> u64;

pub struct SceneApi {
    ctx: *mut u8,
    insert_fn: InsertFn,
    update_aux_fn: UpdateAuxFn,
    update_material_fn: UpdateMaterialFn,
    set_hidden_fn: SetHiddenFn,
    remove_fn: RemoveFn,
    epoch_fn: EpochFn,
}

unsafe impl Send for SceneApi {}
unsafe impl Sync for SceneApi {}

impl SceneApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            insert_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:scene:insert")) },
            update_aux_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:scene:update_aux")) },
            update_material_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:scene:update_material"))
            },
            set_hidden_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:scene:set_hidden")) },
            remove_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:scene:remove")) },
            epoch_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:scene:epoch")) },
        }
    }

    /// Insert one persistent scene object. Returns its slot id, stable until
    /// removed. Slots with a non-zero `desc.entity` are dropped by the engine
    /// once that client-world entity is destroyed.
    pub fn insert(&self, desc: &SceneSubmit) -> Option<SceneSlot> {
        let slot = (self.insert_fn)(self.ctx, desc);
        if slot < 0 {
            None
        } else {
            Some(slot as SceneSlot)
        }
    }

    /// Rewrite `material_data.y` of one slot.
    pub fn update_aux(&self, slot: SceneSlot, aux: u32) -> bool {
        (self.update_aux_fn)(self.ctx, slot, aux) != 0
    }

    /// New material for one slot: the engine re-resolves the shader and the GPU
    /// material row from the handle.
    pub fn update_material(&self, slot: SceneSlot, material: MaterialHandle) -> bool {
        (self.update_material_fn)(self.ctx, slot, material.0) != 0
    }

    /// Hide / show one slot. Hidden slots stay in the scene and skip the draw.
    pub fn set_hidden(&self, slot: SceneSlot, hidden: bool) -> bool {
        (self.set_hidden_fn)(self.ctx, slot, u32::from(hidden)) != 0
    }

    /// Drop one slot. Its id is reused by later inserts.
    pub fn remove(&self, slot: SceneSlot) -> bool {
        (self.remove_fn)(self.ctx, slot) != 0
    }

    /// Scene clear epoch: changes whenever `clear()` dropped every persistent
    /// slot, so submitters can drop cached slot ids from before it.
    pub fn epoch(&self) -> u64 {
        (self.epoch_fn)(self.ctx)
    }
}
