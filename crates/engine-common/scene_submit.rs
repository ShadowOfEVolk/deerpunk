//! C layout for the `v1:scene` namespace: persistent scene objects. One
//! [`SceneSubmit`] is one scene slot — shared transform and material, its
//! `bins` are the index ranges the slot draws. Unlike the per-frame
//! [`crate::mesh_submit`] records, the engine keeps the slot until it is
//! removed or its entity dies.

/// Id of a persistent scene slot. Stable until removed; a removed id is handed
/// out again by later inserts.
pub type SceneSlot = u32;

/// One index range of the mesh. `index_count == 0` = to the end of the mesh.
/// `face` `0` = always drawn, `1..=6` cardinal.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SceneSubmitBin {
    pub first_index: u32,
    pub index_count: u32,
    pub face: u8,
    pub _pad: [u8; 3],
}

/// Maximum `bins` one [`SceneSubmit`] may carry. A chunk-sized mesh fits its
/// face partitions well below this; more means the record is malformed.
pub const SCENE_SUBMIT_MAX_BINS: u32 = 64;

/// One persistent scene object.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SceneSubmit {
    /// Client-world entity the object belongs to; the scene drops the slot once
    /// that entity is destroyed. `0` = the submitter removes the slot itself.
    pub entity: u64,
    /// `MeshHandle`.
    pub mesh: u64,
    /// `MaterialHandle`: the engine takes the shader and the GPU material row
    /// from it.
    pub material: u32,
    /// Copied to `material_data.y`.
    pub uniform_aux: u32,
    pub layer_mask: u32,
    pub _pad: u32,
    pub position: [f32; 3],
    pub _pad_pos: f32,
    /// xyzw.
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub _pad_scale: f32,
    /// World-space; the engine does not transform them.
    pub bounds_min: [f32; 3],
    pub _pad_min: f32,
    /// World-space; the engine does not transform them.
    pub bounds_max: [f32; 3],
    pub _pad_max: f32,
    /// Index ranges, one geo each. `0` = whole mesh, face `0`.
    pub bin_count: u32,
    /// Aligns the pointer below.
    pub _pad_tail: u32,
    pub bins: *const SceneSubmitBin,
}

const _: () = assert!(std::mem::size_of::<SceneSubmitBin>() == 12);
const _: () = assert!(std::mem::size_of::<SceneSubmit>() == 128);

impl SceneSubmit {
    /// Pure shape validation shared by the host FFI and
    /// `ClientEngine::scene_insert`: layer mask, bin cap, `bins` pointer.
    /// Mesh / material existence needs the registries and stays with the
    /// caller.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.layer_mask == 0 {
            return Err("layer_mask is 0");
        }
        if self.bin_count > SCENE_SUBMIT_MAX_BINS {
            return Err("bin_count is over SCENE_SUBMIT_MAX_BINS");
        }
        if self.bin_count > 0 && self.bins.is_null() {
            return Err("bins is null with bin_count > 0");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_desc() -> SceneSubmit {
        SceneSubmit {
            entity: 7,
            mesh: 1,
            material: 1,
            uniform_aux: 0,
            layer_mask: 1,
            _pad: 0,
            position: [0.0; 3],
            _pad_pos: 0.0,
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
            _pad_scale: 0.0,
            bounds_min: [0.0; 3],
            _pad_min: 0.0,
            bounds_max: [1.0; 3],
            _pad_max: 0.0,
            bin_count: 0,
            _pad_tail: 0,
            bins: std::ptr::null(),
        }
    }

    #[test]
    fn ffi_layout() {
        assert_eq!(std::mem::size_of::<SceneSubmitBin>(), 12);
        assert_eq!(std::mem::size_of::<SceneSubmit>(), 128);
    }

    #[test]
    fn accepts_whole_mesh_and_binned() {
        let mut desc = valid_desc();
        assert!(desc.validate().is_ok());
        let bins = [SceneSubmitBin {
            first_index: 0,
            index_count: 4,
            face: 1,
            _pad: [0; 3],
        }];
        desc.bin_count = 1;
        desc.bins = bins.as_ptr();
        assert!(desc.validate().is_ok());
    }

    #[test]
    fn accepts_bin_count_at_cap() {
        let mut desc = valid_desc();
        let bins = [SceneSubmitBin {
            first_index: 0,
            index_count: 0,
            face: 0,
            _pad: [0; 3],
        }; SCENE_SUBMIT_MAX_BINS as usize];
        desc.bin_count = SCENE_SUBMIT_MAX_BINS;
        desc.bins = bins.as_ptr();
        assert!(desc.validate().is_ok());
    }

    #[test]
    fn refuses_zero_layer_mask() {
        let mut desc = valid_desc();
        desc.layer_mask = 0;
        assert!(desc.validate().is_err());
    }

    #[test]
    fn refuses_bin_count_over_cap() {
        let mut desc = valid_desc();
        desc.bin_count = SCENE_SUBMIT_MAX_BINS + 1;
        desc.bins = std::ptr::NonNull::dangling().as_ptr();
        assert!(desc.validate().is_err());
    }

    #[test]
    fn refuses_null_bins_with_count() {
        let mut desc = valid_desc();
        desc.bin_count = 2;
        desc.bins = std::ptr::null();
        assert!(desc.validate().is_err());
    }
}
