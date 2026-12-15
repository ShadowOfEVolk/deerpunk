//! Multi-group mesh renderer: ONE scene slot drawing a whole multi-group
//! mesh (map world geometry) with per-group frustum/HiZ culling gated by a
//! visibility bitmask. The scene-sync builds one multimesh slot per entity
//! carrying [`MultiMesh3D`]; the GPU cull skips groups whose mask bit
//! is `0` before any test (render and shadow passes alike), so visibility is
//! a plain component write — no slot churn, no per-group `set_hidden`.
//!
//! # Pointer lifetime contract (ColliderPart-style)
//!
//! [`MultiMesh3D::groups`] (and the mask words behind
//! [`MultiMesh3D::mask`] when `mask_words > MULTIMESH_INLINE_MASK_WORDS`)
//! are **caller-owned and must stay valid for the component's lifetime**: the
//! setter (the game) keeps the group array and the mask word rows alive while
//! the component exists on the entity, like `Collider.parts` arena data. The
//! engine treats the arrays as immutable while the pointer identity
//! `(groups, group_count)` is unchanged — to change the group array, set the
//! component again with a different `(groups, group_count)` (a new set with
//! the same identity only refreshes the mask). Nothing on the engine side
//! copies the group array; readers dereference it in place (scene-sync slot
//! build) or compare identity (set path, scene-sync diff).
//!
//! The mask is the ONE field expected to change: a visibility write re-points
//! `mask[0]` at the setter's current word row (or rewrites the inline words).
//! The set path copies those words into the slot's own GPU mask buffer in
//! place — no allocation when the word count is unchanged, no copy at all
//! when the words are identical to the slot's current mask.
//!
//! # Skinned entities
//!
//! A `SkinnedMesh3D` on the same entity turns the slot into a SKINNED
//! multimesh: its `bone_buffer` packs the bind family (`FAMILY_SKINNED |
//! palette`) the cull plan and mesh pass key on — the group's material
//! shader must then be a skinned-vertex-layout shader matching the mesh's
//! stride, and the component's `mesh` must carry joint/weight vertex data.

use crate::material::MaterialHandle;
use crate::resource::mesh_handle::MeshHandle;

/// Mask words held inline in [`MultiMesh3D::mask`]. More words means
/// `mask[0]` is reinterpreted as `*const u64` into caller-owned memory (same
/// lifetime contract as `groups`).
pub const MULTIMESH_INLINE_MASK_WORDS: u32 = 4;

/// Group bits one inline mask covers (`4 × u64`).
pub const MULTIMESH_INLINE_GROUP_BITS: u32 = MULTIMESH_INLINE_MASK_WORDS * 64;

/// Upper bound for [`MultiMesh3D::group_count`] accepted at set time.
/// Leaf-per-group worlds reach thousands of groups (leafs × textures); the
/// cap only turns a garbage pointer into a rejected set instead of a wild
/// dereference.
pub const MULTIMESH_MAX_GROUPS: u32 = 65_536;

/// Upper bound for [`MultiMesh3D::mask_words`] (u64 words) accepted at
/// set time: 4096 words = 262144 group bits.
pub const MULTIMESH_MAX_MASK_WORDS: u32 = 4096;

/// One draw group of a [`MultiMesh3D`] mesh: an index range into the
/// slot's mesh, its material and its model-space AABB.
///
/// `index_count == 0` spans from `first_index` to the end of the mesh (same
/// convention as [`crate::scene_submit::SceneSubmitBin`]). The bounds are
/// MODEL-space: the engine bakes them to world space with the entity's
/// transform when it builds the slot and re-derives them on every transform
/// update — a moving multimesh entity keeps fresh cull bounds with no
/// group-array rebuild.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshGroup {
    /// Mesh-relative first index.
    pub first_index: u32,
    /// Mesh-relative index count; `0` = to the end of the mesh.
    pub index_count: u32,
    /// The group draws with this material's shader and GPU material row.
    pub material: MaterialHandle,
    /// Model-space AABB relative to the entity transform (see the type doc).
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    /// The group's actual vertex stride is the one its shader's vertex layout
    /// declares (per group of a mixed-layout mesh, whose `vertex_size` is the
    /// LCM of the participating strides with vertex bytes padded to a
    /// multiple of it so a pooled base address stays divisible by every
    /// stride). This offset is byte-aligned to that stride.
    pub vertex_offset: u32,
}

const _: () = assert!(std::mem::size_of::<MeshGroup>() == 40);

/// POD scene component: one mesh + one group array + one visibility mask.
///
/// The `groups` pointer and the pointer-form mask words stay caller-owned for
/// the component's lifetime (see the module doc); readers dereference them
/// under that contract and never copy them into engine-owned storage.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MultiMesh3D {
    /// The one mesh all groups index into (`MeshHandle`).
    pub mesh: MeshHandle,
    /// Caller-owned [`MeshGroup`] array, valid while the component lives.
    /// Identity `(groups, group_count)` keys the group array: the same
    /// identity across sets means "groups unchanged — mask write only".
    pub groups: *const MeshGroup,
    pub group_count: u32,
    /// Inline mask words for `mask_words <= MULTIMESH_INLINE_MASK_WORDS`;
    /// otherwise `mask[0]` reinterpreted as `*const u64` to caller-owned
    /// words (same lifetime contract as `groups`).
    pub mask: [u64; MULTIMESH_INLINE_MASK_WORDS as usize],
    /// Mask word (u64) count: one bit per group, group `g` = bit `g`.
    pub mask_words: u32,
    /// Camera bits the slot draws for (same meaning as
    /// [`crate::components::Mesh3D::layer_mask`]; the parent and every
    /// carrier row carry it). Fills the struct's tail padding — the size
    /// stays 64.
    pub layer_mask: u32,
}

const _: () = assert!(std::mem::size_of::<MultiMesh3D>() == 64);

impl MultiMesh3D {
    /// A component with no groups and an empty (nothing visible) mask.
    pub fn empty(mesh: MeshHandle) -> Self {
        Self {
            mesh,
            groups: std::ptr::null(),
            group_count: 0,
            mask: [0; MULTIMESH_INLINE_MASK_WORDS as usize],
            mask_words: 0,
            layer_mask: crate::components::render_layer::RENDER_LAYER_DEFAULT_DRAW,
        }
    }

    /// Cheap set-time validation of the caller-owned arrays (no dereference,
    /// no copy): group count within cap and non-null, mask word count within
    /// cap and covering every group bit.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.group_count > MULTIMESH_MAX_GROUPS {
            return Err("group_count over MULTIMESH_MAX_GROUPS");
        }
        if self.group_count > 0 && self.groups.is_null() {
            return Err("groups is null with group_count > 0");
        }
        if self.mask_words > MULTIMESH_MAX_MASK_WORDS {
            return Err("mask_words over MULTIMESH_MAX_MASK_WORDS");
        }
        if (self.mask_words as u64) * 64 < self.group_count as u64 {
            return Err("mask covers fewer bits than there are groups");
        }
        Ok(())
    }

    /// The group array copied out of the setter memory. The caller of the
    /// build path needs owned values only to resolve materials — the copy
    /// happens once per group-array change, never per mask write.
    ///
    /// # Safety
    /// `groups` must point to `group_count` initialized `MeshGroup`s, alive
    /// per the component's pointer contract.
    pub unsafe fn copy_groups(&self) -> Vec<MeshGroup> {
        if self.group_count == 0 {
            return Vec::new();
        }
        std::slice::from_raw_parts(self.groups, self.group_count as usize).to_vec()
    }

    /// The mask words as a borrowed slice — inline words, or the caller-owned
    /// array behind `mask[0]`. Borrows the setter memory per the component's
    /// pointer contract; no copy, no allocation (the set path's steady state
    /// reads this to compare against the slot's current mask).
    ///
    /// # Safety
    /// With `mask_words > MULTIMESH_INLINE_MASK_WORDS`, `mask[0]` must
    /// reinterpret to `mask_words` initialized `u64`s, alive per the
    /// component's pointer contract.
    pub unsafe fn mask_words_slice(&self) -> &[u64] {
        let words = self.mask_words as usize;
        if words <= MULTIMESH_INLINE_MASK_WORDS as usize {
            return &self.mask[..words];
        }
        // SAFETY: pointer-form mask — `mask[0]` HOLDS the pointer to the
        // caller-owned row (per the component contract); the setter
        // guarantees `mask_words` live words behind it.
        let ptr = self.mask[0] as usize as *const u64;
        std::slice::from_raw_parts(ptr, words)
    }
}

impl std::fmt::Debug for MultiMesh3D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The pointers are print-neutral (caller-owned); only the counts
        // describe the component.
        f.debug_struct("MultiMesh3D")
            .field("mesh", &self.mesh)
            .field("group_count", &self.group_count)
            .field("mask_words", &self.mask_words)
            .finish()
    }
}

/// Group bit `g` of a multimesh slot: visible ⇔ the bit is set. A cleared bit
/// skips the group before any cull test; it never enters the render list and
/// casts no shadow. Words past the mask end read as not visible: the setter
/// sizes the mask to cover its groups, so a bit past the end is undefined
/// input.
#[inline]
pub fn mask_bit_set(words: &[u64], bit: u32) -> bool {
    match words.get((bit >> 6) as usize) {
        Some(&w) => w & (1u64 << (bit & 63)) != 0,
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(i: u32) -> MeshGroup {
        MeshGroup {
            first_index: i * 3,
            index_count: 3,
            material: MaterialHandle(i + 1),
            bounds_min: [0.0; 3],
            bounds_max: [1.0; 3],
            vertex_offset: 0,
        }
    }

    /// Inline decode: `mask_words <= 4` reads the struct's own words and
    /// never touches the pointer form.
    #[test]
    fn inline_mask_decode() {
        let mut m = MultiMesh3D::empty(MeshHandle::INVALID);
        m.mask = [0b1011, 0, 1, 0];
        m.mask_words = 3;
        let words = unsafe { m.mask_words_slice() };
        assert_eq!(words, &[0b1011, 0, 1]);
        assert!(mask_bit_set(words, 0));
        assert!(!mask_bit_set(words, 2));
        assert!(mask_bit_set(words, 128));
        assert!(!mask_bit_set(words, 129));
    }

    /// Pointer decode: `mask_words > 4` reinterprets `mask[0]` as
    /// `*const u64` into caller-owned words — the path leaf-per-group worlds
    /// (thousands of groups) require.
    #[test]
    fn pointer_mask_decode() {
        let owned = vec![u64::MAX, 0, 0, 0, 0b11, 5];
        let mut m = MultiMesh3D::empty(MeshHandle::INVALID);
        m.mask[0] = owned.as_ptr() as u64;
        m.mask_words = owned.len() as u32;
        let words = unsafe { m.mask_words_slice() };
        assert_eq!(words, &owned[..]);
        assert!(mask_bit_set(words, 256));
        assert!(!mask_bit_set(words, 258));
        assert!(!mask_bit_set(words, 383));
    }

    /// Oversized or null-pointer sets are rejected by `validate`, not
    /// trusted.
    #[test]
    fn validate_rejects_malformed_input() {
        let mut m = MultiMesh3D::empty(MeshHandle::INVALID);
        assert_eq!(m.validate(), Ok(()));
        m.group_count = MULTIMESH_MAX_GROUPS + 1;
        assert!(m.validate().is_err());
        m.group_count = 2;
        assert!(m.validate().is_err()); // null groups
        m.groups = [group(0), group(1)].as_ptr();
        m.mask_words = MULTIMESH_MAX_MASK_WORDS + 1;
        assert!(m.validate().is_err());
        m.mask_words = MULTIMESH_INLINE_MASK_WORDS + 1;
        m.mask[0] = 0; // null pointer-form words
        assert_eq!(m.validate(), Ok(())); // counts fine; deref is the reader's contract
        m.mask_words = 0;
        assert!(m.validate().is_err()); // mask does not cover the groups
        m.mask_words = 1;
        assert_eq!(m.validate(), Ok(()));
    }

    /// Groups copy round-trips the setter array in order.
    #[test]
    fn groups_copy_round_trips() {
        let owned = vec![group(0), group(1), group(2)];
        let mut m = MultiMesh3D::empty(MeshHandle::INVALID);
        m.groups = owned.as_ptr();
        m.group_count = owned.len() as u32;
        assert_eq!(unsafe { m.copy_groups() }, owned);
        m.group_count = 0;
        assert!(unsafe { m.copy_groups() }.is_empty());
    }
}
