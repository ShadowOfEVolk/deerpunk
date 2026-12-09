/// Skinning marker: the entity's vertices are skinned with the bone palette
/// `bone_buffer` (a [`crate::resource::bone_buffer_pool::BoneBufferPool`]
/// handle, allocated by the game via `v1:bone_buffer:alloc` and written each
/// frame by the animation system, which queries
/// `AnimationPlayer + SkinnedMesh3D` on the same entity).
///
/// Supplementary component — geometry comes from [`crate::components::Mesh3D`]
/// (standalone skinned slot) or [`crate::components::MultiMesh3D`] (skinned
/// multimesh slot, the studio path); when both geometry components are
/// present the `MultiMesh3D` slot wins, like the non-skinned rule. The
/// renderer keys the skinned vertex path and the palette bind on this marker.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinnedMesh3D {
    /// Bone palette handle (`BoneBufferPool`); `0` = none — the entity is
    /// not drawable until the game allocates its palette.
    pub bone_buffer: u32,
}

impl Default for SkinnedMesh3D {
    fn default() -> Self {
        Self { bone_buffer: 0 }
    }
}

impl SkinnedMesh3D {
    pub fn new(bone_buffer: u32) -> Self {
        Self { bone_buffer }
    }
}

const _: () = assert!(std::mem::size_of::<SkinnedMesh3D>() == 4);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_is_palette_only() {
        let m = SkinnedMesh3D::new(7);
        assert_eq!(m.bone_buffer, 7);
        assert_eq!(SkinnedMesh3D::default().bone_buffer, 0);
    }
}
