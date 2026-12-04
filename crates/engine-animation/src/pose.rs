//! SoA pose buffers and the operations that consume them.

use glam::Mat4;

use crate::error::AnimationError;
use crate::ffi::{self, AlignedVec, SOA_ELEMENT_F32};
use crate::skeleton::Skeleton;

/// A 16-byte aligned buffer of SoA transforms, the currency of the ozz
/// runtime: one element per group of 4 joints, laid out as 40 f32 -
/// `translation.x[4], translation.y[4], translation.z[4]`, then
/// `rotation.x[4] .. rotation.w[4]` (quaternion), then
/// `scale.x[4] .. scale.z[4]`.
///
/// Buffers are zero-initialized, so an unsampled pose is T-identity
/// (translation 0, rotation identity, scale 1).
pub struct Pose {
    buffer: AlignedVec,
    soa_count: usize,
}

impl Pose {
    /// Allocates a zeroed pose buffer for `soa_count` SoA elements.
    pub fn new(soa_count: usize) -> Result<Self, AnimationError> {
        if soa_count == 0 {
            return Err(AnimationError::InvalidArgument);
        }
        Ok(Self {
            buffer: AlignedVec::zeroed(soa_count * SOA_ELEMENT_F32)?,
            soa_count,
        })
    }

    pub fn soa_count(&self) -> usize {
        self.soa_count
    }

    /// Number of joints this buffer can hold (`soa_count * 4`, possibly
    /// rounded up from the skeleton's joint count).
    pub fn joint_capacity(&self) -> usize {
        self.soa_count * 4
    }

    /// The raw SoA lanes, 40 f32 per element.
    pub fn as_f32(&self) -> &[f32] {
        self.buffer.as_slice()
    }

    /// The raw SoA lanes, mutable for debugging or upload preparation.
    pub fn as_mut_f32(&mut self) -> &mut [f32] {
        self.buffer.as_mut_slice()
    }
}

/// Computes model-space matrices from a sampled local-space pose.
///
/// `out` must hold exactly `skeleton.num_joints()` matrices. ozz and glam
/// share the column-major convention, so each matrix is written as four
/// consecutive float4 columns - `Mat4` memory as-is, ready for `Mat4 * vec4`.
pub fn local_to_model(
    skeleton: &Skeleton,
    local: &Pose,
    out: &mut [Mat4],
) -> Result<(), AnimationError> {
    if out.len() != skeleton.num_joints() || local.soa_count() < skeleton.num_soa_joints() {
        return Err(AnimationError::InvalidArgument);
    }
    ffi::local_to_model(skeleton.handle(), local.as_f32(), out)
}

/// Blends `layers` of sampled poses into `out` in one pass.
///
/// Weights are normalized inside ozz: layers with weight `<= 0` are skipped,
/// and joints whose accumulated normalized weight falls below the blend
/// threshold (0.1) fall back to the skeleton rest pose, so an all-zero layer
/// set yields the rest pose.
pub fn blend(
    skeleton: &Skeleton,
    layers: &[(&Pose, f32)],
    out: &mut Pose,
) -> Result<(), AnimationError> {
    if layers.is_empty() || out.soa_count() < skeleton.num_soa_joints() {
        return Err(AnimationError::InvalidArgument);
    }
    ffi::blend(
        skeleton.handle(),
        layers,
        skeleton.num_soa_joints(),
        out.as_mut_f32(),
    )
}
