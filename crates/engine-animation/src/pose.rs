//! SoA pose buffers and the operations that consume them.

use glam::Mat4;

use crate::error::AnimationError;
use crate::ffi::{self, AlignedVec};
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

/// f32 lanes per SoA element (public so pose post-processing — e.g. an
/// additive override layer — can walk the buffer without duplicating the
/// layout constants).
pub const SOA_ELEMENT_F32: usize = ffi::SOA_ELEMENT_F32;

/// Offset of the rotation lane group within one SoA element: 3 translation
/// float4 lanes come first (`translation.x[4], translation.y[4],
/// translation.z[4]`), then `rotation.x[4] .. rotation.w[4]`.
const SOA_ROTATION_OFFSET_F32: usize = 12;

/// Absolute lane index of quaternion component `c` (0=x .. 3=w) of `joint`.
fn rotation_lane(joint: usize, c: usize, len: usize) -> Option<usize> {
    let base =
        (joint / 4).checked_mul(SOA_ELEMENT_F32)? + SOA_ROTATION_OFFSET_F32 + c * 4 + joint % 4;
    (base + 4 <= len).then_some(base)
}

/// Joint `joint`'s local rotation quaternion `[x, y, z, w]` from raw SoA
/// pose lanes; `None` when the joint is out of range for the buffer.
pub fn get_joint_rotation(data: &[f32], joint: usize) -> Option<[f32; 4]> {
    let lanes: [f32; 4] = [
        data[rotation_lane(joint, 0, data.len())?],
        data[rotation_lane(joint, 1, data.len())?],
        data[rotation_lane(joint, 2, data.len())?],
        data[rotation_lane(joint, 3, data.len())?],
    ];
    Some(lanes)
}

/// Overwrites joint `joint`'s local rotation quaternion `[x, y, z, w]` in
/// raw SoA pose lanes. No-op when the joint is out of range.
pub fn set_joint_rotation(data: &mut [f32], joint: usize, q: [f32; 4]) {
    for (c, &v) in q.iter().enumerate() {
        if let Some(lane) = rotation_lane(joint, c, data.len()) {
            data[lane] = v;
        }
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

/// One blending input: a sampled pose with its weight and optional per-joint
/// weights (see [`blend`]).
#[derive(Clone, Copy)]
pub struct BlendLayer<'a> {
    /// Sampled local-space pose.
    pub pose: &'a Pose,
    /// Layer weight; `<= 0` layers are skipped by the blend job.
    pub weight: f32,
    /// Per-joint influence, SoA lanes: joint `j`'s weight at linear index
    /// `j` (lane `j % 4` of SoA element `j / 4`), at least
    /// `soa_count * 4` entries. `None` = every joint weight 1.
    pub joints: Option<&'a [f32]>,
}

impl<'a> BlendLayer<'a> {
    /// A full-body layer at `weight`.
    pub fn new(pose: &'a Pose, weight: f32) -> Self {
        Self {
            pose,
            weight,
            joints: None,
        }
    }
}

/// Blends `layers` of sampled poses into `out` in one pass.
///
/// ozz normalizes per joint: layer weight × joint weight accumulates and the
/// output is the weighted average, so layers with weight `<= 0` are skipped,
/// a joint driven by one layer at weight `1` reproduces that pose, and
/// joints whose accumulated normalized weight falls below the blend
/// threshold (0.1) fall back to the skeleton rest pose — an all-zero layer
/// set yields the rest pose. With `joints` masks the per-joint weights are
/// `weight × mask[j]`, so a mask bit of `0` leaves that joint to the other
/// layers (or the rest pose) and a bit of `1` blends the layer in at its
/// full weight.
pub fn blend(
    skeleton: &Skeleton,
    layers: &[BlendLayer<'_>],
    out: &mut Pose,
) -> Result<(), AnimationError> {
    if layers.is_empty() || out.soa_count() < skeleton.num_soa_joints() {
        return Err(AnimationError::InvalidArgument);
    }
    for layer in layers {
        if let Some(joints) = layer.joints {
            if joints.len() < skeleton.num_soa_joints() * 4 {
                return Err(AnimationError::InvalidArgument);
            }
        }
    }
    ffi::blend(
        skeleton.handle(),
        layers,
        skeleton.num_soa_joints(),
        out.as_mut_f32(),
    )
}
