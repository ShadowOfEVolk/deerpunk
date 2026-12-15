//! Forward spot light (position and cone axis from the entity transform).

/// Forward spot light (position + cone axis from the entity's transform).
///
/// The cone axis is the entity's local **+Y forward** basis vector
/// (`rotation * Vec3::Y`, the same convention as the camera view matrix) —
/// no Euler angles anywhere in the extract or render path.
use super::LightFlags;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SpotLight {
    /// Linear RGB tint (0..1+).
    pub color: [f32; 3],
    pub intensity: f32,
    /// Falloff radius (world units). Outside → no contribution.
    pub range: f32,
    /// Inner cone half-angle (radians): full contribution inside.
    pub inner_angle: f32,
    /// Outer cone half-angle (radians): zero contribution beyond (smooth edge).
    pub outer_angle: f32,
    /// Projected-cookie texture slot (`0` = no cookie, sampled as white).
    pub cookie: u32,
    /// Which passes this light contributes to.
    pub flags: LightFlags,
    /// Surface-shadow strength multiplier (0..1); `1.0` = full shadows.
    pub shadow_strength: f32,
}

impl Default for SpotLight {
    fn default() -> Self {
        Self {
            color: [1.0, 0.95, 0.85],
            intensity: 0.5,
            range: 700.0,
            inner_angle: 0.31,
            outer_angle: 0.56,
            cookie: 0,
            flags: LightFlags::ALL,
            shadow_strength: 1.0,
        }
    }
}

impl SpotLight {
    pub fn new(
        color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_angle: f32,
        outer_angle: f32,
    ) -> Self {
        Self {
            color,
            intensity,
            range,
            inner_angle,
            outer_angle,
            cookie: 0,
            flags: LightFlags::ALL,
            shadow_strength: 1.0,
        }
    }
}
