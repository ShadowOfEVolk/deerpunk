///! Forward point light (position from [`super::TransformComponent`]).
use super::LightFlags;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PointLight {
    /// Linear RGB tint (0..1+).
    pub color: [f32; 3],
    pub intensity: f32,
    /// Falloff radius (world units). Outside → no contribution.
    pub range: f32,
    /// Which passes this light contributes to.
    pub flags: LightFlags,
    /// Surface-shadow strength multiplier (0..1); `1.0` = full shadows.
    pub shadow_strength: f32,
}

impl Default for PointLight {
    fn default() -> Self {
        Self {
            color: [1.0, 0.85, 0.55],
            intensity: 0.28,
            range: 550.0,
            flags: LightFlags::ALL,
            shadow_strength: 1.0,
        }
    }
}

impl PointLight {
    pub fn new(color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self {
            color,
            intensity,
            range,
            flags: LightFlags::ALL,
            shadow_strength: 1.0,
        }
    }
}
