//! Baked volumetric shadow for a static volumetric light (`SpotLight`).

/// Baked radial-depth occlusion for one volumetric light (`SpotLight`),
/// attached alongside it on the same entity (static lights only — the component is
/// never re-baked per frame).
///
/// 32×32 octahedral map, one `u32` per texel, four packed `u8` depth lanes
/// little-endian per word (lane 0 = nearest). Each lane holds
/// `distance / light.range * 255` rounded; `255` = no occlusion at that
/// depth. Direction encoding: `n = dir / L1(dir)`; when `n.z < 0`,
/// `xy = (1 - abs(yx)) * sign_not_zero(xy)`; `uv = xy * 0.5 + 0.5`; texel
/// `(u * 32, v * 32)`, row-major.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VolumeShadow {
    pub depth: [u32; 256],
}

impl Default for VolumeShadow {
    fn default() -> Self {
        // Fully unoccluded: every lane reads "no occlusion".
        Self {
            depth: [0xFFFF_FFFF_u32; 256],
        }
    }
}
