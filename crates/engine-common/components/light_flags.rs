//! Per-pass lighting participation flags for [`PointLight`] and [`SpotLight`].

/// Bitmask selecting which render passes a light contributes to.
/// A light that skips surface lighting but keeps screen-space shadows
/// (`!contains(SURFACES) && contains(SCREEN_SPACE_SHADOWS)`) is **virtual**:
/// it lights nothing directly, only its occlusion is visible.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LightFlags(pub u32);

impl LightFlags {
    pub const SURFACES: Self = Self(1);
    pub const VOLUMETRICS: Self = Self(2);
    pub const SCREEN_SPACE_SHADOWS: Self = Self(4);
    pub const ALL: Self = Self(
        Self::SURFACES.0 | Self::VOLUMETRICS.0 | Self::SCREEN_SPACE_SHADOWS.0,
    );

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Surface-lit by nobody, shadowed by screen-space shadows.
    pub const fn is_virtual(self) -> bool {
        !self.contains(Self::SURFACES) && self.contains(Self::SCREEN_SPACE_SHADOWS)
    }
}

impl Default for LightFlags {
    fn default() -> Self {
        Self::ALL
    }
}

impl std::ops::BitOr for LightFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}
