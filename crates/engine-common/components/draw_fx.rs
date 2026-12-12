//! `DrawFx` — per-entity draw override: packed RGBA tint/alpha the shaders
//! multiply over the lit output (gamelib sets/clears; e.g. GoldSrc-style
//! `rendermode`/`renderamt`/`rendercolor` parity).
//!
//! Packing (one word, mirrored into the scene slot's spare word):
//! - bit 31: present — the engine only applies the word when this bit is set,
//!   so a valid `alpha = 0` (fully invisible) is expressible.
//! - bits 22..29: alpha (8-bit, legacy `renderamt` range).
//! - bits 15..21 / 8..14 / 1..7: red / green / blue (7-bit each; tint steps
//!   of ~0.8% are imperceptible on legacy-style color modulation).
//! - bit 0: reserved, pack as 0.
//!
//! Blend mode is NOT packed: `DrawFx` with `alpha < 255` routes the slot to
//! the alpha-blended pipeline variant ([`crate::material::shader_meta`]
//! metadata still decides additive shaders); additive blending stays a
//! material property, matching how game content ships additive variants.

/// Bit 31 of [`DrawFx::packed`]: the value is present and must be applied.
pub const DRAW_FX_PRESENT: u32 = 1 << 31;
/// Bit 31 of a scene batch key: the slot draws with alpha blending forced
/// (its shader may be opaque). Engine-internal, mirrors `DRAW_FX_PRESENT`.
pub const BATCH_KEY_BLENDED: u32 = 1 << 31;
/// Mask for the shader id part of a batch key.
pub const BATCH_KEY_SHADER_MASK: u32 = !BATCH_KEY_BLENDED;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawFx {
    /// Packed per [`Self::pack`]; `0` = absent (component carries no fx).
    pub packed: u32,
}

impl DrawFx {
    #[inline]
    pub fn pack(color: [u8; 4]) -> Self {
        Self {
            packed: DRAW_FX_PRESENT
                | (u32::from(color[3]) << 22)
                | (u32::from(color[2] & 0x7F) << 15)
                | (u32::from(color[1] & 0x7F) << 8)
                | (u32::from(color[0] & 0x7F) << 1),
        }
    }

    /// Alpha in `0..=255` (`255` = opaque, `0` = invisible).
    #[inline]
    pub fn alpha(packed: u32) -> u32 {
        (packed >> 22) & 0xFF
    }

    #[inline]
    pub fn rgb(packed: u32) -> [u8; 3] {
        [
            (((packed >> 15) & 0x7F) * 2) as u8,
            (((packed >> 8) & 0x7F) * 2) as u8,
            (((packed >> 1) & 0x7F) * 2) as u8,
        ]
    }

    #[inline]
    pub fn is_present(packed: u32) -> bool {
        packed & DRAW_FX_PRESENT != 0
    }

    /// True when the slot must draw through the blended pipeline variant.
    #[inline]
    pub fn is_blended(packed: u32) -> bool {
        Self::is_present(packed) && Self::alpha(packed) < 255
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_roundtrip_preserves_alpha_zero() {
        let fx = DrawFx::pack([10, 20, 30, 0]);
        assert!(DrawFx::is_present(fx.packed));
        assert_eq!(DrawFx::alpha(fx.packed), 0);
        assert!(DrawFx::is_blended(fx.packed));
    }

    #[test]
    fn opaque_white_tint_is_present_not_blended() {
        let fx = DrawFx::pack([254, 254, 254, 255]);
        assert_eq!(DrawFx::alpha(fx.packed), 255);
        assert!(!DrawFx::is_blended(fx.packed));
        // 7-bit rgb: ±1 of the 8-bit value.
        assert!(DrawFx::rgb(fx.packed).iter().all(|&c| (252..=254).contains(&c)));
    }

    #[test]
    fn absent_word_matches_default() {
        assert_eq!(DrawFx::default().packed, 0);
        assert!(!DrawFx::is_present(0));
        assert!(!DrawFx::is_blended(0));
    }
}
