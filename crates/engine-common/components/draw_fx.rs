//! `DrawFx` — per-entity draw override: packed RGBA tint/alpha the shaders
//! multiply over the lit output (gamelib sets/clears; e.g. GoldSrc-style
//! `rendermode`/`renderamt`/`rendercolor` parity).
//!
//! Packing (one word, mirrored into the scene slot's spare word):
//! - bit 31: present — the engine only applies the word when this bit is set,
//!   so a valid `alpha = 0` (fully invisible) is expressible.
//! - bit 30: force additive blending.
//! - bits 22..29: alpha (8-bit, legacy `renderamt` range).
//! - bits 15..21 / 8..14 / 1..7: red / green / blue (7-bit each).
//! - bit 0: force the blended stream, even with `alpha = 255`.
//!
//! Authored additive shaders keep their material blend state. The additive
//! override also lets ordinary straight-alpha shaders draw additively.

/// Bit 31 of [`DrawFx::packed`]: the value is present and must be applied.
pub const DRAW_FX_PRESENT: u32 = 1 << 31;
/// Bit 31 of a scene batch key: the slot draws with alpha blending forced
/// (its shader may be opaque). Engine-internal, mirrors `DRAW_FX_PRESENT`.
pub const BATCH_KEY_BLENDED: u32 = 1 << 31;
/// Bit 30 of a scene batch key: force additive blending.
pub const BATCH_KEY_ADDITIVE: u32 = 1 << 30;
/// Mask for the shader id part of a batch key.
pub const BATCH_KEY_SHADER_MASK: u32 = !(BATCH_KEY_BLENDED | BATCH_KEY_ADDITIVE);

const DRAW_FX_ADDITIVE: u32 = 1 << 30;
const DRAW_FX_FORCE_BLEND: u32 = 1;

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

    /// Route the packed tint through the blended stream at any opacity.
    #[inline]
    pub fn with_blend(mut self) -> Self {
        self.packed |= DRAW_FX_FORCE_BLEND;
        self
    }

    /// Draw the packed tint additively at any opacity.
    #[inline]
    pub fn with_additive(mut self) -> Self {
        self.packed |= DRAW_FX_ADDITIVE;
        self
    }

    /// True when the slot must draw through a blended pipeline variant.
    #[inline]
    pub fn is_blended(packed: u32) -> bool {
        Self::is_present(packed)
            && (Self::alpha(packed) < 255 || packed & (DRAW_FX_FORCE_BLEND | DRAW_FX_ADDITIVE) != 0)
    }

    /// Pipeline bits to OR into the shader ID when grouping scene draws.
    #[inline]
    pub fn batch_flags(packed: u32) -> u32 {
        if !Self::is_blended(packed) {
            return 0;
        }
        BATCH_KEY_BLENDED
            | if packed & DRAW_FX_ADDITIVE != 0 {
                BATCH_KEY_ADDITIVE
            } else {
                0
            }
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
        assert!(DrawFx::rgb(fx.packed)
            .iter()
            .all(|&c| (252..=254).contains(&c)));
    }

    #[test]
    fn absent_word_matches_default() {
        assert_eq!(DrawFx::default().packed, 0);
        assert!(!DrawFx::is_present(0));
        assert!(!DrawFx::is_blended(0));
    }
}
