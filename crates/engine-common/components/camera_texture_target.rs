//! `CameraTextureTarget` — client-LOCAL component on a camera entity: render
//! this camera into an offscreen texture for UI (`RenderTarget::Texture`),
//! e.g. the inventory wheel's 3D item preview. Never replicated (not in the
//! DPK1 layout registry — `engine_default_component_role` defaults unknown
//! names to `ServerOnly`), so the wire layout is untouched.
//!
//! Only-when-shown: no camera entity → no snapshot → no render pass.

/// Client-local camera → offscreen-texture target.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraTextureTarget {
    /// Stable handle in the renderer's camera-texture registry (game-chosen,
    /// non-zero, unique among live preview cameras).
    pub handle: u32,
    /// Preferred pixel size. The renderer currently renders at scene size
    /// (scene-sized depth ring / light tiles / HiZ make a smaller RT
    /// inconsistent); the size is kept for the UI side's intrinsic sizing.
    pub width: u32,
    pub height: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ABI boundary: repr(C), three u32s — the client writes it, the
    /// extractor reads it through the world; a layout change is a
    /// cross-crate break.
    #[test]
    fn layout_is_three_u32s() {
        assert_eq!(size_of::<CameraTextureTarget>(), 12);
        assert_eq!(align_of::<CameraTextureTarget>(), 4);
        let t = CameraTextureTarget {
            handle: 0x4000_0000,
            width: 256,
            height: 256,
        };
        assert_eq!(&t as *const _ as *const u32, &t.handle as *const u32);
    }
}
