/// Client-local camera output for sampling in a material. Use instead of
/// `CameraTextureTarget`; material output is not linked in the UI or captured.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CameraMaterialTarget {
    /// Nonzero texture slot allocated through the renderer's camera texture API.
    pub slot: u32,
    /// Target width in pixels (1–2048).
    pub width: u32,
    /// Target height in pixels (1–2048).
    pub height: u32,
    /// Projection window center, in units of its half extents (right, up).
    pub shift: [f32; 2],
    /// Starts at 1 and changes when the camera output needs updating.
    pub revision: u32,
}
