//! `CameraController` — mouse-look control of a camera entity (generic
//! engine feature; the gamelib only toggles `enabled` and reads the angles).
//!
//! The client `sync_camera_controllers` step (runs before the gamelib frame,
//! so a usercmd built in the same frame sees the fresh angles) consumes the
//! mouse deltas of every *enabled* controller, accumulates yaw/pitch
//! (clamped), applies look smoothing and writes the rotations:
//! - `yaw_on_parent = 0`: the camera transform gets the full
//!   `Rz(-yaw)·Rx(pitch)` (free look: fly cameras, spectating).
//! - `yaw_on_parent = 1`: FPS body — the parent entity gets the yaw
//!   (`Rz(-yaw)`, the pawn body), the camera keeps only pitch locally.
//!
//! Angle convention = the engine's own camera convention (Z-up, view
//! forward `Rz(-yaw)·Rx(pitch) · +Y`), identical to the pmove
//! `basis_view(yaw, pitch)` and the freecam.

/// Максимальный запас для сглаживания цели — поля компонента только для
/// чтения из гамелибы; внутренние цели система держит у себя.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraController {
    /// Текущий (сглаженный) yaw, радианы; читается гамелибой для usercmd.
    pub yaw: f32,
    /// Текущий (сглаженный) pitch, радианы.
    pub pitch: f32,
    /// Радиан на единицу дельты мыши.
    pub sensitivity: f32,
    /// Ограничения pitch, радианы (`pitch_min <= pitch <= pitch_max`).
    pub pitch_min: f32,
    pub pitch_max: f32,
    /// Постоянная сглаживания, секунды; `0` — мгновенно.
    pub smoothing: f32,
    /// Потреблять мышь и применять вращение (гамелиба гейтит по меню/режиму).
    pub enabled: u32,
    /// FPS-режим: yaw уходит в родителя (тело), на камере остаётся pitch.
    pub yaw_on_parent: u32,
}

impl Default for CameraController {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            sensitivity: 0.003,
            pitch_min: -std::f32::consts::FRAC_PI_2 + 0.01,
            pitch_max: std::f32::consts::FRAC_PI_2 - 0.01,
            smoothing: 0.0,
            enabled: 1,
            yaw_on_parent: 0,
        }
    }
}

impl CameraController {
    pub fn with_sensitivity(mut self, sensitivity: f32) -> Self {
        self.sensitivity = sensitivity;
        self
    }

    pub fn with_pitch_limits(mut self, min: f32, max: f32) -> Self {
        self.pitch_min = min;
        self.pitch_max = max;
        self
    }

    pub fn with_smoothing(mut self, seconds: f32) -> Self {
        self.smoothing = seconds;
        self
    }

    pub fn with_yaw_on_parent(mut self, on: bool) -> Self {
        self.yaw_on_parent = on as u32;
        self
    }

    pub fn with_enabled(mut self, on: bool) -> Self {
        self.enabled = on as u32;
        self
    }
}
