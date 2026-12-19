use crate::Resolver;

fn resolve(r: Resolver, name: &str) -> *const () {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        panic!("[engine-api] unresolved method: {}", name);
    }
    ptr
}

// USB HID Scancode constants (cross-platform, layout-independent)
pub const KEY_A: u16 = 4;
pub const KEY_D: u16 = 7;
pub const KEY_E: u16 = 8;
pub const KEY_S: u16 = 22;
pub const KEY_W: u16 = 26;
pub const KEY_SPACE: u16 = 44;
pub const KEY_TAB: u16 = 43;
pub const KEY_ESCAPE: u16 = 41;
pub const KEY_RIGHT: u16 = 79;
pub const KEY_LEFT: u16 = 80;
pub const KEY_DOWN: u16 = 81;
pub const KEY_UP: u16 = 82;
pub const KEY_F1: u16 = 58;
pub const KEY_F2: u16 = 59;
pub const KEY_F3: u16 = 60;
pub const KEY_F4: u16 = 61;
pub const KEY_LCTRL: u16 = 224;
pub const KEY_LSHIFT: u16 = 225;

type PrimaryBindFn =
    extern "C" fn(*mut u8, *const std::ffi::c_void, usize, i32, *mut u8, usize) -> usize;

pub struct InputApi {
    ctx: *mut u8,
    window_focused_fn: extern "C" fn(*mut u8) -> bool,
    is_key_down_fn: extern "C" fn(*mut u8, u32) -> bool,
    mouse_dx_fn: extern "C" fn(*mut u8) -> f32,
    mouse_dy_fn: extern "C" fn(*mut u8) -> f32,
    take_mouse_wheel_fn: extern "C" fn(*mut u8) -> f32,
    set_relative_mouse_fn: extern "C" fn(*mut u8, i32) -> i32,
    joy_look_yaw_fn: extern "C" fn(*mut u8) -> f32,
    joy_look_pitch_fn: extern "C" fn(*mut u8) -> f32,
    last_device_fn: extern "C" fn(*mut u8) -> i32,
    primary_bind_fn: PrimaryBindFn,
}

unsafe impl Send for InputApi {}
unsafe impl Sync for InputApi {}

impl InputApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            // SAFETY: The host and server facade both bind (ctx) -> bool.
            window_focused_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:input:window_focused"))
            },
            is_key_down_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:input:is_key_down")) },
            mouse_dx_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:input:mouse_dx")) },
            mouse_dy_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:input:mouse_dy")) },
            take_mouse_wheel_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:input:take_mouse_wheel"))
            },
            set_relative_mouse_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:input:set_relative_mouse"))
            },
            joy_look_yaw_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:input:joy_look_yaw")) },
            joy_look_pitch_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:input:joy_look_pitch"))
            },
            last_device_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:input:last_device")) },
            primary_bind_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:input:primary_bind")) },
        }
    }

    /// Whether the game window has input focus. Always false on the server.
    pub fn window_focused(&self) -> bool {
        (self.window_focused_fn)(self.ctx)
    }

    pub fn is_key_down(&self, key: u32) -> bool {
        (self.is_key_down_fn)(self.ctx, key)
    }

    pub fn mouse_dx(&self) -> f32 {
        (self.mouse_dx_fn)(self.ctx)
    }

    pub fn mouse_dy(&self) -> f32 {
        (self.mouse_dy_fn)(self.ctx)
    }

    /// Scroll accumulated this frame (positive = up). Clears the accumulator.
    pub fn take_mouse_wheel(&self) -> f32 {
        (self.take_mouse_wheel_fn)(self.ctx)
    }

    pub fn set_relative_mouse(&self, on: bool) {
        (self.set_relative_mouse_fn)(self.ctx, if on { 1 } else { 0 });
    }

    /// `bindaxis look_yaw` value for this frame: raw right-stick deflection
    /// times the binding sign. The game applies deadzone, curve and sensitivity
    /// (multiply by `dt` itself where it wants a per-second rate).
    pub fn joy_look_yaw(&self) -> f32 {
        (self.joy_look_yaw_fn)(self.ctx)
    }

    /// `bindaxis look_pitch` value for this frame; see [`Self::joy_look_yaw`].
    pub fn joy_look_pitch(&self) -> f32 {
        (self.joy_look_pitch_fn)(self.ctx)
    }

    /// Device of the latest real input activity: 0=keyboard, 1=mouse, 2=gamepad.
    pub fn last_device(&self) -> i32 {
        (self.last_device_fn)(self.ctx)
    }

    /// Get the command's binding for the last active device (keyboard/mouse or gamepad).
    /// Returns `None` when unbound on that device or running on the server.
    pub fn primary_bind(&self, command: &str) -> Option<String> {
        let query = self.primary_bind_fn;
        // Engine key names are short (for example `backspace` and `joy_right`).
        let mut out = [0u8; 16];
        let len = query(
            self.ctx,
            command.as_ptr().cast(),
            command.len(),
            i32::from(self.last_device() == 2),
            out.as_mut_ptr(),
            out.len(),
        );
        if len == 0 {
            return None;
        }
        std::str::from_utf8(out.get(..len)?).ok().map(str::to_owned)
    }
}

/// Which haptic motors the open gamepad exposes ([`HapticApi::supported`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HapticSupport {
    /// Low/high-frequency body motors.
    pub body: bool,
    /// Left/right trigger motors.
    pub triggers: bool,
}

/// Longest accepted rumble `duration_ms` (SDL's duration field, milliseconds).
pub const MAX_RUMBLE_MS: u32 = 10_000;

/// Gamepad haptic API (`v1:input:haptic_*`). All calls no-op when no pad is
/// open; a headless or dedicated host reports no support.
pub struct HapticApi {
    ctx: *mut u8,
    support_fn: extern "C" fn(*mut u8) -> u32,
    rumble_fn: extern "C" fn(*mut u8, f32, f32, f32, f32, u32) -> i32,
    stop_fn: extern "C" fn(*mut u8) -> i32,
}

unsafe impl Send for HapticApi {}
unsafe impl Sync for HapticApi {}

impl HapticApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            support_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:input:haptic_support")) },
            rumble_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:input:rumble")) },
            stop_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:input:rumble_stop")) },
        }
    }

    /// Motors the open pad exposes; all-false when no pad is open.
    pub fn supported(&self) -> HapticSupport {
        let bits = (self.support_fn)(self.ctx);
        HapticSupport {
            body: bits & 1 != 0,
            triggers: bits & 2 != 0,
        }
    }

    /// Drive the open pad's motors. Each strength is 0..1 (clamped; 0 leaves
    /// that motor idle). `duration_ms` must not exceed [`MAX_RUMBLE_MS`].
    pub fn rumble(
        &self,
        low: f32,
        high: f32,
        left_trigger: f32,
        right_trigger: f32,
        duration_ms: u32,
    ) -> Result<(), String> {
        if duration_ms > MAX_RUMBLE_MS {
            return Err(format!(
                "rumble duration {duration_ms}ms exceeds {MAX_RUMBLE_MS}ms"
            ));
        }
        let rc = (self.rumble_fn)(
            self.ctx,
            low,
            high,
            left_trigger,
            right_trigger,
            duration_ms,
        );
        if rc == 0 {
            Ok(())
        } else {
            Err("rumble failed".to_string())
        }
    }

    /// Stop all motors immediately.
    pub fn stop(&self) {
        let _ = (self.stop_fn)(self.ctx);
    }
}
