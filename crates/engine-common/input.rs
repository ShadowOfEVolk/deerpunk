pub type VirtualKey = u16;

const KEYMAP_SIZE: usize = 32;

fn key_bit(vk: VirtualKey) -> (usize, u8) {
    let byte = (vk / 8) as usize;
    let bit = vk % 8;
    (byte.min(KEYMAP_SIZE - 1), 1 << bit)
}

/// USB HID: Keyboard Grave Accent and Tilde (`~` / `` ` ``).
pub const KEY_GRAVE: VirtualKey = 53;
pub const KEY_RETURN: VirtualKey = 40;
pub const KEY_BACKSPACE: VirtualKey = 42;
pub const KEY_ESCAPE: VirtualKey = 41;
/// USB HID: Tab, Delete, arrows, Home/End, PageUp/PageDown.
pub const KEY_TAB: VirtualKey = 43;
pub const KEY_DELETE: VirtualKey = 76;
pub const KEY_HOME: VirtualKey = 74;
pub const KEY_END: VirtualKey = 77;
pub const KEY_PAGE_UP: VirtualKey = 75;
pub const KEY_PAGE_DOWN: VirtualKey = 78;
pub const KEY_LEFT: VirtualKey = 80;
pub const KEY_RIGHT: VirtualKey = 79;
pub const KEY_UP: VirtualKey = 82;
pub const KEY_DOWN: VirtualKey = 81;
/// USB HID: left/right Ctrl and Shift (`is_down` polls both sides).
pub const KEY_LCTRL: VirtualKey = 224;
pub const KEY_RCTRL: VirtualKey = 228;
pub const KEY_LSHIFT: VirtualKey = 225;
pub const KEY_RSHIFT: VirtualKey = 229;
/// USB HID: the letter keys used as chord modifiers (Ctrl+L clears a view).
pub const KEY_L: VirtualKey = 15;

/// Bind / `is_down` tokens outside the USB HID keymap (Quake-style `MOUSE1`, …).
pub const VK_MOUSE1: VirtualKey = 0xF000;
pub const VK_MOUSE2: VirtualKey = 0xF001;
pub const VK_MOUSE3: VirtualKey = 0xF002;
pub const VK_MOUSE4: VirtualKey = 0xF003;
pub const VK_MOUSE5: VirtualKey = 0xF004;

/// SDL button index (0 = left) for a mouse virtual key, if any.
pub fn mouse_button_index(vk: VirtualKey) -> Option<u8> {
    match vk {
        VK_MOUSE1 => Some(0),
        VK_MOUSE2 => Some(1),
        VK_MOUSE3 => Some(2),
        VK_MOUSE4 => Some(3),
        VK_MOUSE5 => Some(4),
        _ => None,
    }
}

/// Device that produced the latest real input activity, for auto-switching
/// (e.g. HUD prompts / look source). Updated by the platform poll, never
/// derived from the bind table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum InputDevice {
    #[default]
    Keyboard,
    Mouse,
    Gamepad,
}

/// SDL `SDL_GameControllerAxis` order; the same order `set_joy_axis` expects.
pub const JOY_AXIS_COUNT: usize = 6;
pub const JOY_AXIS_LEFT_X: usize = 0;
pub const JOY_AXIS_LEFT_Y: usize = 1;
pub const JOY_AXIS_RIGHT_X: usize = 2;
pub const JOY_AXIS_RIGHT_Y: usize = 3;
pub const JOY_AXIS_TRIGGER_LEFT: usize = 4;
pub const JOY_AXIS_TRIGGER_RIGHT: usize = 5;

/// A trigger axis counts as a pressed button above this magnitude
/// (SDL reports triggers as 0..1, sticks as -1..1).
pub const JOY_TRIGGER_THRESHOLD: f32 = 0.5;

/// Bindable gamepad buttons. Bit order in [`Input`]'s mask follows this list
/// (LT/RT included as trigger-derived bits).
pub const VK_JOY_A: VirtualKey = 0xF100;
pub const VK_JOY_B: VirtualKey = 0xF101;
pub const VK_JOY_X: VirtualKey = 0xF102;
pub const VK_JOY_Y: VirtualKey = 0xF103;
pub const VK_JOY_BACK: VirtualKey = 0xF104;
pub const VK_JOY_START: VirtualKey = 0xF105;
pub const VK_JOY_L3: VirtualKey = 0xF106;
pub const VK_JOY_R3: VirtualKey = 0xF107;
pub const VK_JOY_LB: VirtualKey = 0xF108;
pub const VK_JOY_RB: VirtualKey = 0xF109;
pub const VK_JOY_UP: VirtualKey = 0xF10A;
pub const VK_JOY_DOWN: VirtualKey = 0xF10B;
pub const VK_JOY_LEFT: VirtualKey = 0xF10C;
pub const VK_JOY_RIGHT: VirtualKey = 0xF10D;
pub const VK_JOY_LT: VirtualKey = 0xF10E;
pub const VK_JOY_RT: VirtualKey = 0xF10F;

/// One bit per gamepad virtual key (16).
pub const JOY_BUTTON_COUNT: usize = 16;

/// Bit index for a gamepad virtual key, if it is one (`VK_JOY_A`..`VK_JOY_RT`).
pub fn joy_button_index(vk: VirtualKey) -> Option<u8> {
    let i = vk.checked_sub(VK_JOY_A)?;
    (i < JOY_BUTTON_COUNT as VirtualKey).then_some(i as u8)
}

const TEXT_RING_CAP: usize = 64;

pub struct Input {
    keymap: [u8; KEYMAP_SIZE],
    mouse_dx: f32,
    mouse_dy: f32,
    mouse_x: f32,
    mouse_y: f32,
    mouse_buttons: u8,
    mouse_buttons_prev: u8,
    /// Accumulated wheel this frame (positive = scroll up / away).
    mouse_wheel: f32,
    /// UTF-8 bytes from SDL TextInput (fixed ring, no heap).
    text_bytes: [u8; TEXT_RING_CAP],
    text_len: u8,
    /// SDL keycodes for RmlUi (`push_ui_key` / `drain_ui_keys`), same frame as poll.
    ui_keys: [(i32, bool); 16],
    ui_key_count: u8,
    /// Gamepad buttons, one bit per [`JOY_BUTTON_COUNT`] virtual key.
    joy_buttons: u16,
    /// Raw stick/trigger axes in [`JOY_AXIS_COUNT`] order (-1..1, triggers 0..1).
    joy_axes: [f32; JOY_AXIS_COUNT],
    /// Look channel resolved from `bindaxis look_*` bindings (raw value per frame).
    joy_look_yaw: f32,
    joy_look_pitch: f32,
    /// Device of the latest real activity.
    last_device: InputDevice,
}

impl Default for Input {
    fn default() -> Self {
        Self {
            keymap: [0u8; KEYMAP_SIZE],
            mouse_dx: 0.0,
            mouse_dy: 0.0,
            mouse_x: 0.0,
            mouse_y: 0.0,
            mouse_buttons: 0,
            mouse_buttons_prev: 0,
            mouse_wheel: 0.0,
            text_bytes: [0u8; TEXT_RING_CAP],
            text_len: 0,
            ui_keys: [(0, false); 16],
            ui_key_count: 0,
            joy_buttons: 0,
            joy_axes: [0.0; JOY_AXIS_COUNT],
            joy_look_yaw: 0.0,
            joy_look_pitch: 0.0,
            last_device: InputDevice::Keyboard,
        }
    }
}

impl Input {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_key(&mut self, vk: VirtualKey, down: bool) {
        let (byte, bit) = key_bit(vk);
        if byte < KEYMAP_SIZE {
            if down {
                self.keymap[byte] |= bit;
            } else {
                self.keymap[byte] &= !bit;
            }
        }
    }

    pub fn is_down(&self, vk: VirtualKey) -> bool {
        if let Some(btn) = mouse_button_index(vk) {
            let bit = 1u8 << btn;
            return self.mouse_buttons & bit != 0;
        }
        // Gamepad keys live above the HID keymap and share one byte with it,
        // so they must be resolved here, not through `key_bit`.
        if let Some(btn) = joy_button_index(vk) {
            return self.joy_buttons & (1u16 << btn) != 0;
        }
        let (byte, bit) = key_bit(vk);
        byte < KEYMAP_SIZE && self.keymap[byte] & bit != 0
    }

    pub fn is_pressed(&self, vk: VirtualKey) -> bool {
        self.is_down(vk)
    }

    pub fn is_up(&self, vk: VirtualKey) -> bool {
        !self.is_down(vk)
    }

    pub fn add_mouse_delta(&mut self, dx: f32, dy: f32) {
        self.mouse_dx += dx;
        self.mouse_dy += dy;
    }

    pub fn set_mouse_position(&mut self, x: f32, y: f32) {
        self.mouse_x = x;
        self.mouse_y = y;
    }

    pub fn mouse_position(&self) -> (f32, f32) {
        (self.mouse_x, self.mouse_y)
    }

    pub fn set_mouse_buttons(&mut self, buttons: u8) {
        self.mouse_buttons = buttons;
    }

    /// Call once per frame after polling events (before consuming pressed/released).
    pub fn end_frame_input(&mut self) {
        self.mouse_buttons_prev = self.mouse_buttons;
    }

    pub fn mouse_button_pressed(&self, button: u8) -> bool {
        let bit = 1u8 << button;
        self.mouse_buttons & bit != 0 && self.mouse_buttons_prev & bit == 0
    }

    pub fn mouse_button_released(&self, button: u8) -> bool {
        let bit = 1u8 << button;
        self.mouse_buttons & bit == 0 && self.mouse_buttons_prev & bit != 0
    }

    pub fn mouse_dx(&self) -> f32 {
        self.mouse_dx
    }

    pub fn mouse_dy(&self) -> f32 {
        self.mouse_dy
    }

    pub fn reset_mouse_delta(&mut self) {
        self.mouse_dx = 0.0;
        self.mouse_dy = 0.0;
    }

    pub fn add_mouse_wheel(&mut self, delta: f32) {
        self.mouse_wheel += delta;
    }

    /// Take and clear accumulated wheel for this frame.
    pub fn take_mouse_wheel(&mut self) -> f32 {
        let w = self.mouse_wheel;
        self.mouse_wheel = 0.0;
        w
    }

    pub fn mouse_buttons(&self) -> u8 {
        self.mouse_buttons
    }

    pub fn mouse_left(&self) -> bool {
        self.mouse_buttons & 1 != 0
    }

    pub fn mouse_right(&self) -> bool {
        self.mouse_buttons & 2 != 0
    }

    /// Feed one gamepad button bit (`0..JOY_BUTTON_COUNT`, see [`joy_button_index`]).
    pub fn set_joy_button(&mut self, index: u8, down: bool) {
        if index as usize >= JOY_BUTTON_COUNT {
            return;
        }
        let bit = 1u16 << index;
        if down {
            self.joy_buttons |= bit;
        } else {
            self.joy_buttons &= !bit;
        }
    }

    /// Feed one gamepad axis in [`JOY_AXIS_COUNT`] order. Trigger axes also
    /// drive their LT/RT button bits across [`JOY_TRIGGER_THRESHOLD`].
    pub fn set_joy_axis(&mut self, index: u8, value: f32) {
        if (index as usize) >= JOY_AXIS_COUNT {
            return;
        }
        self.joy_axes[index as usize] = value;
        let trigger_vk = match index as usize {
            JOY_AXIS_TRIGGER_LEFT => Some(VK_JOY_LT),
            JOY_AXIS_TRIGGER_RIGHT => Some(VK_JOY_RT),
            _ => None,
        };
        if let Some(vk) = trigger_vk {
            let pressed = value > JOY_TRIGGER_THRESHOLD;
            self.set_joy_button(
                joy_button_index(vk).expect("trigger vk is a joy key"),
                pressed,
            );
        }
    }

    pub fn joy_axis(&self, index: u8) -> f32 {
        self.joy_axes.get(index as usize).copied().unwrap_or(0.0)
    }

    /// Store the resolved `bindaxis look_*` channel: a raw stick value per
    /// frame, scaled by the binding sign. The game applies deadzone + curve.
    pub fn set_joy_look(&mut self, yaw: f32, pitch: f32) {
        self.joy_look_yaw = yaw;
        self.joy_look_pitch = pitch;
    }

    pub fn joy_look_yaw(&self) -> f32 {
        self.joy_look_yaw
    }

    pub fn joy_look_pitch(&self) -> f32 {
        self.joy_look_pitch
    }

    /// Drop all gamepad state (disabled by `in_joystick 0`, or unplugged).
    pub fn clear_joy(&mut self) {
        self.joy_buttons = 0;
        self.joy_axes = [0.0; JOY_AXIS_COUNT];
        self.joy_look_yaw = 0.0;
        self.joy_look_pitch = 0.0;
    }

    pub fn mark_device(&mut self, device: InputDevice) {
        self.last_device = device;
    }

    pub fn last_device(&self) -> InputDevice {
        self.last_device
    }

    pub fn reset(&mut self) {
        self.keymap = [0u8; KEYMAP_SIZE];
        self.mouse_dx = 0.0;
        self.mouse_dy = 0.0;
        self.mouse_x = 0.0;
        self.mouse_y = 0.0;
        self.mouse_buttons = 0;
        self.mouse_buttons_prev = 0;
        self.mouse_wheel = 0.0;
        self.text_len = 0;
        self.ui_key_count = 0;
        self.clear_joy();
    }

    pub fn push_ui_key(&mut self, sdl_keycode: i32, down: bool) {
        let n = self.ui_key_count as usize;
        if n >= self.ui_keys.len() {
            return;
        }
        self.ui_keys[n] = (sdl_keycode, down);
        self.ui_key_count += 1;
    }

    pub fn drain_ui_keys(&mut self) -> impl Iterator<Item = (i32, bool)> + '_ {
        let n = self.ui_key_count as usize;
        self.ui_key_count = 0;
        self.ui_keys[..n].iter().copied()
    }

    /// Drop keyboard state (e.g. while in-game console has focus).
    pub fn clear_keys(&mut self) {
        self.keymap = [0u8; KEYMAP_SIZE];
        self.ui_key_count = 0;
    }

    pub fn push_text(&mut self, text: &str) {
        for &b in text.as_bytes() {
            if (self.text_len as usize) >= TEXT_RING_CAP {
                break;
            }
            self.text_bytes[self.text_len as usize] = b;
            self.text_len += 1;
        }
    }

    /// Drain UTF-8 text queued this frame into `dst`; returns bytes written.
    pub fn take_text(&mut self, dst: &mut [u8]) -> usize {
        let n = (self.text_len as usize).min(dst.len());
        dst[..n].copy_from_slice(&self.text_bytes[..n]);
        self.text_len = 0;
        n
    }
}
