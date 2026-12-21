use std::path::Path;

use deerpunk_engine_common::input::{self, Input, InputDevice, VirtualKey};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use sdl2::controller::{Axis, Button, GameController};
use sdl2::event::Event;
use sdl2::keyboard::{Mod, Scancode};
use sdl2::pixels::PixelFormatEnum;
use sdl2::surface::Surface;
use sdl2::video::Window;
use sdl2::GameControllerSubsystem;

pub struct SendableWindowHandle {
    raw_window: RawWindowHandle,
    raw_display: Option<RawDisplayHandle>,
}

unsafe impl Send for SendableWindowHandle {}
unsafe impl Sync for SendableWindowHandle {}

impl HasWindowHandle for SendableWindowHandle {
    fn window_handle(
        &self,
    ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
        Ok(unsafe { raw_window_handle::WindowHandle::borrow_raw(self.raw_window) })
    }
}

impl HasDisplayHandle for SendableWindowHandle {
    fn display_handle(
        &self,
    ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
        match self.raw_display {
            Some(d) => Ok(unsafe { raw_window_handle::DisplayHandle::borrow_raw(d) }),
            None => Err(raw_window_handle::HandleError::Unavailable),
        }
    }
}

/// Ordered SDL input for the focused line editor. Keymap snapshots lose
/// repeats, same-frame taps and modifiers released before the next draw.
pub(crate) enum EditEvent {
    Key(Scancode, Mod),
    Text(String),
    Press {
        x: f32,
        y: f32,
        clicks: u8,
        extend: bool,
    },
    Drag(f32),
    Release,
}

pub struct App {
    window: Window,
    /// The active pad. Declared before `_sdl` so it closes while SDL is alive.
    gamepad: Option<GameController>,
    /// `None` when SDL's controller subsystem failed to init (warning logged).
    game_controller: Option<GameControllerSubsystem>,
    _sdl: sdl2::Sdl,
    video: sdl2::VideoSubsystem,
    event_pump: sdl2::EventPump,
    joystick_enabled: bool,
    /// SDL-reported motor support of the open pad (see [`HAPTIC_BODY`]).
    haptic_caps: u8,
    text_input_active: bool,
    pending_resize: Option<(u32, u32)>,
    /// A `FocusLost` window event arrived since the last poll; voice capture
    /// must stop when the window loses focus.
    pending_focus_lost: bool,
    /// Current focus state (SDL keeps `FocusGained`/`FocusLost` in pairs).
    window_focused: bool,
    /// Engine-level relative-capture request. SDL2's cocoa backend turns
    /// relative mode off when the window loses key status and back on when it
    /// regains it, moving the cursor to the nearest point in the window — so
    /// the engine re-warps it to the center on focus regain and resize.
    mouse_captured: bool,
    /// Warp the hidden cursor back to the window center on the next poll.
    recenter_mouse: bool,
}

/// `App::haptic_caps` bit: the pad has low/high-frequency body motors.
const HAPTIC_BODY: u8 = 1 << 0;
/// `App::haptic_caps` bit: the pad has left/right trigger motors.
const HAPTIC_TRIGGERS: u8 = 1 << 1;

/// Normalized 0..1 motor strength → SDL's 0..=0xFFFF range.
fn motor_u16(strength: f32) -> u16 {
    (strength.clamp(0.0, 1.0) * u16::MAX as f32) as u16
}

/// Query a pad's motor support and log it (one INFO line per pad open).
fn pad_haptic_caps(pad: &GameController) -> u8 {
    let caps = (pad.has_rumble() as u8) * HAPTIC_BODY
        | (pad.has_rumble_triggers() as u8) * HAPTIC_TRIGGERS;
    log::info!(
        "[app] gamepad haptics: body={} triggers={}",
        caps & HAPTIC_BODY != 0,
        caps & HAPTIC_TRIGGERS != 0
    );
    caps
}

/// Zero a pad's motors; SDL errors are ignored because the pad is going away.
fn stop_pad_rumble(pad: &mut GameController) {
    let _ = pad.set_rumble(0, 0, 0);
    let _ = pad.set_rumble_triggers(0, 0, 0);
}

/// Gamepad buttons fed into [`Input`] every poll, in `joy_button_index` bit order.
const PAD_BUTTONS: [(Button, VirtualKey); 14] = [
    (Button::A, input::VK_JOY_A),
    (Button::B, input::VK_JOY_B),
    (Button::X, input::VK_JOY_X),
    (Button::Y, input::VK_JOY_Y),
    (Button::Back, input::VK_JOY_BACK),
    (Button::Start, input::VK_JOY_START),
    (Button::LeftStick, input::VK_JOY_L3),
    (Button::RightStick, input::VK_JOY_R3),
    (Button::LeftShoulder, input::VK_JOY_LB),
    (Button::RightShoulder, input::VK_JOY_RB),
    (Button::DPadUp, input::VK_JOY_UP),
    (Button::DPadDown, input::VK_JOY_DOWN),
    (Button::DPadLeft, input::VK_JOY_LEFT),
    (Button::DPadRight, input::VK_JOY_RIGHT),
];

/// SDL controller axes → `Input` axis index (LX, LY, RX, RY, LT, RT).
const PAD_AXES: [(Axis, u8); 6] = [
    (Axis::LeftX, input::JOY_AXIS_LEFT_X as u8),
    (Axis::LeftY, input::JOY_AXIS_LEFT_Y as u8),
    (Axis::RightX, input::JOY_AXIS_RIGHT_X as u8),
    (Axis::RightY, input::JOY_AXIS_RIGHT_Y as u8),
    (Axis::TriggerLeft, input::JOY_AXIS_TRIGGER_LEFT as u8),
    (Axis::TriggerRight, input::JOY_AXIS_TRIGGER_RIGHT as u8),
];

/// Open a specific SDL joystick index as a game controller, if it is one.
fn open_controller(subsystem: &GameControllerSubsystem, index: u32) -> Option<GameController> {
    if !subsystem.is_game_controller(index) {
        return None;
    }
    match subsystem.open(index) {
        Ok(pad) => Some(pad),
        Err(e) => {
            log::warn!("[app] gamepad open({index}) failed: {e}");
            None
        }
    }
}

/// Headless capture helper: `DEERPUNK_WINDOW_SIZE=<points>x<points>` overrides
/// the initial window size so offscreen captures can pick the drawable
/// resolution (physical surface = points × display scale, e.g. 640x360 →
/// 1280x720 at 2x). Logged, not silent, when the value does not parse.
fn headless_window_size(default_w: u32, default_h: u32) -> (u32, u32) {
    let Some(spec) = std::env::var_os("DEERPUNK_WINDOW_SIZE") else {
        return (default_w, default_h);
    };
    let spec = spec.to_string_lossy();
    let parsed = spec
        .split_once(['x', 'X'])
        .and_then(|(w, h)| Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?)));
    match parsed {
        Some((w, h)) if w > 0 && h > 0 => (w, h),
        _ => {
            log::warn!("[app] DEERPUNK_WINDOW_SIZE: expected <points>x<points>, got {spec:?}");
            (default_w, default_h)
        }
    }
}

impl App {
    pub fn new(title: &str, width: u32, height: u32) -> Self {
        let sdl = sdl2::init().expect("SDL2 init failed");
        let video = sdl.video().expect("SDL2 video init failed");
        let event_pump = sdl.event_pump().expect("SDL2 event pump failed");

        let _mouse = sdl.mouse();
        // mouse.enable_relative_mouse_mode(true);

        let game_controller = match sdl.game_controller() {
            Ok(sub) => Some(sub),
            Err(e) => {
                log::warn!("[app] SDL game controller subsystem unavailable: {e}");
                None
            }
        };

        // macOS + wgpu/Metal: need SDL_WINDOW_METAL + SDL_Metal_CreateView (see WindowBuilder::metal_view).
        // If `SDL_Metal_CreateView` returns NULL (e.g. Homebrew `sdl2-compat` shim), raw_window_handle panics.
        // `--headless` (`DEERPUNK_HEADLESS=1`): hidden window — the surface
        // stays valid, frames render offscreen via the inspector's
        // `frame.step` (the swapchain is never acquired or presented).
        let headless = std::env::var_os("DEERPUNK_HEADLESS").is_some();
        let (width, height) = if headless {
            headless_window_size(width, height)
        } else {
            (width, height)
        };
        let mut wb = video.window(title, width, height);
        if headless {
            wb.hidden();
        }
        wb.resizable();
        wb.allow_highdpi();
        #[cfg(target_os = "macos")]
        {
            use sdl2::sys::SDL_WindowFlags;
            wb.set_window_flags(wb.window_flags() | SDL_WindowFlags::SDL_WINDOW_METAL as u32);
            wb.metal_view();
        }
        let window = wb.build().expect("Failed to create SDL2 window");

        // let _ = window.set_mouse_grab(true);

        let mut app = Self {
            window,
            gamepad: None,
            game_controller,
            _sdl: sdl,
            video,
            event_pump,
            joystick_enabled: true,
            haptic_caps: 0,
            text_input_active: false,
            pending_resize: None,
            pending_focus_lost: false,
            window_focused: true,
            mouse_captured: false,
            recenter_mouse: false,
        };
        app.try_open_first();
        app
    }

    /// `in_joystick`: open the first pad when enabled, close the active one when not.
    pub fn set_joystick_enabled(&mut self, on: bool) {
        if on == self.joystick_enabled {
            return;
        }
        self.joystick_enabled = on;
        if on {
            self.try_open_first();
        } else {
            self.stop_rumble();
            self.haptic_caps = 0;
            self.gamepad = None;
        }
    }

    /// Motor support of the open pad (bit 0 body, bit 1 triggers); 0 = no pad.
    pub fn haptic_caps(&self) -> u8 {
        self.haptic_caps
    }

    /// Drive the open pad's motors. Strengths are 0..1 (0 leaves a motor idle);
    /// motors the pad does not expose are skipped. No-op when no pad is open.
    pub fn rumble(
        &mut self,
        low: f32,
        high: f32,
        left_trigger: f32,
        right_trigger: f32,
        duration_ms: u32,
    ) -> Result<(), String> {
        let Some(pad) = self.gamepad.as_mut() else {
            return Ok(());
        };
        if (low > 0.0 || high > 0.0) && self.haptic_caps & HAPTIC_BODY != 0 {
            pad.set_rumble(motor_u16(low), motor_u16(high), duration_ms)
                .map_err(|e| format!("body rumble: {e}"))?;
        }
        if (left_trigger > 0.0 || right_trigger > 0.0) && self.haptic_caps & HAPTIC_TRIGGERS != 0 {
            pad.set_rumble_triggers(
                motor_u16(left_trigger),
                motor_u16(right_trigger),
                duration_ms,
            )
            .map_err(|e| format!("trigger rumble: {e}"))?;
        }
        Ok(())
    }

    /// Zero every motor immediately (disconnect, `in_joystick 0`, shutdown).
    /// SDL errors are ignored: the pad is going away anyway.
    pub fn stop_rumble(&mut self) {
        let Some(pad) = self.gamepad.as_mut() else {
            return;
        };
        stop_pad_rumble(pad);
    }

    /// Open the first connected SDL game controller. Only called when no pad is
    /// active, so the first pad wins and later hotplugs are ignored.
    fn try_open_first(&mut self) {
        if self.gamepad.is_some() || !self.joystick_enabled {
            return;
        }
        let mut opened = None;
        if let Some(subsystem) = self.game_controller.as_ref() {
            let count = subsystem.num_joysticks().unwrap_or(0);
            for index in 0..count {
                if let Some(pad) = open_controller(subsystem, index) {
                    log::info!("[app] gamepad opened: {}", pad.name());
                    opened = Some(pad);
                    break;
                }
            }
        }
        if let Some(pad) = opened {
            self.haptic_caps = pad_haptic_caps(&pad);
            self.gamepad = Some(pad);
        }
    }

    /// Push every button/axis of the active pad into `input`; a disabled
    /// (`in_joystick 0`) or absent pad clears the gamepad state instead.
    fn pump_gamepad(&self, input: &mut Input) {
        if !self.joystick_enabled {
            input.clear_joy();
            return;
        }
        let Some(pad) = self.gamepad.as_ref() else {
            input.clear_joy();
            return;
        };
        let mut active = false;
        for (button, vk) in PAD_BUTTONS {
            let down = pad.button(button);
            active |= down;
            if let Some(bit) = input::joy_button_index(vk) {
                input.set_joy_button(bit, down);
            }
        }
        for (axis, index) in PAD_AXES {
            let value = (pad.axis(axis) as f32 / i16::MAX as f32).clamp(-1.0, 1.0);
            active |= value.abs() > 0.5;
            input.set_joy_axis(index, value);
        }
        if active {
            input.mark_device(InputDevice::Gamepad);
        }
    }

    /// Последний `WindowEvent::Resized` с прошлого опроса.
    pub fn take_pending_resize(&mut self) -> Option<(u32, u32)> {
        self.pending_resize.take()
    }

    /// Consumes the focus-lost flag (voice capture stop trigger).
    pub fn take_pending_focus_lost(&mut self) -> bool {
        std::mem::take(&mut self.pending_focus_lost)
    }

    /// Current window focus (voice capture must not (re)open while `false`).
    pub fn window_focused(&self) -> bool {
        self.window_focused
    }

    pub fn set_text_input_active(&mut self, active: bool) {
        if active == self.text_input_active {
            return;
        }
        self.text_input_active = active;
        if active {
            self.video.text_input().start();
        } else {
            self.video.text_input().stop();
        }
    }

    pub fn set_clipboard_text(&self, text: &str) -> bool {
        if let Err(e) = self.video.clipboard().set_clipboard_text(text) {
            log::warn!(target: "ui", "Cannot write clipboard: {e}");
            return false;
        }
        true
    }

    pub fn clipboard_text(&self) -> Option<String> {
        self.video.clipboard().clipboard_text().ok()
    }

    /// Capture mouse for mlook (relative deltas, cursor hidden).
    pub fn set_relative_mouse(&mut self, on: bool) {
        let mouse = self._sdl.mouse();
        mouse.set_relative_mouse_mode(on);
        self.window.set_mouse_grab(on);
        mouse.show_cursor(!on);
        self.mouse_captured = on;
        self.recenter_mouse = on;
    }

    /// Warp the (hidden) cursor to the window center. Only called while
    /// relative capture is active: SDL's cocoa warp generates no synthetic
    /// motion event and does not re-associate the pointer in relative mode,
    /// so aiming deltas stay raw.
    fn recenter_mouse(&mut self) {
        self.recenter_mouse = false;
        if self.window_focused && !self.is_hidden() {
            let (w, h) = self.window.size();
            self._sdl
                .mouse()
                .warp_mouse_in_window(&self.window, (w / 2) as i32, (h / 2) as i32);
        }
    }

    pub(crate) fn poll_events(
        &mut self,
        input: &mut Input,
        mut edit: Option<&mut Vec<EditEvent>>,
    ) -> bool {
        for event in self.event_pump.poll_iter() {
            match event {
                Event::Quit { .. } => return false,
                Event::Window { win_event, .. } => match win_event {
                    sdl2::event::WindowEvent::Close => return false,
                    sdl2::event::WindowEvent::Resized(_, _)
                    | sdl2::event::WindowEvent::SizeChanged(_, _) => {
                        let (w, h) = self.window.drawable_size();
                        self.pending_resize = Some((w.max(1), h.max(1)));
                        if self.mouse_captured {
                            self.recenter_mouse = true;
                        }
                    }
                    sdl2::event::WindowEvent::FocusLost => {
                        self.pending_focus_lost = true;
                        if let Some(events) = edit.as_deref_mut() {
                            events.push(EditEvent::Release);
                        }
                        self.window_focused = false;
                    }
                    sdl2::event::WindowEvent::FocusGained => {
                        self.window_focused = true;
                        if self.mouse_captured {
                            self.recenter_mouse = true;
                        }
                    }
                    _ => {}
                },
                Event::KeyDown {
                    scancode: Some(scancode),
                    keymod,
                    repeat,
                    ..
                } => {
                    if let Some(events) = edit.as_deref_mut() {
                        if !repeat
                            || matches!(
                                scancode,
                                Scancode::Left
                                    | Scancode::Right
                                    | Scancode::Up
                                    | Scancode::Down
                                    | Scancode::Backspace
                                    | Scancode::Delete
                                    | Scancode::Tab
                                    | Scancode::PageUp
                                    | Scancode::PageDown
                            )
                        {
                            events.push(EditEvent::Key(scancode, keymod));
                        }
                    }
                    if repeat {
                        continue;
                    }
                    input.set_key(scancode as u16, true);
                    input.push_ui_key(scancode as i32, true);
                    input.mark_device(InputDevice::Keyboard);
                }
                Event::KeyUp {
                    scancode: Some(scancode),
                    repeat: false,
                    ..
                } => {
                    input.set_key(scancode as u16, false);
                    input.push_ui_key(scancode as i32, false);
                    input.mark_device(InputDevice::Keyboard);
                }
                Event::TextInput { text, .. } => {
                    if let Some(events) = edit.as_deref_mut() {
                        events.push(EditEvent::Text(text));
                    } else {
                        input.push_text(&text);
                    }
                    input.mark_device(InputDevice::Keyboard);
                }
                Event::MouseMotion {
                    x, y, xrel, yrel, ..
                } => {
                    input.add_mouse_delta(xrel as f32, yrel as f32);
                    let (lw, lh) = self.window.size();
                    let (dw, dh) = self.window.drawable_size();
                    let sx = dw as f32 / lw.max(1) as f32;
                    let sy = dh as f32 / lh.max(1) as f32;
                    input.set_mouse_position(x as f32 * sx, y as f32 * sy);
                    if input.mouse_left() {
                        if let Some(events) = edit.as_deref_mut() {
                            events.push(EditEvent::Drag(x as f32 * sx));
                        }
                    }
                    input.mark_device(InputDevice::Mouse);
                }
                Event::MouseButtonDown {
                    mouse_btn,
                    x,
                    y,
                    clicks,
                    ..
                } => {
                    if mouse_btn == sdl2::mouse::MouseButton::Left {
                        if let Some(events) = edit.as_deref_mut() {
                            let (lw, lh) = self.window.size();
                            let (dw, dh) = self.window.drawable_size();
                            events.push(EditEvent::Press {
                                x: x as f32 * dw as f32 / lw.max(1) as f32,
                                y: y as f32 * dh as f32 / lh.max(1) as f32,
                                clicks,
                                extend: self
                                    ._sdl
                                    .keyboard()
                                    .mod_state()
                                    .intersects(Mod::LSHIFTMOD | Mod::RSHIFTMOD),
                            });
                        }
                    }
                    let bit = match mouse_btn {
                        sdl2::mouse::MouseButton::Left => 1u8,
                        sdl2::mouse::MouseButton::Right => 2,
                        sdl2::mouse::MouseButton::Middle => 4,
                        _ => 0,
                    };
                    input.set_mouse_buttons(input.mouse_buttons() | bit);
                    input.mark_device(InputDevice::Mouse);
                }
                Event::MouseButtonUp { mouse_btn, .. } => {
                    if mouse_btn == sdl2::mouse::MouseButton::Left {
                        if let Some(events) = edit.as_deref_mut() {
                            events.push(EditEvent::Release);
                        }
                    }
                    let bit = match mouse_btn {
                        sdl2::mouse::MouseButton::Left => 1u8,
                        sdl2::mouse::MouseButton::Right => 2,
                        sdl2::mouse::MouseButton::Middle => 4,
                        _ => 0,
                    };
                    input.set_mouse_buttons(input.mouse_buttons() & !bit);
                    input.mark_device(InputDevice::Mouse);
                }
                Event::MouseWheel { y, direction, .. } => {
                    let mut delta = y as f32;
                    if direction == sdl2::mouse::MouseWheelDirection::Flipped {
                        delta = -delta;
                    }
                    input.add_mouse_wheel(delta);
                    input.mark_device(InputDevice::Mouse);
                }
                Event::ControllerDeviceAdded { which, .. } => {
                    // `which` is a joystick index; open only if no pad is active.
                    if self.joystick_enabled && self.gamepad.is_none() {
                        let mut opened = None;
                        if let Some(subsystem) = self.game_controller.as_ref() {
                            if let Some(pad) = open_controller(subsystem, which) {
                                log::info!("[app] gamepad connected: {}", pad.name());
                                opened = Some(pad);
                            }
                        }
                        if let Some(pad) = opened {
                            self.haptic_caps = pad_haptic_caps(&pad);
                            self.gamepad = Some(pad);
                        }
                    }
                }
                Event::ControllerDeviceRemoved { which, .. } => {
                    // `which` is the instance id of the removed controller.
                    if self.gamepad.as_ref().map(|p| p.instance_id()) == Some(which) {
                        log::info!("[app] gamepad disconnected");
                        if let Some(pad) = self.gamepad.as_mut() {
                            stop_pad_rumble(pad);
                        }
                        self.haptic_caps = 0;
                        self.gamepad = None;
                        input.clear_joy();
                    }
                }
                _ => {}
            }
        }
        if self.recenter_mouse {
            self.recenter_mouse();
        }
        // Controller state is polled from the (single) SDL_GameController each
        // frame rather than tracked per event: hotplug stays event-driven, state
        // cannot drift when events are dropped.
        self.pump_gamepad(input);
        true
    }

    pub fn create_wgpu_surface(&self, instance: &wgpu::Instance) -> wgpu::Surface<'static> {
        let raw_window = self.window.window_handle().unwrap().as_raw();
        let raw_display = self.window.display_handle().ok().map(|d| d.as_raw());

        let handle = Box::new(SendableWindowHandle {
            raw_window,
            raw_display,
        });

        instance
            .create_surface(wgpu::SurfaceTarget::DisplayAndWindow(handle))
            .expect("Failed to create wgpu surface from SDL2")
    }

    /// Logical window size in points (SDL `window.size()`).
    pub fn window_size(&self) -> (u32, u32) {
        self.window.size()
    }

    /// Minimized, hidden, or a zero drawable. The swapchain will not yield a frame.
    pub fn is_hidden(&self) -> bool {
        let flags = self.window.window_flags();
        let minimized = sdl2::sys::SDL_WindowFlags::SDL_WINDOW_MINIMIZED as u32;
        let hidden = sdl2::sys::SDL_WindowFlags::SDL_WINDOW_HIDDEN as u32;
        flags & (minimized | hidden) != 0 || self.window.drawable_size() == (0, 0)
    }

    /// Backing-store / drawable size in physical pixels (swapchain, wgpu).
    pub fn framebuffer_size(&self) -> (u32, u32) {
        self.window.drawable_size()
    }

    /// `drawable / window` — framebuffer pixels per window point.
    pub fn content_scale(&self) -> (f32, f32) {
        let (lw, lh) = self.window.size();
        let (dw, dh) = self.window.drawable_size();
        (dw as f32 / lw.max(1) as f32, dh as f32 / lh.max(1) as f32)
    }

    pub fn set_title(&mut self, title: &str) {
        if let Err(e) = self.window.set_title(title) {
            log::warn!("[app] set_title: {e}");
        }
    }

    /// Load ICO/PNG/BMP via `image` and set as the window icon.
    pub fn set_icon_from_path(&mut self, path: &Path) {
        match load_icon_surface(path) {
            Ok(surface) => self.window.set_icon(surface),
            Err(e) => log::warn!("[app] icon {}: {e}", path.display()),
        }
    }
}

fn load_icon_surface(path: &Path) -> Result<Surface<'static>, String> {
    let rgba = image::open(path).map_err(|e| e.to_string())?.into_rgba8();
    let (w, h) = rgba.dimensions();
    let mut owned = Surface::new(w, h, PixelFormatEnum::RGBA32).map_err(|e| e.to_string())?;
    let pitch = owned.pitch() as usize;
    let src = rgba.as_raw();
    let row_bytes = (w as usize) * 4;
    owned.with_lock_mut(|dst| {
        for y in 0..h as usize {
            let s = y * row_bytes;
            let d = y * pitch;
            dst[d..d + row_bytes].copy_from_slice(&src[s..s + row_bytes]);
        }
    });
    Ok(owned)
}
