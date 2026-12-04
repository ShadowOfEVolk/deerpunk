use std::path::Path;

use deerpunk_engine_common::input::Input;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use sdl2::event::Event;
use sdl2::pixels::PixelFormatEnum;
use sdl2::surface::Surface;
use sdl2::video::Window;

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

pub struct App {
    window: Window,
    _sdl: sdl2::Sdl,
    video: sdl2::VideoSubsystem,
    event_pump: sdl2::EventPump,
    text_input_active: bool,
    pending_resize: Option<(u32, u32)>,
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

        Self {
            window,
            _sdl: sdl,
            video,
            event_pump,
            text_input_active: false,
            pending_resize: None,
        }
    }

    /// Последний `WindowEvent::Resized` с прошлого опроса.
    pub fn take_pending_resize(&mut self) -> Option<(u32, u32)> {
        self.pending_resize.take()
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

    pub fn set_clipboard_text(&self, text: &str) {
        if let Err(e) = self.video.clipboard().set_clipboard_text(text) {
            log::warn!("[app] set_clipboard_text: {e}");
        }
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
    }

    pub fn poll_events(&mut self, input: &mut Input) -> bool {
        for event in self.event_pump.poll_iter() {
            match event {
                Event::Quit { .. } => return false,
                Event::Window { win_event, .. } => match win_event {
                    sdl2::event::WindowEvent::Close => return false,
                    sdl2::event::WindowEvent::Resized(_, _)
                    | sdl2::event::WindowEvent::SizeChanged(_, _) => {
                        let (w, h) = self.window.drawable_size();
                        self.pending_resize = Some((w.max(1), h.max(1)));
                    }
                    _ => {}
                },
                Event::KeyDown {
                    scancode: Some(scancode),
                    repeat: false,
                    ..
                } => {
                    input.set_key(scancode as u16, true);
                    input.push_ui_key(scancode as i32, true);
                }
                Event::KeyUp {
                    scancode: Some(scancode),
                    repeat: false,
                    ..
                } => {
                    input.set_key(scancode as u16, false);
                    input.push_ui_key(scancode as i32, false);
                }
                Event::TextInput { text, .. } => {
                    input.push_text(&text);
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
                }
                Event::MouseButtonDown { mouse_btn, .. } => {
                    let bit = match mouse_btn {
                        sdl2::mouse::MouseButton::Left => 1u8,
                        sdl2::mouse::MouseButton::Right => 2,
                        sdl2::mouse::MouseButton::Middle => 4,
                        _ => 0,
                    };
                    input.set_mouse_buttons(input.mouse_buttons() | bit);
                }
                Event::MouseButtonUp { mouse_btn, .. } => {
                    let bit = match mouse_btn {
                        sdl2::mouse::MouseButton::Left => 1u8,
                        sdl2::mouse::MouseButton::Right => 2,
                        sdl2::mouse::MouseButton::Middle => 4,
                        _ => 0,
                    };
                    input.set_mouse_buttons(input.mouse_buttons() & !bit);
                }
                Event::MouseWheel { y, direction, .. } => {
                    let mut delta = y as f32;
                    if direction == sdl2::mouse::MouseWheelDirection::Flipped {
                        delta = -delta;
                    }
                    input.add_mouse_wheel(delta);
                }
                _ => {}
            }
        }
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
