use crate::Resolver;

fn resolve(r: Resolver, name: &str) -> *const () {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        panic!("[engine-api] unresolved method: {}", name);
    }
    ptr
}

type GetF32Fn = extern "C" fn(*mut u8, *const u8, usize, *mut f32) -> i32;
type SetFn = extern "C" fn(*mut u8, *const u8, usize, *const u8, usize) -> i32;
type RegisterFn = extern "C" fn(*mut u8, *const u8, usize, *const u8, usize, u32) -> i32;

/// Saved to `configs/config.cfg` on shutdown (the engine's `ARCHIVE`, see
/// `deerpunk_engine_common::cvar_def`). Pass to [`CvarApi::register`].
pub const ARCHIVE: u32 = 1;
/// Saved to `configs/video.cfg` on shutdown (the engine's `RENDERINFO`). Pass
/// to [`CvarApi::register`].
pub const RENDERINFO: u32 = 2;

pub struct CvarApi {
    ctx: *mut u8,
    get_f32_fn: GetF32Fn,
    set_fn: SetFn,
    register_fn: RegisterFn,
}

unsafe impl Send for CvarApi {}
unsafe impl Sync for CvarApi {}

impl CvarApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            get_f32_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:cvar:get_f32")) },
            set_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:cvar:set")) },
            register_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:cvar:register")) },
        }
    }

    pub fn get_f32(&self, name: &str) -> Option<f32> {
        let bytes = name.as_bytes();
        let mut out = 0.0f32;
        let rc = (self.get_f32_fn)(self.ctx, bytes.as_ptr(), bytes.len(), &mut out);
        if rc == 0 {
            Some(out)
        } else {
            None
        }
    }

    pub fn get_f32_or(&self, name: &str, default: f32) -> f32 {
        self.get_f32(name).unwrap_or(default)
    }

    pub fn get_i32_or(&self, name: &str, default: i32) -> i32 {
        self.get_f32(name).map(|v| v as i32).unwrap_or(default)
    }

    /// Set or create a cvar (console `name value` semantics).
    pub fn set(&self, name: &str, value: &str) -> bool {
        let n = name.as_bytes();
        let v = value.as_bytes();
        (self.set_fn)(self.ctx, n.as_ptr(), n.len(), v.as_ptr(), v.len()) == 0
    }

    /// Declare a cvar with its default and save flags: an unknown name is
    /// created with `default`, a known name keeps its value (a config may
    /// already have set it) — either way `flags` are added. Declare once at
    /// init (before the rc file execs the configs), then read/write the cvar
    /// with the ordinary getters and [`CvarApi::set`]. `flags` combines the
    /// [`ARCHIVE`] / [`RENDERINFO`] constants (values created through
    /// [`CvarApi::set`] alone stay session state and are never saved).
    pub fn register(&self, name: &str, default: &str, flags: u32) -> bool {
        let n = name.as_bytes();
        let d = default.as_bytes();
        (self.register_fn)(self.ctx, n.as_ptr(), n.len(), d.as_ptr(), d.len(), flags) == 0
    }
}
