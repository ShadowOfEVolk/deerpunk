//! `v1:renderer:postfx_*` — the LDR post-fx compositor (named-variable store
//! + gamelib-registered WGSL effect modules) via methoddb FFI.

use crate::Resolver;

fn resolve(r: Resolver, name: &str) -> Option<*const ()> {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

pub struct PostFxApi {
    ctx: *mut u8,
    /// Register a named vec4 variable slot → 0 ok, -1 error.
    var_fn: Option<extern "C" fn(*mut u8, *const u8, usize, u32) -> i32>,
    /// Stage a variable's vec4 value → 0 ok, -1 error.
    set_fn: Option<extern "C" fn(*mut u8, *const u8, usize, f32, f32, f32, f32) -> i32>,
    /// Register an effect module from WGSL at a URI → 0 ok, -1 error.
    register_fn:
        Option<extern "C" fn(*mut u8, *const u8, usize, *const u8, usize, *const u8, usize) -> i32>,
    /// Unregister an effect by name → 0 ok, -1 error.
    unregister_fn: Option<extern "C" fn(*mut u8, *const u8, usize) -> i32>,
    /// Enable/disable a registered effect → 0 ok, -1 error.
    enable_fn: Option<extern "C" fn(*mut u8, *const u8, usize, i32) -> i32>,
    /// Enable/disable the previous-frame LDR history buffer → 0 ok, -1 error.
    history_fn: Option<extern "C" fn(*mut u8, i32) -> i32>,
    /// Set the history accumulation decay (fraction kept) → 0 ok, -1 error.
    history_decay_fn: Option<extern "C" fn(*mut u8, f32) -> i32>,
    /// Load/unload the 16³ color-grading LUT → 0 ok, -1 error.
    lut_fn: Option<extern "C" fn(*mut u8, *const u8, usize) -> i32>,
}

unsafe impl Send for PostFxApi {}
unsafe impl Sync for PostFxApi {}

impl PostFxApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        fn erase<T: Copy>(r: Resolver, name: &str) -> Option<T> {
            resolve(r, name).map(|p| unsafe { crate::fn_from_erased(p) })
        }
        Self {
            ctx,
            var_fn: erase(r, "v1:renderer:postfx_var"),
            lut_fn: erase(r, "v1:renderer:postfx_lut"),
            set_fn: erase(r, "v1:renderer:postfx_set"),
            register_fn: erase(r, "v1:renderer:postfx_register"),
            unregister_fn: erase(r, "v1:renderer:postfx_unregister"),
            enable_fn: erase(r, "v1:renderer:postfx_enable"),
            history_fn: erase(r, "v1:renderer:postfx_history"),
            history_decay_fn: erase(r, "v1:renderer:postfx_history_decay"),
        }
    }

    /// Register one named vec4 variable slot (kind 0; scalars read `.x` in
    /// effect shaders). Variables are visible to effect code as
    /// `fx.vars.<name>` with non-alphanumeric characters mapped to `_`
    /// (`grain.amount` → `fx.vars.grain_amount`). Re-registering the same
    /// name is a no-op.
    pub fn register_var(&self, name: &str) -> Result<(), String> {
        let bytes = name.as_bytes();
        let code = (crate::optional_fn(&self.var_fn, "v1:renderer:postfx_var"))(
            self.ctx,
            bytes.as_ptr(),
            bytes.len(),
            0,
        );
        if code == 0 {
            Ok(())
        } else {
            Err(format!("postfx.register_var '{name}' failed"))
        }
    }

    /// Stage a variable's vec4 value for the next frame — no shader rebuild.
    /// A registered gate variable's `.x` also drives its effect's gate.
    pub fn set(&self, name: &str, x: f32, y: f32, z: f32, w: f32) -> Result<(), String> {
        let bytes = name.as_bytes();
        let code = (crate::optional_fn(&self.set_fn, "v1:renderer:postfx_set"))(
            self.ctx,
            bytes.as_ptr(),
            bytes.len(),
            x,
            y,
            z,
            w,
        );
        if code == 0 {
            Ok(())
        } else {
            Err(format!("postfx.set '{name}' failed"))
        }
    }

    /// Register a post-fx effect from WGSL at `uri` (no scheme → relative to
    /// the gamedir `SHADER_DIR`, `.wgsl` appended when missing). The module
    /// has no entry points of its own; it defines `fn fx_<name>(color:
    /// vec4<f32>, frag_coord: vec4<f32>, E: FxEnv) -> vec4<f32>` (name
    /// sanitized like variables). `gate` names a registered variable whose
    /// `.x` gates the effect call (empty string = no gate). Effects run in
    /// registration order and start enabled.
    pub fn register(&self, name: &str, uri: &str, gate: &str) -> Result<(), String> {
        let name_bytes = name.as_bytes();
        let uri_bytes = uri.as_bytes();
        let gate_bytes = gate.as_bytes();
        let code = (crate::optional_fn(&self.register_fn, "v1:renderer:postfx_register"))(
            self.ctx,
            name_bytes.as_ptr(),
            name_bytes.len(),
            uri_bytes.as_ptr(),
            uri_bytes.len(),
            gate_bytes.as_ptr(),
            gate_bytes.len(),
        );
        if code == 0 {
            Ok(())
        } else {
            Err(format!("postfx.register '{name}' ('{uri}') failed"))
        }
    }

    /// Unregister an effect by name (variables stay registered).
    pub fn unregister(&self, name: &str) -> Result<(), String> {
        let bytes = name.as_bytes();
        let code = (crate::optional_fn(&self.unregister_fn, "v1:renderer:postfx_unregister"))(
            self.ctx,
            bytes.as_ptr(),
            bytes.len(),
        );
        if code == 0 {
            Ok(())
        } else {
            Err(format!("postfx.unregister '{name}' failed"))
        }
    }

    /// Enable/disable a registered effect. Disabled effects drop out of the
    /// generated compositor shader until re-enabled.
    pub fn enable(&self, name: &str, on: bool) -> Result<(), String> {
        let bytes = name.as_bytes();
        let code = (crate::optional_fn(&self.enable_fn, "v1:renderer:postfx_enable"))(
            self.ctx,
            bytes.as_ptr(),
            bytes.len(),
            on as i32,
        );
        if code == 0 {
            Ok(())
        } else {
            Err(format!("postfx.enable '{name}' failed"))
        }
    }

    /// Enable/disable the previous-frame LDR history buffer, bound to effect
    /// modules as `t_history`. Effects that sample it get the previous
    /// frame's tonemapped image; the pass keeps and copies the buffer only
    /// while enabled. Off by default.
    pub fn history(&self, on: bool) -> Result<(), String> {
        let code = (crate::optional_fn(&self.history_fn, "v1:renderer:postfx_history"))(
            self.ctx,
            on as i32,
        );
        if code == 0 {
            Ok(())
        } else {
            Err("postfx.history failed".to_string())
        }
    }

    /// Load the 16³ color-grading LUT from a `.cube` table or a Godot-style
    /// PNG strip at `uri` (no scheme → content-root relative; an empty string
    /// unloads the LUT; a file that does not parse is an error).
    pub fn lut(&self, uri: &str) -> Result<(), String> {
        let bytes = uri.as_bytes();
        let code = (crate::optional_fn(&self.lut_fn, "v1:renderer:postfx_lut"))(
            self.ctx,
            bytes.as_ptr(),
            bytes.len(),
        );
        if code == 0 {
            Ok(())
        } else {
            Err(format!("postfx.lut '{uri}' failed"))
        }
    }

    /// Set the fraction of the previous accumulation kept each frame
    /// (`t_history` decay): the history buffer becomes a real multi-frame
    /// trail instead of a one-frame-delayed copy. `0` restores the plain copy
    /// semantics; the value is clamped to `[0, 1]` (non-finite → 0).
    pub fn history_decay(&self, decay: f32) -> Result<(), String> {
        let code = (crate::optional_fn(&self.history_decay_fn, "v1:renderer:postfx_history_decay"))(
            self.ctx,
            decay,
        );
        if code == 0 {
            Ok(())
        } else {
            Err("postfx.history_decay failed".to_string())
        }
    }
}
