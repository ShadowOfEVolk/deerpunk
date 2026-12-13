//! `v1:renderer:postfx_*` — the LDR post-fx compositor: a named-variable
//! store plus gamelib-registered WGSL effect modules. Colocated with the
//! renderer namespace: the methoddb macro registers each `namespace` impl
//! block's methods independently (`inventory` submissions keyed by full
//! name), so a second impl block in this file extends `v1:renderer` without
//! touching `renderer.rs`.

use deerpunk_engine_macro as methoddb;

#[cfg(feature = "client")]
fn postfx_var(host: &mut crate::Host, name: &str, kind: u32) -> i32 {
    if kind != 0 {
        log::error!("[renderer] postfx_var '{name}': unsupported kind {kind} (only 0 = vec4)");
        return -1;
    }
    let Some(ce) = host.client_engine.as_mut() else {
        log::error!("[renderer] postfx_var: no client engine");
        return -1;
    };
    match ce.postfx_register_var(name) {
        Ok(()) => {
            log::trace!("[renderer] postfx_var '{name}'");
            0
        }
        Err(e) => {
            log::error!("[renderer] postfx_var '{name}': {e}");
            -1
        }
    }
}

#[cfg(feature = "client")]
fn postfx_set(host: &mut crate::Host, name: &str, x: f32, y: f32, z: f32, w: f32) -> i32 {
    let Some(ce) = host.client_engine.as_mut() else {
        log::error!("[renderer] postfx_set: no client engine");
        return -1;
    };
    match ce.postfx_set_var(name, [x, y, z, w]) {
        Ok(()) => {
            log::trace!("[renderer] postfx_set '{name}' = [{x}, {y}, {z}, {w}]");
            0
        }
        Err(e) => {
            log::error!("[renderer] postfx_set '{name}': {e}");
            -1
        }
    }
}

#[cfg(feature = "client")]
fn postfx_register(host: &mut crate::Host, name: &str, uri: &str, gate: &str) -> i32 {
    let Some(ce) = host.client_engine.as_mut() else {
        log::error!("[renderer] postfx_register '{name}': no client engine");
        return -1;
    };
    match ce.postfx_register_effect(&host.resources, name, uri, gate) {
        Ok(()) => {
            log::trace!("[renderer] postfx_register '{name}' <- '{uri}' (gate '{gate}')");
            0
        }
        Err(e) => {
            log::error!("[renderer] postfx_register '{name}' '{uri}': {e}");
            -1
        }
    }
}

#[cfg(feature = "client")]
fn postfx_unregister(host: &mut crate::Host, name: &str) -> i32 {
    let Some(ce) = host.client_engine.as_mut() else {
        log::error!("[renderer] postfx_unregister: no client engine");
        return -1;
    };
    match ce.postfx_unregister_effect(name) {
        Ok(()) => {
            log::trace!("[renderer] postfx_unregister '{name}'");
            0
        }
        Err(e) => {
            log::error!("[renderer] postfx_unregister '{name}': {e}");
            -1
        }
    }
}

#[cfg(feature = "client")]
fn postfx_enable(host: &mut crate::Host, name: &str, on: bool) -> i32 {
    let Some(ce) = host.client_engine.as_mut() else {
        log::error!("[renderer] postfx_enable: no client engine");
        return -1;
    };
    match ce.postfx_set_effect_enabled(name, on) {
        Ok(()) => {
            log::trace!("[renderer] postfx_enable '{name}' = {on}");
            0
        }
        Err(e) => {
            log::error!("[renderer] postfx_enable '{name}': {e}");
            -1
        }
    }
}

#[cfg(feature = "client")]
fn postfx_history(host: &mut crate::Host, on: bool) -> i32 {
    let Some(ce) = host.client_engine.as_mut() else {
        log::error!("[renderer] postfx_history: no client engine");
        return -1;
    };
    ce.postfx_set_history(on);
    log::trace!("[renderer] postfx_history = {on}");
    0
}

#[cfg(feature = "client")]
fn postfx_history_decay(host: &mut crate::Host, decay: f32) -> i32 {
    let Some(ce) = host.client_engine.as_mut() else {
        log::error!("[renderer] postfx_history_decay: no client engine");
        return -1;
    };
    ce.postfx_set_history_decay(decay);
    log::trace!("[renderer] postfx_history_decay = {decay}");
    0
}

#[cfg(feature = "client")]
fn postfx_lut(host: &mut crate::Host, uri: &str) -> i32 {
    let Some(ce) = host.client_engine.as_mut() else {
        log::error!("[renderer] postfx_lut: no client engine");
        return -1;
    };
    match ce.postfx_set_lut_uri(&host.resources, uri) {
        Ok(()) => {
            log::trace!("[renderer] postfx_lut '{uri}'");
            0
        }
        Err(e) => {
            log::error!("[renderer] postfx_lut '{uri}': {e}");
            -1
        }
    }
}

#[cfg(feature = "client")]
#[methoddb::namespace(name = "v1:renderer", on_host, scope = ["server", "client"])]
impl crate::Host {
    /// Register a named vec4 post-fx variable slot (`kind` must be 0; scalars
    /// read `.x` in the effect shader) → 0 ok, -1 error.
    #[methoddb::bind(name = "postfx_var")]
    pub fn api_renderer_postfx_var(&mut self, name: &str, kind: u32) -> i32 {
        postfx_var(self, name, kind)
    }

    /// Stage a post-fx variable's vec4 value for the next frame (no shader
    /// rebuild) → 0 ok, -1 error.
    #[methoddb::bind(name = "postfx_set")]
    pub fn api_renderer_postfx_set(&mut self, name: &str, x: f32, y: f32, z: f32, w: f32) -> i32 {
        postfx_set(self, name, x, y, z, w)
    }

    /// Register a post-fx effect from WGSL at `uri` (no scheme → relative to
    /// the gamedir `SHADER_DIR`). `gate` names a registered variable whose
    /// `.x` gates the effect call (empty string = no gate) → 0 ok, -1 error.
    #[methoddb::bind(name = "postfx_register")]
    pub fn api_renderer_postfx_register(&mut self, name: &str, uri: &str, gate: &str) -> i32 {
        postfx_register(self, name, uri, gate)
    }

    /// Unregister a post-fx effect by name → 0 ok, -1 error.
    #[methoddb::bind(name = "postfx_unregister")]
    pub fn api_renderer_postfx_unregister(&mut self, name: &str) -> i32 {
        postfx_unregister(self, name)
    }

    /// Enable/disable a registered post-fx effect → 0 ok, -1 error.
    #[methoddb::bind(name = "postfx_enable")]
    pub fn api_renderer_postfx_enable(&mut self, name: &str, on: bool) -> i32 {
        postfx_enable(self, name, on)
    }

    /// Enable/disable the previous-frame LDR history buffer (`t_history`) →
    /// 0 ok, -1 error.
    #[methoddb::bind(name = "postfx_history")]
    pub fn api_renderer_postfx_history(&mut self, on: bool) -> i32 {
        postfx_history(self, on)
    }

    /// Fraction of the previous accumulated history kept each frame (clamped
    /// to `[0, 1]`; `0` = plain previous-frame copy) → 0 ok, -1 error.
    #[methoddb::bind(name = "postfx_history_decay")]
    pub fn api_renderer_postfx_history_decay(&mut self, decay: f32) -> i32 {
        postfx_history_decay(self, decay)
    }

    /// Load the 16³ color-grading LUT from a `.cube` or Godot-style PNG
    /// strip at `uri` (empty string unloads; a file that does not parse is
    /// an error) → 0 ok, -1 error.
    #[methoddb::bind(name = "postfx_lut")]
    pub fn api_renderer_postfx_lut(&mut self, uri: &str) -> i32 {
        postfx_lut(self, uri)
    }
}
