pub use deerpunk_engine_common::cvar::{CvarSystem, ARCHIVE, RENDERINFO};
pub use deerpunk_engine_common::cvar_def::{self, CvarDef};

use deerpunk_engine_macro as methoddb;

#[methoddb::namespace(
    name = "v1:cvar",
    on_host,
    scope = ["server", "client"],
)]
impl crate::Host {
    #[methoddb::bind(name = "set")]
    pub fn api_cvar_set(&self, name: &str, value: &str) -> i32 {
        if name.is_empty() {
            return -1;
        }
        self.cvar.set_or_create(name, value);
        0
    }

    /// Gamelib cvar declaration (`api.cvar.register`): create with default +
    /// save flags (`ARCHIVE`, `RENDERINFO`) or add the flags to a name a
    /// config already created; the value is kept either way.
    #[methoddb::bind(name = "register")]
    pub fn api_cvar_register(&self, name: &str, default: &str, flags: u32) -> i32 {
        if name.is_empty() {
            return -1;
        }
        if self.cvar.register(name, default, flags) {
            0
        } else {
            -1
        }
    }

    #[methoddb::bind(name = "get_f32")]
    pub fn api_cvar_get_f32(&self, name: &str, out: &mut f32) -> i32 {
        if name.is_empty() {
            return -1;
        }
        match self.cvar.get_f32(name) {
            Some(v) => {
                *out = v;
                0
            }
            None => -1,
        }
    }
}
