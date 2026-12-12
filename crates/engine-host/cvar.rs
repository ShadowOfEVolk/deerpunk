pub use deerpunk_engine_common::cvar::{CvarSystem, ARCHIVE, RENDERINFO};
pub use deerpunk_engine_common::cvar_def::{self, CvarDef};

use deerpunk_engine_macro as methoddb;

pub(crate) const MAX_PLAYERS: &str = "maxplayers";
pub(crate) const RESERVE_LOCAL_PLAYER: bool = cfg!(feature = "client");
pub(crate) const DEFAULT_MAX_PLAYERS: u32 = if RESERVE_LOCAL_PLAYER { 1 } else { 16 };

deerpunk_engine_common::cvar_def!(
    MAX_PLAYERS,
    if RESERVE_LOCAL_PLAYER { "1" } else { "16" },
    "Total player slots (1-16), including the local player on a listen server. Applies on the next map start."
);

fn parse_max_players(value: &str) -> Option<u32> {
    value.parse().ok().filter(|n| (1..=16).contains(n))
}

pub(crate) fn configured_max_players(cvar: &CvarSystem) -> Option<u32> {
    parse_max_players(&cvar.get_string(MAX_PLAYERS)?)
}

pub(crate) fn set_cvar(cvar: &CvarSystem, name: &str, value: &str) -> bool {
    if name == MAX_PLAYERS && parse_max_players(value).is_none() {
        log::warn!("[cvar] maxplayers: expected an integer from 1 to 16, got {value:?}");
        return false;
    }
    cvar.set_or_create(name, value);
    true
}

#[methoddb::namespace(
    name = "v1:cvar",
    on_host,
    scope = ["server", "client"],
)]
impl crate::Host {
    #[methoddb::bind(name = "set")]
    pub fn api_cvar_set(&self, name: &str, value: &str) -> i32 {
        if name.is_empty() || !set_cvar(&self.cvar, name, value) {
            return -1;
        }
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
