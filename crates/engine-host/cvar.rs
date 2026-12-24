pub use deerpunk_engine_common::cvar::{CvarSystem, ARCHIVE, RENDERINFO};
pub use deerpunk_engine_common::cvar_def::{self, CvarDef};

use deerpunk_engine_macro as methoddb;

#[cfg(feature = "client")]
pub(crate) const CLIENT_MAX_FPS: &str = "cl_maxfps";

#[cfg(feature = "client")]
deerpunk_engine_common::cvar_def!(
    CLIENT_MAX_FPS,
    "0",
    "Maximum client frames per second, including headless and inspector steps (whole FPS; 0 = unlimited)."
);

deerpunk_engine_common::cvar_def!(
    "ui_language",
    "en",
    "Client language pack, mounted at startup (en = base game).",
    ARCHIVE
);

deerpunk_engine_common::cvar_def!(
    "fs_mount_l10n",
    "1",
    "Mount the selected language pack at client startup."
);

const TIME_SCALE: &str = "sys_timescale";
const PAUSED: &str = "sys_paused";
pub(crate) const ECS_LOG_REGISTRATION: &str = "ecs_log_registration";

deerpunk_engine_common::cvar_def!(
    TIME_SCALE,
    "1",
    "Local single-player simulation speed (finite, >= 0; 0 freezes). Use pause for a reversible freeze."
);

deerpunk_engine_common::cvar_def!(PAUSED, "0", "Local single-player simulation pause.");

deerpunk_engine_common::cvar_def!(
    ECS_LOG_REGISTRATION,
    "0",
    "Log ECS system/observer registrations and the per-world registration summary (1=on)."
);
deerpunk_engine_common::cvar_def!(
    "ui_log_commands",
    "0",
    "Log console commands queued by UI scripts (0=off, 1=on). s_play hover/select SFX lines are always skipped."
);

fn is_valid_timescale(scale: f32) -> bool {
    scale.is_finite() && scale >= 0.0
}

pub(crate) fn simulation_scale(cvar: &CvarSystem) -> f32 {
    if cvar.get_bool_or(PAUSED, false) {
        return 0.0;
    }
    let scale = cvar.get_f32_or(TIME_SCALE, 1.0);
    if is_valid_timescale(scale) {
        scale
    } else {
        1.0
    }
}

#[cfg(feature = "client")]
pub(crate) fn resume(cvar: &CvarSystem) {
    cvar.set_or_create(PAUSED, "0");
}

#[cfg(feature = "client")]
pub(crate) fn register_pause(
    cmd: &mut crate::cmd::CmdSystem,
    solo: std::sync::Arc<std::sync::atomic::AtomicBool>,
) {
    cmd.register(
        crate::cmd::CommandRegistration::new("pause").execute(move |ctx| {
            if !solo.load(std::sync::atomic::Ordering::Relaxed) {
                log::info!("[host] pause requires a local single-player session");
                return;
            }
            let cvar = ctx.cmd.cvar_sys();
            let paused = !cvar.get_bool_or(PAUSED, false);
            cvar.set_or_create(PAUSED, if paused { "1" } else { "0" });
            log::info!("[host] {}", if paused { "paused" } else { "resumed" });
        }),
    );
}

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
    cvar.with_string(MAX_PLAYERS, parse_max_players).flatten()
}

pub(crate) fn set_cvar(cvar: &CvarSystem, name: &str, value: &str) -> bool {
    if name == TIME_SCALE && !value.parse::<f32>().is_ok_and(is_valid_timescale) {
        log::warn!("[cvar] sys_timescale: expected a finite non-negative number, got {value:?}");
        return false;
    }
    if name == crate::net_tick::SV_TICKRATE && crate::net_tick::parse_tickrate(value).is_none() {
        log::warn!("[cvar] sv_tickrate: expected 0 (unlimited) or a finite rate >= 1 whose tick interval is representable, got {value:?}");
        return false;
    }
    if matches!(
        name,
        crate::net_tick::SV_MAX_CATCHUP_TICKS | crate::net_tick::SV_MAX_CATCHUP_MS
    ) && value.parse::<u32>().is_err()
    {
        log::warn!("[cvar] {name}: expected a non-negative integer, got {value:?}");
        return false;
    }
    if name == MAX_PLAYERS && parse_max_players(value).is_none() {
        log::warn!("[cvar] maxplayers: expected an integer from 1 to 16, got {value:?}");
        return false;
    }
    cvar.set_or_create(name, value);
    true
}

/// # Safety
/// A non-null `out` must be writable for `capacity` bytes and not alias the cvar table.
pub(crate) unsafe fn get_cvar_string(
    cvar: &CvarSystem,
    name: &str,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    if name.is_empty() {
        return -1;
    }
    cvar.with_string(name, |value| {
        // SAFETY: The caller provides the output buffer, separate from the table.
        unsafe { write_cvar_string(value, out, capacity) }
    })
    .unwrap_or(-1)
}

/// # Safety
/// A non-null `out` must be writable for `capacity` bytes and not overlap `value`.
pub(crate) unsafe fn write_cvar_string(value: &str, out: *mut u8, capacity: usize) -> i32 {
    let Ok(len) = i32::try_from(value.len()) else {
        return -1;
    };
    if !out.is_null() && capacity >= value.len() {
        // SAFETY: The caller provides a separate writable buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(value.as_ptr(), out, value.len());
        }
    }
    len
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

    /// Return the UTF-8 byte length without a terminator, or `-1` if missing or invalid.
    /// Write only if `out` is non-null and has room for the complete value.
    ///
    /// # Safety
    /// A non-null `out` must be writable for `capacity` bytes and not alias the host or `name`.
    #[methoddb::bind(name = "get_string")]
    pub unsafe fn api_cvar_get_string(&self, name: &[u8], out: *mut u8, capacity: usize) -> i32 {
        let Ok(name) = std::str::from_utf8(name) else {
            return -1;
        };
        // SAFETY: The caller provides the output buffer, separate from the host.
        unsafe { get_cvar_string(&self.cvar, name, out, capacity) }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cvar_string_abi_writes_only_when_value_fits() {
        let cvar = CvarSystem::new();
        cvar.set_or_create("test", "é");
        cvar.set_or_create("empty", "");
        let mut out = [0xff; 4];
        // SAFETY: Null is a size query; the other calls pass at most out.len() bytes.
        unsafe {
            assert_eq!(get_cvar_string(&cvar, "test", std::ptr::null_mut(), 4), 2);
            assert_eq!(get_cvar_string(&cvar, "test", out.as_mut_ptr(), 1), 2);
            assert_eq!(get_cvar_string(&cvar, "missing", out.as_mut_ptr(), 4), -1);
            assert_eq!(get_cvar_string(&cvar, "", out.as_mut_ptr(), 4), -1);
            assert_eq!(out, [0xff; 4]);
            assert_eq!(get_cvar_string(&cvar, "test", out.as_mut_ptr(), 2), 2);
            assert_eq!(out, [0xc3, 0xa9, 0xff, 0xff]);
            assert_eq!(get_cvar_string(&cvar, "empty", out.as_mut_ptr(), 1), 0);
            assert_eq!(out, [0xc3, 0xa9, 0xff, 0xff]);
        }
    }
}
