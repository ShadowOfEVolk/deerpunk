//! Server-only PVS (potentially visible set) configuration SDK.
//!
//! Lets a server gamelib zone the map and toggle per-player visibility
//! masks that the host's AOI stage ANDs into its relevance decisions.
//! The host exposes the feature through the `v1:visibility:*` server-facade
//! methods. Nothing resolves for a client gamelib or an older host: every
//! method returns [`VisibilityError::Unsupported`] and building
//! [`EngineApi`](crate::EngineApi) never fails, so the same gamelib binary
//! works against both.
//!
//! # Contract (mirrors `engine-server` `network::visibility::Visibility`)
//!
//! - `configure(count)` sets the zone count, `1..=65536`. Row length is
//!   `ceil(count / 8)` bytes, **LSB-first**: bit `i` of byte `i / 8` is zone
//!   `i`; padding bits are ignored.
//! - Zone indexes are zero-based; player slots are the host's connection
//!   slots. An empty `zones` slice on [`VisibilityApi::set_zones`] clears the
//!   entity's zoning; an unzoned entity bypasses PVS.
//! - An all-zero mask hides every zoned object for that player (while zoned
//!   entities still exist); unzoned entities and players without a PVS bypass
//!   only PVS. The player's own pawn is always relevant regardless of masks.
//! - [`VisibilityApi::set_player_zone`] with no `set_zone_pvs` row for that
//!   zone is an error; call [`VisibilityApi::clear_player_pvs`] explicitly to
//!   disable PVS for a player.
//! - While unconfigured, the host keeps its existing (distance-only AOI)
//!   behavior; dormant entities are always broadcast as before.

use super::{fn_from_erased, resolve_fn_opt};

type ConfigureFn = extern "C" fn(*mut u8, u32) -> i32;
type SetZonesFn = extern "C" fn(*mut u8, u64, *const u8, usize) -> i32;
type SetZonePvsFn = extern "C" fn(*mut u8, u32, *const u8, usize) -> i32;
type SetPlayerZoneFn = extern "C" fn(*mut u8, u32, u32) -> i32;
type SetPlayerPvsFn = extern "C" fn(*mut u8, u32, *const u8, usize) -> i32;
type ClearZonesFn = extern "C" fn(*mut u8, u64) -> i32;
type ClearPlayerPvsFn = extern "C" fn(*mut u8, u32) -> i32;

/// Why a visibility call failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisibilityError {
    /// This host does not expose `v1:visibility:*` (client build or older host).
    Unsupported,
    /// Invalid argument: count outside `1..=65536`, zone index out of range,
    /// mask length not `ceil(count / 8)`, or unknown player slot.
    InvalidArgument,
    /// [`VisibilityApi::set_player_zone`] referenced a zone with no
    /// `set_zone_pvs` row.
    NoZoneRow,
    /// Configure zones after the world is loaded, before assigning visibility.
    NotConfigured,
    /// Host rejected the call for an unspecified reason.
    HostError,
}

impl std::fmt::Display for VisibilityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            VisibilityError::Unsupported => "v1:visibility:* not available on this host",
            VisibilityError::InvalidArgument => "invalid argument",
            VisibilityError::NoZoneRow => "no PVS row for that zone",
            VisibilityError::NotConfigured => "visibility is not configured for this map",
            VisibilityError::HostError => "host rejected the call",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for VisibilityError {}

/// Server-side PVS configuration (see the [module docs](self) for the
/// full contract). All methods are optional-resolve: they report
/// [`VisibilityError::Unsupported`] instead of failing construction.
pub struct VisibilityApi {
    ctx: *mut u8,
    configure_fn: Option<ConfigureFn>,
    set_zones_fn: Option<SetZonesFn>,
    set_zone_pvs_fn: Option<SetZonePvsFn>,
    set_player_zone_fn: Option<SetPlayerZoneFn>,
    set_player_pvs_fn: Option<SetPlayerPvsFn>,
    clear_zones_fn: Option<ClearZonesFn>,
    clear_player_pvs_fn: Option<ClearPlayerPvsFn>,
}

/// Map a host trampoline status: `0` is success, anything else an error.
fn status(rc: i32) -> Result<(), VisibilityError> {
    if rc == 0 {
        return Ok(());
    }
    Err(status_to_error(rc))
}

fn status_to_error(rc: i32) -> VisibilityError {
    match rc {
        -1 => VisibilityError::InvalidArgument,
        -2 => VisibilityError::NoZoneRow,
        -3 => VisibilityError::NotConfigured,
        _ => VisibilityError::HostError,
    }
}

impl VisibilityApi {
    pub fn new(ctx: *mut u8, resolver: super::Resolver) -> Self {
        let opt = |name| resolve_fn_opt(resolver, name);
        // SAFETY: each server binding below matches the corresponding field's C ABI.
        unsafe {
            Self {
                ctx,
                configure_fn: opt("v1:visibility:configure").map(|p| fn_from_erased(p)),
                set_zones_fn: opt("v1:visibility:set_zones").map(|p| fn_from_erased(p)),
                set_zone_pvs_fn: opt("v1:visibility:set_zone_pvs").map(|p| fn_from_erased(p)),
                set_player_zone_fn: opt("v1:visibility:set_player_zone").map(|p| fn_from_erased(p)),
                set_player_pvs_fn: opt("v1:visibility:set_player_pvs").map(|p| fn_from_erased(p)),
                clear_zones_fn: opt("v1:visibility:clear_zones").map(|p| fn_from_erased(p)),
                clear_player_pvs_fn: opt("v1:visibility:clear_player_pvs")
                    .map(|p| fn_from_erased(p)),
            }
        }
    }

    /// Sets the zone count (`1..=65536`), invalidating all rows and
    /// memberships configured so far. While unconfigured the host keeps its
    /// existing AOI-only behavior.
    pub fn configure(&self, count: u32) -> Result<(), VisibilityError> {
        let f = self.configure_fn.ok_or(VisibilityError::Unsupported)?;
        status(f(self.ctx, count))
    }

    /// Assigns `entity` to `zones` (zero-based indexes). An empty slice
    /// clears the entity's zoning. Zoned entities bypass nothing: their
    /// visibility is the AND of per-player PVS membership with AOI.
    pub fn set_zones(&self, entity: u64, zones: &[u32]) -> Result<(), VisibilityError> {
        let f = self.set_zones_fn.ok_or(VisibilityError::Unsupported)?;
        status(f(self.ctx, entity, zones.as_ptr().cast(), zones.len()))
    }

    /// Installs the PVS row for `zone`: bit `i % 8` of byte `i / 8` set
    /// (LSB-first, padding bits ignored) means membership `i` is relevant
    /// for entities zoned to `zone`. Preload once per available row; player
    /// zone selection never copies.
    pub fn set_zone_pvs(&self, zone: u32, mask: &[u8]) -> Result<(), VisibilityError> {
        let f = self.set_zone_pvs_fn.ok_or(VisibilityError::Unsupported)?;
        status(f(self.ctx, zone, mask.as_ptr(), mask.len()))
    }

    /// Puts player `slot` in `zone`. Errors when no `set_zone_pvs` row
    /// exists for that zone; call [`VisibilityApi::clear_player_pvs`] to
    /// disable PVS for the player instead.
    pub fn set_player_zone(&self, slot: u32, zone: u32) -> Result<(), VisibilityError> {
        let f = self
            .set_player_zone_fn
            .ok_or(VisibilityError::Unsupported)?;
        status(f(self.ctx, slot, zone))
    }

    /// Installs a per-player PVS mask directly (same row layout as
    /// [`VisibilityApi::set_zone_pvs`]), bypassing zone membership. An
    /// all-zero mask hides every zoned object for that player.
    pub fn set_player_pvs(&self, slot: u32, mask: &[u8]) -> Result<(), VisibilityError> {
        let f = self.set_player_pvs_fn.ok_or(VisibilityError::Unsupported)?;
        status(f(self.ctx, slot, mask.as_ptr(), mask.len()))
    }

    /// Removes `entity`'s zoning; it becomes unzoned (PVS bypass).
    pub fn clear_zones(&self, entity: u64) -> Result<(), VisibilityError> {
        let f = self.clear_zones_fn.ok_or(VisibilityError::Unsupported)?;
        status(f(self.ctx, entity))
    }

    /// Disables PVS for player `slot`; the host falls back to AOI-only
    /// relevance for them.
    pub fn clear_player_pvs(&self, slot: u32) -> Result<(), VisibilityError> {
        let f = self
            .clear_player_pvs_fn
            .ok_or(VisibilityError::Unsupported)?;
        status(f(self.ctx, slot))
    }
}
