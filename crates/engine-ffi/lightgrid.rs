//! Light grid C ABI (`v1:lightgrid:*`) — the CPU probe grid a gamelib bakes
//! and pushes to the client. Pure `repr(C)` layouts and value semantics: the
//! host copies everything it needs before returning.

/// Grid geometry, reported by `v1:lightgrid:get_config`.
///
/// Chunk `c` spans `[c * chunk_size, (c + 1) * chunk_size)` on each axis,
/// aligned to origin zero. A chunk holds `probes_per_axis` probes per edge at
/// cell centers, spaced `probe_spacing` apart, X fastest.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightGridConfig {
    /// Chunk edge length in world units (> 0, finite).
    pub chunk_size: f32,
    /// Distance between adjacent probes in world units (> 0, finite).
    pub probe_spacing: f32,
    /// Probes per chunk edge; a full chunk holds `probes_per_axis^3` probes.
    pub probes_per_axis: u32,
}

/// Integer chunk coordinate (origin zero).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LightGridChunkCoord {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

/// A linear-light RGB multiplier. Each component is finite and `>= 0`;
/// values above 1 are valid (HDR).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightGridRgb {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

/// One layer of a chunk upload: `probe_count` probe colors for `slot`,
/// laid out like [`LightGridConfig`] (X fastest). `probes` must point at
/// `probe_count` valid [`LightGridRgb`] values and only has to stay alive for
/// the call — the host copies it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LightGridLayer {
    /// Destination layer. Slot 0 is the reserved constant layer and is always
    /// accepted; any other slot must be registered with
    /// `v1:lightgrid:set_slot` first.
    pub slot: u32,
    pub probes: *const LightGridRgb,
    pub probe_count: usize,
}

/// One in-place color update for `v1:lightgrid:set_slots`. The slot must
/// already be registered (slot 0 is reserved); a batch is applied atomically
/// and never touches chunk data.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LightGridSlotUpdate {
    pub slot: u32,
    pub rgb: LightGridRgb,
}

/// `v1:lightgrid:sample` filter: nearest probe, no interpolation.
pub const LIGHTGRID_FILTER_NEAREST: u32 = 0;
/// `v1:lightgrid:sample` filter: trilinear across the eight surrounding
/// probes, with neighboring chunks filling seams.
pub const LIGHTGRID_FILTER_TRILINEAR: u32 = 1;

/// Result of `v1:lightgrid:sample`: the resulting light grid RGB at a world
/// position — every slot layer's stored color times that slot's live
/// multiplier (slot 0 is the reserved white unit multiplier), summed. `valid`
/// is `false` when there is no data there (the containing chunk is absent); a
/// valid black (`rgb == 0`) is not a miss.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightGridSample {
    pub rgb: LightGridRgb,
    /// `false` = no data (containing chunk absent), never a black probe.
    pub valid: bool,
}
