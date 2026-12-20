//! Stable [`PropertyId`] for layout-backed fields (replicate, save, prefab, inspect, …).

use crate::property::registry::PropertyRegistry;

/// Stable local property key. Stream packets use negotiated short indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PropertyId(pub u32);

impl PropertyId {
    pub const TRANSFORM_POSITION: Self = Self(1);
    pub const TRANSFORM_ROTATION: Self = Self(2);
    pub const TRANSFORM_SCALE: Self = Self(3);
    pub const CAMERA_COMPONENT: Self = Self(10);
    pub const CHARACTER_CONTROLLER: Self = Self(11);
    pub const SOUND_EMITTER: Self = Self(12);
    pub const MATERIAL: Self = Self(13);
    pub const MESH3D: Self = Self(15);
    pub const MESH3D_MESH: Self = Self(18);
    pub const DRAW_MATERIAL_URI: Self = Self(22);
    /// Hot move state replicated per tick (server-authoritative prediction
    /// rewind input); see [`crate::layout_meta::character_controller_layout`].
    pub const CHARACTER_CONTROLLER_VELOCITY: Self = Self(23);
    pub const CHARACTER_CONTROLLER_GROUNDED: Self = Self(24);

    /// Small ids are reserved for engine properties. Never probe on collision:
    /// that would make persistent ids depend on registration order again.
    pub(crate) const FIRST_DYNAMIC: u32 = 32;

    pub(crate) fn from_name_hash(hash: u64) -> Self {
        let key = hash as u32;
        Self(if key < Self::FIRST_DYNAMIC {
            key | (1 << 31)
        } else {
            key
        })
    }

    #[inline]
    pub const fn from_u32(v: u32) -> Self {
        Self(v)
    }

    /// Lookup after decoding a packet or save blob.
    pub fn decode(v: u32) -> Option<Self> {
        let id = Self(v);
        PropertyRegistry::global()
            .lock()
            .ok()
            .and_then(|r| r.get(id).map(|_| id))
    }

    pub fn as_u32(self) -> u32 {
        self.0
    }

    pub fn parse(path: &str) -> Option<Self> {
        PropertyRegistry::global()
            .lock()
            .ok()
            .and_then(|r| r.resolve_path(path))
    }
}
