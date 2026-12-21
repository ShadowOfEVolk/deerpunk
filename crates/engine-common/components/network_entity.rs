//! Marks an entity for prefab-driven network replication.

use crate::network::field_path::PropertyId;

pub const NET_PREFAB_MAX: usize = 64;
/// Hot paths and the corresponding server delta baseline share this capacity.
pub const NET_FIELDS_MAX: usize = 24;
const NET_COLD_FIELDS_MAX: usize = 16;

/// Skip per-frame hot replication after initial `stream.in` (map geometry, static func_wall, …).
pub const NET_FLAG_DORMANT: u8 = 1;

/// Prefab JSON `"interpolate": false` — client applies pose fields directly (no snapshot capture).
pub const NET_FLAG_NO_INTERP: u8 = 2;

/// Server-authored replication marker. Client spawns via prefab + hot/cold paths.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NetworkEntity {
    /// Assigned by server replication (`0` = not yet).
    pub net_id: u16,
    pub _pad: u16,
    /// Prefab name used at spawn (NUL-padded).
    pub prefab: [u8; NET_PREFAB_MAX],
    pub prefab_len: u8,
    pub hot_count: u8,
    pub cold_count: u8,
    pub flags: u8,
    pub hot: [u32; NET_FIELDS_MAX],
    pub cold: [u32; NET_COLD_FIELDS_MAX],
}

impl Default for NetworkEntity {
    fn default() -> Self {
        Self {
            net_id: 0,
            _pad: 0,
            prefab: [0; NET_PREFAB_MAX],
            prefab_len: 0,
            hot_count: 0,
            cold_count: 0,
            flags: 0,
            hot: [0; NET_FIELDS_MAX],
            cold: [0; NET_COLD_FIELDS_MAX],
        }
    }
}

impl NetworkEntity {
    pub fn from_paths(hot: &[PropertyId], cold: &[PropertyId]) -> Self {
        let mut e = Self::default();
        e.set_hot(hot);
        e.set_cold(cold);
        e
    }

    pub fn from_prefab_paths(hot: &[PropertyId], cold: &[PropertyId], dormant: bool) -> Self {
        let mut e = Self::from_paths(hot, cold);
        if dormant {
            e.flags |= NET_FLAG_DORMANT;
        }
        e
    }

    #[inline]
    pub fn is_dormant(&self) -> bool {
        self.flags & NET_FLAG_DORMANT != 0
    }

    #[inline]
    pub fn is_interp_opt_out(&self) -> bool {
        self.flags & NET_FLAG_NO_INTERP != 0
    }

    #[inline]
    pub fn set_interp_opt_out(&mut self, off: bool) {
        if off {
            self.flags |= NET_FLAG_NO_INTERP;
        } else {
            self.flags &= !NET_FLAG_NO_INTERP;
        }
    }

    pub fn set_prefab(&mut self, name: &str) {
        let bytes = name.as_bytes();
        let n = bytes.len().min(NET_PREFAB_MAX);
        self.prefab[..n].copy_from_slice(&bytes[..n]);
        if n < NET_PREFAB_MAX {
            self.prefab[n..].fill(0);
        }
        self.prefab_len = n as u8;
    }

    pub fn prefab_str(&self) -> &str {
        let n = (self.prefab_len as usize).min(NET_PREFAB_MAX);
        std::str::from_utf8(&self.prefab[..n]).unwrap_or("")
    }

    pub fn set_hot(&mut self, paths: &[PropertyId]) {
        self.hot_count = set_paths(&mut self.hot, paths);
    }

    pub fn set_cold(&mut self, paths: &[PropertyId]) {
        self.cold_count = set_paths(&mut self.cold, paths);
    }

    pub fn hot_paths(&self) -> impl Iterator<Item = PropertyId> + '_ {
        self.hot[..self.hot_count as usize]
            .iter()
            .filter_map(|id| PropertyId::decode(*id))
    }

    pub fn cold_paths(&self) -> impl Iterator<Item = PropertyId> + '_ {
        self.cold[..self.cold_count as usize]
            .iter()
            .filter_map(|id| PropertyId::decode(*id))
    }

    /// Component keys allowed on the client for this entity.
    ///
    /// Path decoding (`PropertyId::decode`) takes the global registry lock
    /// itself, so collect the path ids *before* taking the lock for the
    /// component-key lookups — locking twice on the same non-reentrant mutex
    /// self-deadlocks.
    pub fn client_component_keys(&self) -> Vec<String> {
        let paths: Vec<PropertyId> = self.cold_paths().chain(self.hot_paths()).collect();
        let reg = crate::property::PropertyRegistry::global()
            .lock()
            .expect("net field registry lock poisoned");
        let mut keys = vec![
            "TransformComponent".to_string(),
            "NetworkEntity".to_string(),
        ];
        for p in paths {
            if let Some(k) = reg.component_key(p) {
                if !keys.iter().any(|x| x == k) {
                    keys.push(k.to_string());
                }
            }
        }
        keys
    }
}

fn set_paths(dst: &mut [u32], paths: &[PropertyId]) -> u8 {
    assert!(paths.len() <= dst.len(), "network field capacity exceeded");
    for (slot, path) in dst.iter_mut().zip(paths) {
        *slot = path.as_u32();
    }
    dst[paths.len()..].fill(0);
    paths.len() as u8
}
