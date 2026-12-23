//! Stable `prefab_id` ↔ classname mapping (assigned at join via [`super::PrefabDefRpc`]).

use std::collections::HashMap;
use std::sync::Arc;

use crate::scene::{normalize_prefab_classname, valid_prefab_classname};
use crate::string_pool::{StringId, StringPool};

/// Wire id for a registered prefab (`0` = invalid / unknown).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrefabNetId(pub u16);

impl PrefabNetId {
    pub const INVALID: PrefabNetId = PrefabNetId(0);

    pub fn is_valid(self) -> bool {
        self.0 != 0
    }
}

/// Server + client: resolve prefab classnames without repeating UTF-8 on every `StreamIn`.
#[derive(Default)]
pub struct PrefabNetRegistry {
    strings: Arc<StringPool>,
    id_to_name: HashMap<PrefabNetId, StringId>,
    name_to_id: HashMap<StringId, PrefabNetId>,
}

impl PrefabNetRegistry {
    /// Use the same pool as the host and its prefab definition cache.
    pub fn with_strings(strings: Arc<StringPool>) -> Self {
        Self {
            strings,
            id_to_name: HashMap::new(),
            name_to_id: HashMap::new(),
        }
    }

    pub fn strings(&self) -> &Arc<StringPool> {
        &self.strings
    }

    pub fn clear(&mut self) {
        self.id_to_name.clear();
        self.name_to_id.clear();
    }

    /// Register an accepted definition's wire id, returning its host-local name id.
    pub fn register(&mut self, id: PrefabNetId, classname: &str) -> Result<StringId, String> {
        if !id.is_valid() {
            return Err("prefab_id 0 is reserved".into());
        }
        let name = normalize_prefab_classname(classname);
        if !valid_prefab_classname(name) || name.len() > usize::from(u8::MAX) {
            return Err(format!("invalid prefab classname '{name}'"));
        }
        let key = self.strings.find(name);
        if let Some(key) = key {
            if let Some(&existing) = self.name_to_id.get(&key) {
                if existing != id {
                    return Err(format!(
                        "prefab '{name}' already registered as id {}, got {}",
                        existing.0, id.0
                    ));
                }
                return Ok(key);
            }
        }
        if self.id_to_name.contains_key(&id) {
            return Err(format!("prefab_id {} already used", id.0));
        }
        let key = key
            .or_else(|| self.strings.intern(name))
            .ok_or_else(|| "host string pool is full".to_owned())?;
        self.id_to_name.insert(id, key);
        self.name_to_id.insert(key, id);
        Ok(key)
    }

    pub fn id_of(&self, classname: &str) -> Option<PrefabNetId> {
        let key = self.strings.find(normalize_prefab_classname(classname))?;
        self.name_to_id.get(&key).copied()
    }

    pub fn classname_id(&self, id: PrefabNetId) -> Option<StringId> {
        self.id_to_name.get(&id).copied()
    }
}
