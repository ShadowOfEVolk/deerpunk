use std::collections::{hash_map::Entry, HashMap};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use json_comments::StripComments;

use crate::string_pool::{StringId, StringPool, MAX_NAME_BYTES};

use super::entity_def::EntityDef;

#[derive(Debug)]
pub enum PrefabResolveError {
    InvalidClassname,
    StringPoolFull,
    NotFound(PathBuf),
    Io(String),
    Parse(String),
}

impl std::fmt::Display for PrefabResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidClassname => f.write_str("invalid prefab classname"),
            Self::StringPoolFull => f.write_str("host string pool is full"),
            Self::NotFound(p) => write!(f, "prefab not found: {}", p.display()),
            Self::Io(e) => write!(f, "prefab io: {e}"),
            Self::Parse(e) => write!(f, "prefab parse: {e}"),
        }
    }
}

/// Borrow the canonical basename shared by the disk cache and wire catalog.
pub fn normalize_prefab_classname(classname: &str) -> &str {
    let mut name = classname.trim();
    while let Some(base) = name
        .strip_suffix(".prefab")
        .or_else(|| name.strip_suffix(".jsonc"))
    {
        name = base.trim_end();
    }
    name
}

pub(crate) fn valid_prefab_classname(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && !matches!(name, "." | "..")
        && !name.contains(['/', '\\', ':', '\0'])
}

/// Cached map-entity prefabs (`prefabs/{classname}.prefab`).
#[derive(Default)]
pub struct PrefabManager {
    strings: Arc<StringPool>,
    defs: HashMap<StringId, EntityDef>,
}

impl PrefabManager {
    /// Standalone cache with its own pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Live cache using the host's pool.
    pub fn with_strings(strings: Arc<StringPool>) -> Self {
        Self {
            strings,
            defs: HashMap::new(),
        }
    }

    pub fn entity_path(gamedir: &Path, classname: &str) -> PathBuf {
        let name = normalize_prefab_classname(classname);
        gamedir.join("prefabs").join(format!("{name}.prefab"))
    }

    pub fn exists_on_disk(gamedir: &Path, classname: &str) -> bool {
        valid_prefab_classname(normalize_prefab_classname(classname))
            && Self::entity_path(gamedir, classname).is_file()
    }

    /// Cache a validated definition keyed by a classname from this cache's pool.
    pub fn insert_cached(&mut self, classname: StringId, mut def: EntityDef) {
        if def.id.is_empty() {
            if let Some(name) = self.strings.resolve(classname) {
                def.id = name.to_string();
            }
        }
        self.defs.insert(classname, def);
    }

    pub fn get_cached(&self, classname: &str) -> Option<&EntityDef> {
        self.get_cached_by_id(self.strings.find(normalize_prefab_classname(classname))?)
    }

    /// Look up a classname from this cache's pool, not a wire prefab id.
    pub fn get_cached_by_id(&self, classname: StringId) -> Option<&EntityDef> {
        self.defs.get(&classname)
    }

    pub fn clear_cache(&mut self) {
        self.defs.clear();
    }

    /// All `gamedir/prefabs/*.prefab` classnames (sorted).
    pub fn list_disk_classnames(gamedir: &Path) -> Vec<String> {
        let dir = gamedir.join("prefabs");
        let Ok(read) = std::fs::read_dir(&dir) else {
            return Vec::new();
        };
        let mut names: Vec<String> = read
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let path = e.path();
                if path.extension()?.to_str()? != "prefab" {
                    return None;
                }
                path.file_stem()?.to_str().map(|s| s.to_string())
            })
            .collect();
        names.sort();
        names.dedup();
        names
    }

    /// Validate and read a local definition without adding it to a pool or cache.
    pub fn read_from_disk(
        gamedir: &Path,
        classname: &str,
    ) -> Result<EntityDef, PrefabResolveError> {
        let name = normalize_prefab_classname(classname);
        if !valid_prefab_classname(name) {
            return Err(PrefabResolveError::InvalidClassname);
        }
        let path = Self::entity_path(gamedir, name);
        if !path.is_file() {
            return Err(PrefabResolveError::NotFound(path));
        }
        let file = File::open(&path)
            .map_err(|e| PrefabResolveError::Io(format!("{}: {e}", path.display())))?;
        let reader = StripComments::new(BufReader::new(file));
        let mut def: EntityDef = serde_json::from_reader(reader)
            .map_err(|e| PrefabResolveError::Parse(format!("{}: {e}", path.display())))?;
        if def.id.is_empty() {
            def.id = name.to_owned();
        }
        Ok(def)
    }

    pub fn resolve(
        &mut self,
        gamedir: &Path,
        classname: &str,
    ) -> Result<&EntityDef, PrefabResolveError> {
        let name = normalize_prefab_classname(classname);
        if let Some(id) = self.strings.find(name) {
            return Ok(match self.defs.entry(id) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(Self::read_from_disk(gamedir, name)?),
            });
        }
        let def = Self::read_from_disk(gamedir, name)?;
        let id = self
            .strings
            .intern(name)
            .ok_or(PrefabResolveError::StringPoolFull)?;
        Ok(self.defs.entry(id).or_insert(def))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefab_cache_aliases_share_a_definition_until_clear() {
        let strings = Arc::new(StringPool::default());
        let mut cache = PrefabManager::with_strings(Arc::clone(&strings));
        let name = strings.intern("door").unwrap();
        cache.insert_cached(
            name,
            serde_json::from_str(r#"{"components":{"NetworkEntity":{"interpolate":false}}}"#)
                .unwrap(),
        );

        assert!(cache
            .get_cached("  door.prefab.jsonc ")
            .unwrap()
            .interp_opt_out());
        assert!(cache
            .get_cached("door.jsonc.prefab")
            .unwrap()
            .interp_opt_out());
        assert!(cache.get_cached("unknown.prefab").is_none());
        assert!(strings.find("unknown").is_none());

        cache.clear_cache();
        assert!(cache.get_cached("door.prefab").is_none());
        assert_eq!(strings.find("door"), Some(name));
    }
}
