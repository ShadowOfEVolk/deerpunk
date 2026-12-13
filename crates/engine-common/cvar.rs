use std::collections::HashMap;
use std::sync::{Once, RwLock};

pub use crate::cvar_def::{CvarDef, ARCHIVE, RENDERINFO};

/// Process-wide cvar table; safe to share across threads via [`Arc`] (values/flags use [`RwLock`]).
pub struct CvarSystem {
    init_once: Once,
    values: RwLock<HashMap<String, String>>,
    flags: RwLock<HashMap<String, u32>>,
}

impl CvarSystem {
    pub fn new() -> Self {
        Self {
            init_once: Once::new(),
            values: RwLock::new(HashMap::new()),
            flags: RwLock::new(HashMap::new()),
        }
    }

    /// Idempotent — safe when main + server-thread [`Host`] share one [`Arc<CvarSystem>`].
    pub fn ensure_initialized(&self) {
        self.init_once.call_once(|| {
            let mut values = self.values.write().expect("cvars write lock");
            let mut flags = self.flags.write().expect("cvars flags lock");
            for def in inventory::iter::<CvarDef> {
                values
                    .entry(def.name.to_string())
                    .or_insert_with(|| def.default.to_string());
                flags.insert(def.name.to_string(), def.flags);
            }
        });
    }

    pub fn shutdown(&self) {
        self.values.write().expect("cvars write lock").clear();
        self.flags.write().expect("cvars flags lock").clear();
    }

    pub fn set(&self, name: &str, value: &str) -> bool {
        let mut map = self.values.write().expect("cvars write lock");
        if map.contains_key(name) {
            map.insert(name.to_string(), value.to_string());
            true
        } else {
            false
        }
    }

    pub fn set_or_create(&self, name: &str, value: &str) {
        self.values
            .write()
            .expect("cvars write lock")
            .insert(name.to_string(), value.to_string());
        let mut flags = self.flags.write().expect("cvars flags lock");
        flags.entry(name.to_string()).or_insert(0);
    }

    /// Declare a cvar from code (gamelib `register`): an unknown name is
    /// created with `default` and `flags`; a known name keeps its current
    /// value (a config may already have set it) and gets `flags` OR-ed in.
    /// Returns whether the cvar exists afterwards. Unlike the console's
    /// `set_or_create`, values created here carry real flags — this is the
    /// only gamelib-facing way to get a cvar into `config.cfg`.
    pub fn register(&self, name: &str, default: &str, flags: u32) -> bool {
        if name.is_empty() {
            return false;
        }
        self.values
            .write()
            .expect("cvars write lock")
            .entry(name.to_string())
            .or_insert_with(|| default.to_string());
        *self
            .flags
            .write()
            .expect("cvars flags lock")
            .entry(name.to_string())
            .or_insert(0) |= flags;
        true
    }

    pub fn flags_of(&self, name: &str) -> u32 {
        self.flags
            .read()
            .expect("cvars flags lock")
            .get(name)
            .copied()
            .unwrap_or(0)
    }

    pub fn get_string(&self, name: &str) -> Option<String> {
        self.with_string(name, str::to_owned)
    }

    /// Read a value without cloning it. The callback runs under the read lock
    /// and must not call back into this cvar table.
    pub fn with_string<T>(&self, name: &str, read: impl FnOnce(&str) -> T) -> Option<T> {
        let values = self.values.read().expect("cvars read lock");
        values.get(name).map(|value| read(value))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.values
            .read()
            .expect("cvars read lock")
            .contains_key(name)
    }

    fn static_def(name: &str) -> Option<&'static CvarDef> {
        inventory::iter::<CvarDef>().find(|d| d.name == name)
    }

    pub fn print_query(&self, name: &str) -> bool {
        let value = match self.get_string(name) {
            Some(v) => v,
            None => return false,
        };
        if let Some(def) = Self::static_def(name) {
            if def.default.is_empty() {
                println!("\"{}\" is \"{}\"", name, value);
            } else {
                println!("\"{}\" is \"{}\" ( \"{}\" )", name, value, def.default);
            }
            if !def.desc.is_empty() {
                println!("{}", def.desc);
            }
        } else {
            println!("\"{}\" is \"{}\"", name, value);
        }
        log::info!(target: "console", "cvar query: {name} = {value}");
        true
    }

    pub fn get_f32(&self, name: &str) -> Option<f32> {
        self.values
            .read()
            .expect("cvars read lock")
            .get(name)?
            .parse()
            .ok()
    }

    pub fn get_usize(&self, name: &str) -> Option<usize> {
        self.values
            .read()
            .expect("cvars read lock")
            .get(name)?
            .parse()
            .ok()
    }

    pub fn get_bool(&self, name: &str) -> Option<bool> {
        let v = self
            .values
            .read()
            .expect("cvars read lock")
            .get(name)?
            .to_lowercase();
        match v.as_str() {
            "1" | "true" | "yes" | "on" => Some(true),
            "0" | "false" | "no" | "off" => Some(false),
            _ => None,
        }
    }

    pub fn get_f32_or(&self, name: &str, default: f32) -> f32 {
        self.get_f32(name).unwrap_or(default)
    }

    pub fn get_usize_or(&self, name: &str, default: usize) -> usize {
        self.get_usize(name).unwrap_or(default)
    }

    pub fn get_bool_or(&self, name: &str, default: bool) -> bool {
        self.get_bool(name).unwrap_or(default)
    }

    pub fn dump(&self) -> Vec<(String, String)> {
        let map = self.values.read().expect("cvars read lock");
        let mut list: Vec<_> = map.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        list.sort_by(|a, b| a.0.cmp(&b.0));
        list
    }

    /// Cvars carrying `mask` in their flags, sorted by name.
    pub fn dump_flagged(&self, mask: u32) -> Vec<(String, String)> {
        let values = self.values.read().expect("cvars read lock");
        let flags = self.flags.read().expect("cvars flags lock");
        let mut list: Vec<_> = values
            .iter()
            .filter(|(name, _)| flags.get(*name).copied().unwrap_or(0) & mask != 0)
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect();
        list.sort_by(|a, b| a.0.cmp(&b.0));
        list
    }
}

impl Default for CvarSystem {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flagged(cvar: &CvarSystem, name: &str) {
        *cvar
            .flags
            .write()
            .expect("cvars flags lock")
            .get_mut(name)
            .expect("cvar exists") = ARCHIVE;
    }

    #[test]
    fn archive_dump_lists_flagged_cvars() {
        let cvar = CvarSystem::new();
        cvar.set_or_create("sv_test_plain", "7");
        flagged(&cvar, "sv_test_plain");

        assert_eq!(
            cvar.dump_flagged(ARCHIVE),
            vec![("sv_test_plain".to_string(), "7".to_string())]
        );
    }

    #[test]
    fn register_creates_unknown_cvar_with_flags() {
        let cvar = CvarSystem::new();
        assert!(cvar.register("gl_test_new", "5", ARCHIVE));

        assert_eq!(cvar.get_string("gl_test_new").as_deref(), Some("5"));
        assert_eq!(cvar.flags_of("gl_test_new"), ARCHIVE);
        assert_eq!(
            cvar.dump_flagged(ARCHIVE),
            vec![("gl_test_new".to_string(), "5".to_string())]
        );
    }

    #[test]
    fn register_keeps_existing_value() {
        let cvar = CvarSystem::new();
        cvar.set_or_create("gl_test_set", "0.2");
        assert!(cvar.register("gl_test_set", "1.0", ARCHIVE));

        // The saved config's value wins over the declared default.
        assert_eq!(cvar.get_string("gl_test_set").as_deref(), Some("0.2"));
        assert_eq!(cvar.flags_of("gl_test_set"), ARCHIVE);
    }

    #[test]
    fn register_ors_flags_into_known_cvar() {
        let cvar = CvarSystem::new();
        assert!(cvar.register("gl_test_flags", "1", ARCHIVE));
        assert!(cvar.register("gl_test_flags", "1", RENDERINFO));

        assert_eq!(cvar.flags_of("gl_test_flags"), ARCHIVE | RENDERINFO);
        assert_eq!(cvar.get_string("gl_test_flags").as_deref(), Some("1"));
    }

    #[test]
    fn register_rejects_empty_name() {
        let cvar = CvarSystem::new();
        assert!(!cvar.register("", "1", ARCHIVE));
        assert!(!cvar.contains(""));
    }
}
