use std::collections::HashMap;
use std::sync::{Once, RwLock};

pub use crate::cvar_def::{CvarDef, ARCHIVE, RENDERINFO};

/// Process-wide cvar table; safe to share across threads via [`Arc`] (values/flags use [`RwLock`]).
pub struct CvarSystem {
    init_once: Once,
    values: RwLock<HashMap<String, String>>,
    flags: RwLock<HashMap<String, u32>>,
    /// Queued CLI overrides; applied by [`CvarSystem::apply_overrides`] after
    /// configs exec so they win over values restored from `config.cfg`.
    overrides: RwLock<HashMap<String, String>>,
    /// Values a CLI override replaced (`name → pre-override value`; `None`
    /// when the override created the cvar). Session-scoped: archive writes
    /// (`dump_flagged`) emit the pre-override value so a CLI flag never leaks
    /// into `config.cfg` / `video.cfg`.
    applied_overrides: RwLock<HashMap<String, Option<String>>>,
}

impl CvarSystem {
    pub fn new() -> Self {
        Self {
            init_once: Once::new(),
            values: RwLock::new(HashMap::new()),
            flags: RwLock::new(HashMap::new()),
            overrides: RwLock::new(HashMap::new()),
            applied_overrides: RwLock::new(HashMap::new()),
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
        self.overrides
            .write()
            .expect("cvars overrides lock")
            .clear();
        self.applied_overrides
            .write()
            .expect("cvars applied overrides lock")
            .clear();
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

    /// Queue a value that must win over config files (e.g. from CLI args).
    /// Applied later by [`CvarSystem::apply_overrides`].
    pub fn queue_override(&self, name: &str, value: &str) {
        self.overrides
            .write()
            .expect("cvars overrides lock")
            .insert(name.to_string(), value.to_string());
    }

    /// Re-apply queued overrides. Call after configs / stuffcmds exec'd and
    /// just before consumers read the cvar (e.g. starting the inspector).
    ///
    /// The replaced value is remembered for the session: archive dumps emit
    /// it instead of the override, so `--inspector-port`-style flags never
    /// end up in `config.cfg` / `video.cfg`.
    pub fn apply_overrides(&self) {
        let pending = {
            let mut guard = self.overrides.write().expect("cvars overrides lock");
            std::mem::take(&mut *guard)
        };
        if pending.is_empty() {
            return;
        }
        {
            let mut values = self.values.write().expect("cvars write lock");
            let mut applied = self
                .applied_overrides
                .write()
                .expect("cvars applied overrides lock");
            for (name, value) in pending {
                // First override of this cvar wins the recorded pre-value; a
                // second queued override of the same name replaces the
                // runtime value but keeps the original archive value.
                applied
                    .entry(name.clone())
                    .or_insert_with(|| values.get(&name).cloned());
                values.insert(name, value);
            }
        }
        // Flags matter for archiving; a cvar the override created gets none.
        let names: Vec<String> = {
            self.applied_overrides
                .read()
                .expect("cvars applied overrides lock")
                .keys()
                .cloned()
                .collect()
        };
        let mut flags = self.flags.write().expect("cvars flags lock");
        for name in names {
            flags.entry(name).or_insert(0);
        }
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
        self.values
            .read()
            .expect("cvars read lock")
            .get(name)
            .cloned()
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

    /// Cvars carrying `mask` in their flags, sorted by name. A cvar whose
    /// current value came from a CLI override ([`Self::apply_overrides`])
    /// reports its pre-override value instead — the archive keeps what the
    /// user had, not what this session's command line forced. Cvars an
    /// override created are omitted entirely.
    pub fn dump_flagged(&self, mask: u32) -> Vec<(String, String)> {
        let values = self.values.read().expect("cvars read lock");
        let flags = self.flags.read().expect("cvars flags lock");
        let applied = self
            .applied_overrides
            .read()
            .expect("cvars applied overrides lock");
        let mut list: Vec<_> = values
            .iter()
            .filter(|(name, _)| flags.get(*name).copied().unwrap_or(0) & mask != 0)
            .filter_map(|(name, value)| match applied.get(name) {
                // The override created the cvar — nothing to archive.
                Some(None) => None,
                // Archive the value the override replaced.
                Some(pre) => pre.clone().map(|pre| (name.clone(), pre)),
                None => Some((name.clone(), value.clone())),
            })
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
    fn override_wins_at_runtime_but_archives_the_previous_value() {
        let cvar = CvarSystem::new();
        cvar.set_or_create("sv_test_port", "9000");
        flagged(&cvar, "sv_test_port");

        cvar.queue_override("sv_test_port", "9555");
        cvar.apply_overrides();

        // Runtime reads the override…
        assert_eq!(cvar.get_string("sv_test_port").as_deref(), Some("9555"));
        // …while the archive keeps the value the session replaced.
        assert_eq!(
            cvar.dump_flagged(ARCHIVE),
            vec![("sv_test_port".to_string(), "9000".to_string())]
        );
    }

    #[test]
    fn cvars_created_by_an_override_are_not_archived() {
        let cvar = CvarSystem::new();
        cvar.queue_override("sv_test_made_up", "1");
        cvar.apply_overrides();

        assert_eq!(cvar.get_string("sv_test_made_up").as_deref(), Some("1"));
        assert!(cvar.dump_flagged(ARCHIVE).is_empty());
    }

    #[test]
    fn archive_dump_without_overrides_is_unchanged() {
        let cvar = CvarSystem::new();
        cvar.set_or_create("sv_test_plain", "7");
        flagged(&cvar, "sv_test_plain");

        assert_eq!(
            cvar.dump_flagged(ARCHIVE),
            vec![("sv_test_plain".to_string(), "7".to_string())]
        );
    }
}
