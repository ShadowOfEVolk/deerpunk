//! Host-lifetime names shared by engine systems and game libraries.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::{Arc, RwLock};

/// Bound individual names before reading bytes across MethodDB.
pub const MAX_NAME_BYTES: usize = 4096;
const MAX_NAMES: usize = 1 << 20;
const MAX_TEXT_BYTES: usize = 64 << 20;

/// A name in one running host. Never save or replicate this number: other
/// processes can register the same names in a different order. Zero is absent.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct StringId(NonZeroU32);

impl StringId {
    /// Decode a handle. Only resolution can establish membership in this host.
    pub fn from_raw(raw: u32) -> Option<Self> {
        NonZeroU32::new(raw).map(Self)
    }

    pub fn raw(self) -> u32 {
        self.0.get()
    }
}

#[derive(Default)]
struct Names {
    ids: HashMap<Arc<str>, StringId>,
    strings: Vec<Arc<str>>,
    text_bytes: usize,
}

/// One append-only pool per host, shared with the simulation thread. Every
/// distinct spelling owns one immutable byte allocation until host shutdown.
/// Use for bounded vocabularies, not messages, dynamic labels or player input.
#[derive(Default)]
pub struct StringPool(RwLock<Names>);

impl StringPool {
    /// Register an exact, case-sensitive UTF-8 name. Returns `None` for names
    /// over 4096 bytes or when a new entry would exceed 1M names / 64 MiB of text.
    pub fn intern(&self, text: &str) -> Option<StringId> {
        if text.len() > MAX_NAME_BYTES {
            return None;
        }
        if let Some(id) = self.find(text) {
            return Some(id);
        }
        let mut names = self.0.write().expect("string pool poisoned");
        // Another writer may have added this name while we switched locks.
        if let Some(&id) = names.ids.get(text) {
            return Some(id);
        }
        if names.strings.len() >= MAX_NAMES || names.text_bytes + text.len() > MAX_TEXT_BYTES {
            return None;
        }
        let id = StringId::from_raw(names.strings.len() as u32 + 1)?;
        let text: Arc<str> = text.into();
        names.text_bytes += text.len();
        names.ids.insert(Arc::clone(&text), id);
        names.strings.push(text);
        Some(id)
    }

    /// Query without retaining a miss. Prefer this for external input.
    pub fn find(&self, text: &str) -> Option<StringId> {
        if text.len() > MAX_NAME_BYTES {
            return None;
        }
        self.0
            .read()
            .expect("string pool poisoned")
            .ids
            .get(text)
            .copied()
    }

    /// Share the original allocation without holding a lock during its use.
    pub fn resolve(&self, id: StringId) -> Option<Arc<str>> {
        self.0
            .read()
            .expect("string pool poisoned")
            .strings
            .get((id.raw() - 1) as usize)
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn racing_registrations_keep_one_handle_and_allocation() {
        let pool = StringPool::default();
        let barrier = std::sync::Barrier::new(4);
        let entries = std::thread::scope(|scope| {
            let jobs = std::array::from_fn::<_, 4, _>(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    let key = pool.intern("torch\0λ").unwrap();
                    (key, pool.resolve(key).unwrap())
                })
            });
            jobs.map(|job| job.join().unwrap())
        });
        for (id, name) in &entries {
            assert_eq!(*id, entries[0].0);
            assert!(Arc::ptr_eq(name, &entries[0].1));
        }
        assert_eq!(pool.find("Torch\0λ"), None);
        assert_eq!(pool.intern(&"x".repeat(MAX_NAME_BYTES + 1)), None);
        assert_eq!(pool.intern("").unwrap().raw(), 2);
        assert_eq!(pool.resolve(StringId::from_raw(u32::MAX).unwrap()), None);
    }
}
