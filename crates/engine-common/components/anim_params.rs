//! Generic named scalar parameters for animation drivers. The engine only
//! provides storage: game systems write values (keyed by hashed names) each
//! frame and their pose drivers read them back by name hash. Nothing here
//! drives anything by itself — see `PoseOverride` for the engine-applied
//! additive pose layer.

/// Fixed inline capacity. Enough for every driver input a character needs
/// (look pitch/yaw, speed, grounded, duck, blend weights, ...) in one POD
/// block; a parameter that does not fit is a game-side design problem, not
/// a reason to make the component heap-shaped.
pub const ANIM_PARAMS_MAX: usize = 16;

/// 64-bit FNV-1a of a parameter name — the key space of [`AnimParams`].
/// Games hash names once (ideally at startup) and store the keys; the
/// component itself never sees strings, so it stays plain POD across the
/// host ⇄ gamelib FFI.
pub fn anim_param_key(name: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Named scalar parameters on an animated entity. POD: game libraries keep
/// it on the entity through `v1:client_world:set` (register the component
/// name `AnimParams` first, with this type's size/align). Keys are
/// [`anim_param_key`] hashes of game-side names; the engine treats them as
/// opaque.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimParams {
    /// Parameter keys in insertion order; only `[0..count]` are valid.
    pub keys: [u64; ANIM_PARAMS_MAX],
    /// Values, index-aligned with `keys`.
    pub values: [f32; ANIM_PARAMS_MAX],
    /// Valid entries; values above [`ANIM_PARAMS_MAX`] are clamped by
    /// `get`/`set`.
    pub count: u32,
}

impl Default for AnimParams {
    fn default() -> Self {
        Self {
            keys: [0; ANIM_PARAMS_MAX],
            values: [0.0; ANIM_PARAMS_MAX],
            count: 0,
        }
    }
}

impl AnimParams {
    /// Value stored for `key`, `None` when unset.
    pub fn get(&self, key: u64) -> Option<f32> {
        let count = (self.count as usize).min(ANIM_PARAMS_MAX);
        (0..count)
            .find(|&i| self.keys[i] == key)
            .map(|i| self.values[i])
    }

    /// Sets `key` to `value` (updates in place, appends when new). Returns
    /// `false` when the fixed table is full and the key is new — the write
    /// is dropped and the previous parameter set stays intact.
    pub fn set(&mut self, key: u64, value: f32) -> bool {
        let count = (self.count as usize).min(ANIM_PARAMS_MAX);
        if let Some(i) = (0..count).find(|&i| self.keys[i] == key) {
            self.values[i] = value;
            return true;
        }
        if count >= ANIM_PARAMS_MAX {
            return false;
        }
        self.keys[count] = key;
        self.values[count] = value;
        self.count = count as u32 + 1;
        true
    }
}

const _: () = assert!(std::mem::size_of::<AnimParams>() == 200);
const _: () = assert!(std::mem::align_of::<AnimParams>() == 8);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_get_roundtrip_and_full_table() {
        let mut p = AnimParams::default();
        assert_eq!(p.get(anim_param_key("speed")), None);
        let speed = anim_param_key("speed");
        let pitch = anim_param_key("look_pitch");
        assert!(p.set(speed, 220.0));
        assert!(p.set(pitch, 0.5));
        assert_eq!(p.get(speed), Some(220.0));
        assert_eq!(p.get(pitch), Some(0.5));
        // In-place update, no growth.
        assert!(p.set(speed, 30.0));
        assert_eq!(p.count, 2);
        assert_eq!(p.get(speed), Some(30.0));
        // Filling up: new keys append until ANIM_PARAMS_MAX, then drop.
        for i in 2..ANIM_PARAMS_MAX {
            assert!(p.set(i as u64, i as f32));
        }
        assert_eq!(p.count as usize, ANIM_PARAMS_MAX);
        assert!(!p.set(u64::MAX, 1.0), "full table drops new keys");
        assert_eq!(p.get(u64::MAX), None);
        assert_eq!(p.get(pitch), Some(0.5), "existing keys still update");
    }

    #[test]
    fn key_hash_is_stable_fnv1a64() {
        assert_eq!(anim_param_key("look_pitch"), anim_param_key("look_pitch"));
        assert_ne!(anim_param_key("look_pitch"), anim_param_key("look_yaw"));
        // FNV-1a 64 reference vector ("foobar" → 0x85944171f73967e8).
        assert_eq!(anim_param_key("foobar"), 0x8594_4171_f739_67e8);
    }
}
