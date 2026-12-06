//! Server-side replication bookkeeping: dirty tag + per-entity delta baseline.
//!
//! Both components are server-owned state of the prefab replication
//! ([`NetworkEntity`] stays the wire-facing marker). The dirty tag replaces the
//! former global dirty set; the baseline replaces the former `last_hot` /
//! `generation` maps — one component per bound entity instead of plain-struct
//! side tables.

use crate::components::NET_FIELDS_MAX;
use crate::network::field_path::{FieldValue, PropertyId};

/// Ignore sub-millimeter jitter on replicated transforms (20 Hz physics noise).
pub const REPL_VEC3_EPS: f32 = 0.002;

/// Tag: entity has replicated-field writes since the last server hot-delta
/// emit.
///
/// Added by the server's Flecs `OnSet` observer and the field-write choke
/// points ([`crate::network::field_apply`], property access); removed by the
/// server hot-delta system after the entity was compared against its
/// [`NetworkBaseline`]. Dormant entities keep the tag until they wake up.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetworkDirty {
    /// Flecs/FFI reject zero-sized components; value unused.
    pub _tag: u8,
}

impl NetworkDirty {
    pub const fn marker() -> Self {
        Self { _tag: 0 }
    }
}

/// Anchor for the `rep.destroy` sweep system: one synthetic server entity
/// carries this tag so the system's query matches exactly once per run even
/// while no [`NetworkEntity`] is alive — a query over net entities would stop
/// firing exactly when the last binding needs its client destroy broadcast.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetworkReplicationAnchor {
    /// Flecs/FFI reject zero-sized components; value unused.
    pub _tag: u8,
}

impl NetworkReplicationAnchor {
    pub const fn marker() -> Self {
        Self { _tag: 0 }
    }
}

/// Baseline entry value kinds.
const KIND_EMPTY: u8 = 0;
const KIND_VEC3: u8 = 1;
const KIND_QUAT: u8 = 2;
const KIND_U32: u8 = 3;
const KIND_U16: u8 = 4;
const KIND_U8: u8 = 5;
const KIND_ALWAYS_SEND: u8 = 6;

/// One hot-path slot of [`NetworkBaseline`]: the last value known sent.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaselineEntry {
    /// [`PropertyId`] of the hot path; `0` = slot empty.
    pub path: u32,
    /// Value kind (see the `KIND_*` constants).
    pub kind: u8,
    pub _pad: [u8; 3],
    /// `Vec3` xyz / `Quat` xyzw payload.
    pub vec: [f32; 4],
    /// `U32`/`U16`/`U8` payload (widened, matching `read_field`).
    pub num: u32,
}

impl Default for BaselineEntry {
    fn default() -> Self {
        Self {
            path: 0,
            kind: KIND_EMPTY,
            _pad: [0; 3],
            vec: [0.0; 4],
            num: 0,
        }
    }
}

impl BaselineEntry {
    /// Encode `value` for `path` into the POD baseline slot.
    ///
    /// `Str` / `Bytes` / `PrefabDefault` payloads do not fit the entry: they
    /// become `KIND_ALWAYS_SEND`, which only records that the path exists and
    /// compares as changed on every dirty emit (hot paths in current gamelib
    /// content are POD-only — string fields are cold).
    pub fn from_field_value(path: PropertyId, value: &FieldValue) -> Self {
        let mut entry = Self::default();
        entry.path = path.as_u32();
        match value {
            FieldValue::Vec3(v) => {
                entry.kind = KIND_VEC3;
                entry.vec = [v[0], v[1], v[2], 0.0];
            }
            FieldValue::Quat(v) => {
                entry.kind = KIND_QUAT;
                entry.vec = *v;
            }
            FieldValue::U32(v) => {
                entry.kind = KIND_U32;
                entry.num = *v;
            }
            _ => entry.kind = KIND_ALWAYS_SEND,
        }
        entry
    }

    /// Delta comparison against a freshly read field value.
    pub fn matches(&self, value: &FieldValue) -> bool {
        match (self.kind, value) {
            (KIND_VEC3, FieldValue::Vec3(v)) => {
                (self.vec[0] - v[0]).abs() <= REPL_VEC3_EPS
                    && (self.vec[1] - v[1]).abs() <= REPL_VEC3_EPS
                    && (self.vec[2] - v[2]).abs() <= REPL_VEC3_EPS
            }
            (KIND_QUAT, FieldValue::Quat(v)) => self.vec == *v,
            // `read_field` widens u16/u8 to `U32`; the widened kinds only
            // round-trip, they are never produced by `from_field_value`.
            (KIND_U32 | KIND_U16 | KIND_U8, FieldValue::U32(v)) => self.num == *v,
            _ => false,
        }
    }

    /// Reconstruct the stored value (`None` for empty and always-send slots).
    pub fn to_field_value(&self) -> Option<FieldValue> {
        match self.kind {
            KIND_VEC3 => Some(FieldValue::Vec3([self.vec[0], self.vec[1], self.vec[2]])),
            KIND_QUAT => Some(FieldValue::Quat(self.vec)),
            KIND_U32 => Some(FieldValue::U32(self.num)),
            KIND_U16 | KIND_U8 => Some(FieldValue::U32(self.num)),
            _ => None,
        }
    }
}

/// Server-side per-entity delta baseline: last hot values known sent
/// (`stream.in` / previous delta). Added on the first successful `stream.in`
/// and compared by the hot-delta system, so an entity with no baseline has
/// never streamed.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NetworkBaseline {
    /// Bumps on each `stream.in` for this net id (client anti-ghost check).
    pub generation: u8,
    /// Occupied prefix length of `entries`.
    pub count: u8,
    pub _pad: [u8; 2],
    pub entries: [BaselineEntry; NET_FIELDS_MAX],
}

impl Default for NetworkBaseline {
    fn default() -> Self {
        Self {
            generation: 0,
            count: 0,
            _pad: [0; 2],
            entries: [BaselineEntry::default(); NET_FIELDS_MAX],
        }
    }
}

impl NetworkBaseline {
    /// Entry recorded for `path`, if any.
    pub fn entry_for(&self, path: u32) -> Option<&BaselineEntry> {
        self.entries[..self.count as usize]
            .iter()
            .find(|e| e.path == path)
    }

    /// Insert or replace the entry for `entry.path`.
    pub fn upsert(&mut self, entry: BaselineEntry) {
        if let Some(slot) = self.entries[..self.count as usize]
            .iter_mut()
            .find(|e| e.path == entry.path)
        {
            *slot = entry;
            return;
        }
        let count = self.count as usize;
        if count < NET_FIELDS_MAX {
            self.entries[count] = entry;
            self.count += 1;
        } else {
            // `NetworkEntity::hot_paths` yields at most `NET_FIELDS_MAX`
            // paths, so a replication-driven upsert cannot overflow.
            self.entries[NET_FIELDS_MAX - 1] = entry;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// POD values round-trip through the entry and compare with the documented
    /// epsilon; non-POD payloads record as always-send and never match.
    #[test]
    fn baseline_entry_roundtrip_and_eq() {
        let pos = PropertyId::TRANSFORM_POSITION;
        let entry = BaselineEntry::from_field_value(pos, &FieldValue::Vec3([1.0, 2.0, 3.0]));
        assert_eq!(entry.kind, 1);
        assert_eq!(entry.vec, [1.0, 2.0, 3.0, 0.0]);
        match entry.to_field_value() {
            Some(FieldValue::Vec3(v)) => assert_eq!(v, [1.0, 2.0, 3.0], "roundtrip keeps the value"),
            other => panic!("expected Vec3 roundtrip, got {other:?}"),
        }
        assert!(
            entry.matches(&FieldValue::Vec3([1.0 + REPL_VEC3_EPS, 2.0, 3.0])),
            "vec3 compares with the replication epsilon"
        );
        assert!(
            !entry.matches(&FieldValue::Vec3([1.5, 2.0, 3.0])),
            "real movement must not match"
        );
        assert!(
            !entry.matches(&FieldValue::U32(1)),
            "kind mismatch never matches"
        );

        let rot = PropertyId::TRANSFORM_ROTATION;
        let quat = [0.0, 0.0, 0.0, 1.0];
        let entry = BaselineEntry::from_field_value(rot, &FieldValue::Quat(quat));
        assert_eq!(entry.kind, 2);
        match entry.to_field_value() {
            Some(FieldValue::Quat(v)) => assert_eq!(v, quat, "roundtrip keeps the value"),
            other => panic!("expected Quat roundtrip, got {other:?}"),
        }
        assert!(entry.matches(&FieldValue::Quat(quat)));
        assert!(!entry.matches(&FieldValue::Quat([0.1, 0.0, 0.0, 1.0])));

        let grounded = PropertyId::CHARACTER_CONTROLLER_GROUNDED;
        let entry = BaselineEntry::from_field_value(grounded, &FieldValue::U32(1));
        assert_eq!(entry.kind, 3);
        assert_eq!(entry.num, 1);
        match entry.to_field_value() {
            Some(FieldValue::U32(v)) => assert_eq!(v, 1, "roundtrip keeps the value"),
            other => panic!("expected U32 roundtrip, got {other:?}"),
        }
        assert!(entry.matches(&FieldValue::U32(1)));
        assert!(!entry.matches(&FieldValue::U32(2)));

        // Non-POD payloads: path recorded, comparison always "changed".
        for value in [
            FieldValue::PrefabDefault,
            FieldValue::Str("mesh.png".into()),
            FieldValue::Bytes(vec![1, 2, 3]),
        ] {
            let entry = BaselineEntry::from_field_value(pos, &value);
            assert_eq!(entry.kind, 6, "{value:?} must record as always-send");
            assert!(entry.to_field_value().is_none());
            assert!(!entry.matches(&value), "always-send re-sends on every emit");
        }

        let empty = BaselineEntry::default();
        assert_eq!(empty.kind, 0);
        assert!(empty.to_field_value().is_none());
        assert!(
            !empty.matches(&FieldValue::U32(0)),
            "empty slot never matches"
        );
    }

    /// `upsert` replaces in place and appends new paths up to the hot-field cap.
    #[test]
    fn baseline_upsert_replaces_then_appends() {
        let mut baseline = NetworkBaseline::default();
        let a = PropertyId::TRANSFORM_POSITION;
        let b = PropertyId::TRANSFORM_ROTATION;

        baseline.upsert(BaselineEntry::from_field_value(
            a,
            &FieldValue::Vec3([1.0; 3]),
        ));
        baseline.upsert(BaselineEntry::from_field_value(
            b,
            &FieldValue::Quat([0.0; 4]),
        ));
        assert_eq!(baseline.count, 2);
        assert!(baseline
            .entry_for(a.as_u32())
            .unwrap()
            .matches(&FieldValue::Vec3([1.0; 3])));

        baseline.upsert(BaselineEntry::from_field_value(
            a,
            &FieldValue::Vec3([9.0; 3]),
        ));
        assert_eq!(baseline.count, 2, "replace keeps the slot count");
        assert!(baseline
            .entry_for(a.as_u32())
            .unwrap()
            .matches(&FieldValue::Vec3([9.0; 3])));
        assert!(baseline
            .entry_for(b.as_u32())
            .unwrap()
            .matches(&FieldValue::Quat([0.0; 4])));
    }
}
