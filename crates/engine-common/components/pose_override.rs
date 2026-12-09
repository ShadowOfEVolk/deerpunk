//! Additive pose layer input. A game system computes additive rotations from
//! its `AnimParams` (or anything else) each frame and writes this component
//! on the animated entity; the client animation system blends it onto the
//! sampled local pose before the world transform composition. The engine
//! stores and applies it — there are no look/aim semantics here.

/// Fixed inline capacity: one layer per driven bone group (head, spine,
/// arms, ...) fits with room to spare.
pub const POSE_OVERRIDE_MAX: usize = 16;

/// One additive rotation on one skeleton joint.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseOverrideEntry {
    /// Target joint index in skeleton (palette) order. Out-of-range joints
    /// are skipped on apply.
    pub bone: u32,
    /// Blend weight, clamped to `[0, 1]` on apply (`0` = no effect).
    pub weight: f32,
    /// Additive local rotation, applied as `delta × sampled` (delta acts in
    /// the parent frame, after the clip's local rotation) — scaled by
    /// `weight` through slerp from identity.
    pub rotation: glam::Quat,
}

impl Default for PoseOverrideEntry {
    fn default() -> Self {
        Self {
            bone: 0,
            weight: 0.0,
            rotation: glam::Quat::IDENTITY,
        }
    }
}

/// Per-entity additive pose layer. POD: game libraries keep it on the
/// entity through `v1:client_world:set` (register the component name
/// `PoseOverride` first, with this type's size/align). Entities without the
/// component sample their clips untouched.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseOverride {
    /// Additive entries; only `[0..count]` are applied (count is clamped to
    /// [`POSE_OVERRIDE_MAX`]).
    pub entries: [PoseOverrideEntry; POSE_OVERRIDE_MAX],
    /// Valid entries.
    pub count: u32,
}

impl Default for PoseOverride {
    fn default() -> Self {
        Self {
            entries: [PoseOverrideEntry::default(); POSE_OVERRIDE_MAX],
            count: 0,
        }
    }
}

impl PoseOverride {
    /// Clears the layer (the animation system then samples untouched).
    pub fn clear(&mut self) {
        self.count = 0;
    }

    /// Appends one additive rotation; returns `false` (and drops it) when
    /// the fixed capacity is full.
    pub fn push(&mut self, bone: u32, rotation: glam::Quat, weight: f32) -> bool {
        let count = (self.count as usize).min(POSE_OVERRIDE_MAX);
        if count >= POSE_OVERRIDE_MAX {
            return false;
        }
        self.entries[count] = PoseOverrideEntry {
            bone,
            weight,
            rotation,
        };
        self.count = count as u32 + 1;
        true
    }

    /// True when nothing would be applied.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

// Layout pins (alignment-agnostic — glam builds differ in Quat alignment,
// and the size/align itself is hashed into the ABI fingerprint anyway):
// count must directly follow the fixed entry array.
const _: () = assert!(std::mem::offset_of!(PoseOverrideEntry, bone) == 0);
const _: () = assert!(std::mem::offset_of!(PoseOverrideEntry, weight) == 4);
const _: () = assert!(std::mem::offset_of!(PoseOverride, entries) == 0);
const _: () = assert!(
    std::mem::offset_of!(PoseOverride, count)
        == std::mem::size_of::<[PoseOverrideEntry; POSE_OVERRIDE_MAX]>()
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_clear_roundtrip() {
        let mut o = PoseOverride::default();
        assert!(o.is_empty());
        assert!(o.push(3, glam::Quat::IDENTITY, 0.5));
        assert_eq!(o.count, 1);
        assert_eq!(o.entries[0].bone, 3);
        assert_eq!(o.entries[0].weight, 0.5);
        o.clear();
        assert_eq!(o.count, 0);
    }

    #[test]
    fn capacity_is_fixed() {
        let mut o = PoseOverride::default();
        for bone in 0..POSE_OVERRIDE_MAX as u32 {
            assert!(o.push(bone, glam::Quat::IDENTITY, 1.0));
        }
        assert!(!o.push(99, glam::Quat::IDENTITY, 1.0), "full layer drops");
        assert_eq!(o.count as usize, POSE_OVERRIDE_MAX);
    }
}
