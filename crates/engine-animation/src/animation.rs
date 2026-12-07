//! Owned handle over a deserialized `ozz::animation::Animation`.

use std::ptr::NonNull;

use crate::error::AnimationError;
use crate::ffi;

/// One animation clip: duration, track count and name, loaded from the
/// `.ozz` clip archive produced by the offline ozz tools.
pub struct Animation {
    handle: NonNull<ffi::OzcAnimation>,
}

// The C++ animation is immutable through this API and touched only through
// shared references.
unsafe impl Send for Animation {}
unsafe impl Sync for Animation {}

impl Animation {
    /// Deserializes a clip from an in-memory `.ozz` archive.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AnimationError> {
        Ok(Self {
            handle: ffi::animation_load(bytes)?,
        })
    }

    /// Builds a clip at runtime from raw per-track keyframes instead of an
    /// `.ozz` archive. `keys` holds flat records of 12 f32 lanes (see
    /// `ozz_c.h`): track index (i32), time, translation xyz, rotation
    /// quaternion xyzw, scale xyz. Keys may arrive in any order (grouped by
    /// track internally), but per-track times must be strictly ascending;
    /// tracks without keys get identity keys (ozz semantics). `duration` is
    /// clamped up to the last key time - read the effective value with
    /// [`Animation::duration`]. `track_count` is the number of tracks, at
    /// most ozz's `kMaxJoints` (1024).
    pub fn build(duration: f32, track_count: usize, keys: &[f32]) -> Result<Self, AnimationError> {
        Ok(Self {
            handle: ffi::animation_build(duration, track_count, keys)?,
        })
    }

    pub(crate) fn handle(&self) -> NonNull<ffi::OzcAnimation> {
        self.handle
    }

    /// Clip duration in seconds.
    pub fn duration(&self) -> f32 {
        ffi::animation_duration(self.handle)
    }

    /// Number of joint tracks (one per animated joint).
    pub fn num_tracks(&self) -> usize {
        ffi::animation_num_tracks(self.handle)
    }

    /// Clip name recorded by the importer, or `""` when unnamed.
    pub fn name(&self) -> &str {
        ffi::animation_name(self.handle).unwrap_or("")
    }
}

impl Drop for Animation {
    fn drop(&mut self) {
        // SAFETY: handle is owned, dropped exactly once, and never used again.
        unsafe { ffi::animation_destroy(self.handle) };
    }
}

impl std::fmt::Debug for Animation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Animation")
            .field("name", &self.name())
            .field("duration", &self.duration())
            .field("num_tracks", &self.num_tracks())
            .finish()
    }
}
