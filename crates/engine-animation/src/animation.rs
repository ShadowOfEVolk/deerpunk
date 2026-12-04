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
