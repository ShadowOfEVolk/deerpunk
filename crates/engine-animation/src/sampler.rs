//! Clip sampler holding per-slot sampling contexts.

use std::ptr::NonNull;

use crate::animation::Animation;
use crate::error::AnimationError;
use crate::ffi;
use crate::pose::Pose;
use crate::skeleton::Skeleton;

/// Samples [`Animation`] clips into local-space [`Pose`] buffers.
///
/// The sampler owns one ozz sampling context per slot, created up front.
/// Contexts remember the previous frame's sampling state per slot, so
/// sampling a given clip through a stable slot keeps that cache warm;
/// alternating clips through the same slot stays correct but pays a full
/// re-decomposition each frame.
///
/// Clips are passed per call rather than bound to slots, so the sampler keeps
/// no animation pointers and cannot dangle.
pub struct Sampler {
    handle: NonNull<ffi::OzcSampler>,
    slots: usize,
    soa_count: usize,
}

// The sampling contexts are mutable scratch owned exclusively by the sampler;
// mutation is serialized by `&mut self` on the sample methods.
unsafe impl Send for Sampler {}
unsafe impl Sync for Sampler {}

impl Sampler {
    /// Creates a sampler with `slots` sampling contexts sized for animations
    /// of `skeleton`. Clips with more tracks than the skeleton's joints are
    /// rejected at sample time.
    pub fn new(skeleton: &Skeleton, slots: usize) -> Result<Self, AnimationError> {
        if slots == 0 {
            return Err(AnimationError::InvalidArgument);
        }
        Ok(Self {
            handle: ffi::sampler_create(skeleton.handle(), slots)?,
            slots,
            soa_count: skeleton.num_soa_joints(),
        })
    }

    pub fn slot_count(&self) -> usize {
        self.slots
    }

    /// Samples `animation` at `ratio` (unit interval [0, 1]) into a newly
    /// allocated [`Pose`]. Allocates per call; prefer [`Sampler::sample_into`]
    /// in per-frame code.
    pub fn sample(
        &mut self,
        slot: usize,
        animation: &Animation,
        ratio: f32,
    ) -> Result<Pose, AnimationError> {
        let mut pose = Pose::new(self.soa_count)?;
        self.sample_into(slot, animation, ratio, &mut pose)?;
        Ok(pose)
    }

    /// Samples `animation` at `ratio` (unit interval [0, 1]) into `out`.
    /// `out` must have at least the animation's SoA track count.
    pub fn sample_into(
        &mut self,
        slot: usize,
        animation: &Animation,
        ratio: f32,
        out: &mut Pose,
    ) -> Result<(), AnimationError> {
        if slot >= self.slots {
            return Err(AnimationError::InvalidArgument);
        }
        let soa_tracks = animation.num_tracks().div_ceil(4);
        if out.soa_count() < soa_tracks {
            return Err(AnimationError::InvalidArgument);
        }
        ffi::sampler_sample(
            self.handle,
            animation.handle(),
            slot,
            ratio,
            out.as_mut_f32(),
        )
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        // SAFETY: handle is owned, dropped exactly once, and never used again.
        unsafe { ffi::sampler_destroy(self.handle) };
    }
}

impl std::fmt::Debug for Sampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sampler")
            .field("slots", &self.slots)
            .finish()
    }
}
