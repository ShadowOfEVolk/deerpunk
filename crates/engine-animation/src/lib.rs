//! Skeletal animation runtime over the vendored ozz-animation C++ library.
//!
//! Pipeline: the offline ozz tools (`examples/showcase/tools/ozz_import.sh`)
//! convert glTF into `.ozz` archives; this crate loads those archives from
//! memory ([`Skeleton`], [`Animation`]), samples clips ([`Sampler`]), blends
//! poses ([`blend`]) and computes model-space matrices ([`local_to_model`]).
//!
//! Conventions:
//! - Local-space poses are SoA buffers ([`Pose`]): one element per 4 joints,
//!   40 f32 each - translation (3 lanes), rotation quaternion (4 lanes),
//!   scale (3 lanes), each lane holding the same component of 4 joints.
//!   Buffers are 16-byte aligned because ozz's SIMD types are.
//! - Model-space matrices are `glam::Mat4` in ozz/glam's shared column-major
//!   layout, directly usable as skinning matrices (see the crate README for
//!   the mapping onto the renderer's bone buffers).
//! - Resource types are `Send + Sync`; sampling mutates the sampler's
//!   contexts, so [`Sampler::sample_into`] takes `&mut self`.

mod animation;
mod error;
mod ffi;
mod pose;
mod sampler;
mod skeleton;

pub use animation::Animation;
pub use error::AnimationError;
pub use ffi::KEY_ELEMENT_F32;
pub use pose::{
    blend, get_joint_rotation, local_to_model, set_joint_rotation, BlendLayer, Pose,
    SOA_ELEMENT_F32,
};
pub use sampler::Sampler;
pub use skeleton::Skeleton;
