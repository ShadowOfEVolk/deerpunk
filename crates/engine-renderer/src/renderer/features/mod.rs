//! GPU features. Each module owns one subsystem's resources and its render pass.
//! Child of [`crate::gpu`] so passes can use private [`super::super::Renderer`] fields.

pub mod ao;
pub mod bloom;
pub mod clustered_lights;
pub mod debug;
pub mod gbuffer;
pub mod gpu_cull;
pub mod hiz;
pub mod hud;
pub mod light_markers;
pub mod mesh;
pub mod particle_arena;
pub mod particles;
pub mod post;
pub mod prep;
pub mod shadow;
pub mod sky;
pub mod sprites;
pub mod surface;
pub mod terrain_splat;
pub mod texture_set;
pub mod transparent;
