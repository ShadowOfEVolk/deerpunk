//! Terrain splat slots: one bind family per splat material.
//!
//! Terrain splat scene slots carry [`SHADER_TERRAIN_SPLAT`] as their shader id
//! and a [`FAMILY_TERRAIN`] family whose key is an id interned from the slot's
//! [`TerrainSplatMaterial`] textures. Each family draws with the built-in
//! `terrain_splat` pass — its private group 1 binds the material's four layer
//! textures + splat map (plain `texture_2d` views, not material texture
//! pages) + a linear sampler.

use std::collections::HashMap;

use deerpunk_engine_common::MeshTexture;

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::gpu_scene::{family_key, FAMILY_TERRAIN};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};

use super::super::Renderer;

/// Bind identity of one splat material: the five texture slots its group 1
/// binds. Sun / ambient live in the material component, not in the binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TerrainSplatKey {
    pub layers: [MeshTexture; 4],
    pub splat_map: MeshTexture,
}

/// Interns splat materials into the `u32` family keys scene slots carry. The
/// renderer consumes newly interned keys to build the families' bind groups.
#[derive(Debug, Default)]
pub struct TerrainFamilies {
    ids: HashMap<TerrainSplatKey, u32>,
    next: u32,
    /// Families interned since the last [`Self::take_new`] (family key → textures).
    new: Vec<(u32, TerrainSplatKey)>,
}

impl TerrainFamilies {
    /// Family key of `key`, interning it on first use.
    pub fn intern(&mut self, key: TerrainSplatKey) -> u32 {
        if let Some(&id) = self.ids.get(&key) {
            return FAMILY_TERRAIN | id;
        }
        let id = self.next;
        self.next += 1;
        self.ids.insert(key, id);
        self.new.push((id, key));
        FAMILY_TERRAIN | id
    }

    /// Families registered since the last call (family key → textures); the
    /// renderer builds their bind groups from it.
    pub fn take_new(&mut self) -> Vec<(u32, TerrainSplatKey)> {
        std::mem::take(&mut self.new)
    }

    /// Textures of an interned family.
    pub fn key(&self, family: u32) -> Option<TerrainSplatKey> {
        self.ids
            .iter()
            .find(|(_, &id)| FAMILY_TERRAIN | id == family)
            .map(|(key, _)| *key)
    }
}

impl Renderer {
    /// Learn the textures of newly interned terrain families (`SceneSync`
    /// reports them through the registry this owns).
    pub(in crate::renderer) fn absorb_terrain_families(&mut self) {
        for (family, key) in self.terrain_families.take_new() {
            self.terrain_splat_keys.insert(family_key(family), key);
        }
    }

    /// The terrain splat pipeline (built-in `terrain_splat` pass): plain
    /// position/normal/uv vertices, opaque, group 1 = the splat bind group.
    pub(in crate::renderer) fn ensure_terrain_splat_pipeline(
        &mut self,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        if !self.terrain_splat_pipelines.contains_key(&format) {
            let shader = self
                .gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("terrain_splat"),
                    source: wgpu::ShaderSource::Wgsl(self.shaders.terrain_splat.clone().into()),
                });
            let layout_spec = deerpunk_engine_common::material::VertexLayoutSpec::legacy_basic();
            let vertex_buf_layout = wgpu::VertexBufferLayout {
                array_stride: layout_spec.stride as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &super::mesh::mesh_vertex_attributes(&layout_spec),
            };
            let p = self
                .gpu
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("terrain splat pipeline"),
                    layout: Some(&self.terrain_splat_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        buffers: &[Some(vertex_buf_layout)],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: Some(wgpu::Face::Back),
                        polygon_mode: if self.wireframe {
                            wgpu::PolygonMode::Line
                        } else {
                            wgpu::PolygonMode::Fill
                        },
                        unclipped_depth: false,
                        conservative: false,
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: crate::renderer::DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        // Draws over the depth prepass: coplanar splat
                        // surfaces pass at their own depth.
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });
            self.terrain_splat_pipelines.insert(format, p);
        }
        self.terrain_splat_pipelines.get(&format).unwrap()
    }

    /// Depth-only variant of the splat pipeline for the occlusion prepass:
    /// same vertex stage and primitive state, no color targets, fragment
    /// stage kept only when the splat WGSL `discard`s (detected the same way
    /// as registry shaders). No color target ⇒ no format in the cache key.
    pub(in crate::renderer) fn ensure_terrain_splat_depth_pipeline(
        &mut self,
    ) -> &wgpu::RenderPipeline {
        if self.terrain_splat_depth_pipeline.is_none() {
            self.terrain_splat_depth_pipeline =
                Some(self.build_terrain_splat_depth_pipeline(false));
        }
        self.terrain_splat_depth_pipeline.as_ref().unwrap()
    }

    /// The same for the geometry prepass (`r_gbuffer 1`): the splat WGSL
    /// never writes the G-buffer outputs, so the two colour targets ride
    /// along write-masked off — every pipeline of the pass must declare the
    /// pass's attachments. The splat shader has no `DEERPUNK_GBUFFER`
    /// variant (it is engine-internal, not a registry shader).
    pub(in crate::renderer) fn ensure_terrain_splat_gbuffer_pipeline(
        &mut self,
    ) -> &wgpu::RenderPipeline {
        if self.terrain_splat_gbuffer_pipeline.is_none() {
            self.terrain_splat_gbuffer_pipeline =
                Some(self.build_terrain_splat_depth_pipeline(true));
        }
        self.terrain_splat_gbuffer_pipeline.as_ref().unwrap()
    }

    fn build_terrain_splat_depth_pipeline(&self, gbuffer: bool) -> wgpu::RenderPipeline {
        let shader = self
            .gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("terrain_splat_depth"),
                source: wgpu::ShaderSource::Wgsl(self.shaders.terrain_splat.clone().into()),
            });
        // naga parse of a shader the material pipeline already compiles;
        // a failure keeps the fragment stage (safe: cutout semantics
        // unknown, no holes punched into depth).
        let fragment_discards = match naga::front::wgsl::parse_str(&self.shaders.terrain_splat) {
            Ok(module) => crate::shader_registry::module_fragment_discards(&module),
            Err(e) => {
                log::error!(
                    "[terrain] splat WGSL naga parse failed: {e:?} — keeping fragment stage in the depth prepass"
                );
                true
            }
        };
        let layout_spec = deerpunk_engine_common::material::VertexLayoutSpec::legacy_basic();
        let vertex_buf_layout = wgpu::VertexBufferLayout {
            array_stride: layout_spec.stride as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &super::mesh::mesh_vertex_attributes(&layout_spec),
        };
        // G-buffer pass: the two inert targets every pipeline of the pass
        // must declare. Depth-only pass: no targets at all.
        let inert_target = Some(wgpu::ColorTargetState {
            format: crate::renderer::GBUFFER_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::empty(),
        });
        let gbuffer_targets = [
            inert_target.clone(),
            inert_target,
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R8Uint,
                blend: None,
                write_mask: wgpu::ColorWrites::empty(),
            }),
        ];
        let targets: &[Option<wgpu::ColorTargetState>] =
            if gbuffer { &gbuffer_targets } else { &[] };
        // The fragment stage: the splat WGSL's own when it `discard`s (the
        // holes must survive both prepasses), else — in the G-buffer pass,
        // where every pipeline must declare the attachments — the empty
        // stub: wgpu reads a pipeline's colour targets from its fragment
        // state, and a plain depth-only splat must not run its shaded
        // fragment for nothing. Without discards in the depth-only pass
        // there is no fragment stage at all, as today.
        let fragment_wgsl: Option<&str> = if fragment_discards {
            Some(&self.shaders.terrain_splat)
        } else if gbuffer {
            Some(super::mesh::GBUFFER_STUB_FRAGMENT_WGSL)
        } else {
            None
        };
        let fragment_module = fragment_wgsl.map(|wgsl| {
            self.gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("terrain_splat_depth_fragment"),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                })
        });
        self.gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if gbuffer {
                    "terrain splat gbuffer pipeline"
                } else {
                    "terrain splat depth pipeline"
                }),
                layout: Some(&self.terrain_splat_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(vertex_buf_layout)],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: fragment_module.as_ref().map(|module| wgpu::FragmentState {
                    module,
                    entry_point: Some("fs_main"),
                    targets,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    polygon_mode: if self.wireframe {
                        wgpu::PolygonMode::Line
                    } else {
                        wgpu::PolygonMode::Fill
                    },
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: crate::renderer::DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    // Same as the registry depth pipelines: a few ULPs of
                    // positive bias keep the mesh pass's coplanar splat
                    // fragments from rejecting against prepass depth.
                    bias: wgpu::DepthBiasState {
                        constant: 8,
                        slope_scale: 8.0,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
    }

    fn invalidate_terrain_splat_bgs(&mut self, generation: u64) {
        // All cached families belong to a single pool generation.
        if self
            .terrain_splat_bgs
            .keys()
            .next()
            .is_some_and(|&(_, cached)| cached != generation)
        {
            self.terrain_splat_bgs.clear();
        }
    }

    /// Group 1 of one terrain family: the material's five splat texture views
    /// (colour slots) + a linear sampler. Cached per (family, pool
    /// generation); a slot whose texture was never uploaded draws the pool's
    /// default texture.
    pub(in crate::renderer) fn ensure_terrain_splat_bg(&mut self, family: u32) -> wgpu::BindGroup {
        let key_id = family_key(family);
        let generation = self.texture_pool.generation();
        let cache_key = (key_id, generation);
        if let Some(bg) = self.terrain_splat_bgs.get(&cache_key) {
            return bg.clone();
        }
        self.invalidate_terrain_splat_bgs(generation);
        let key = self.terrain_splat_keys.get(&key_id).copied();
        if key.is_none() {
            log::error!("[terrain] splat family {key_id} has no textures — drawing with defaults");
        }
        let slots: [u32; 5] = key.map_or([0; 5], |k| {
            [
                k.layers[0].0,
                k.layers[1].0,
                k.layers[2].0,
                k.layers[3].0,
                k.splat_map.0,
            ]
        });
        let pool = &self.texture_pool;
        let views: [Option<&wgpu::TextureView>; 5] = slots.map(|slot| {
            pool.texture_view(slot)
                // The pool's slot 0 is its default (white); a never-uploaded
                // slot draws with it.
                .or_else(|| pool.texture_view(0))
        });
        let entries: Vec<wgpu::BindGroupEntry> = views
            .into_iter()
            .enumerate()
            .map(|(binding, view)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: wgpu::BindingResource::TextureView(
                    view.expect("albedo pool slot 0 (default layer) exists"),
                ),
            })
            .chain([wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(&self.terrain_splat_sampler),
            }])
            .collect();
        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("terrain splat family bg"),
                layout: &self.terrain_splat_bg_layout,
                entries: &entries,
            });
        self.terrain_splat_bgs.insert(cache_key, bg.clone());
        bg
    }
}

/// The terrain-splat provider feature. The splat pipelines/bind groups and
/// the family interning live on the renderer (the family table is written by
/// the scene sync outside the frame); the provider's `prepare` runs where
/// `upload_prep` used to absorb new families: SceneSync may have interned
/// new terrain families during this frame's extract — learn their textures
/// before the mesh pass draws them.
pub(crate) struct TerrainSplatFeature;

impl RenderFeature for TerrainSplatFeature {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::TERRAIN_SPLAT;

    fn prepare(r: &mut Renderer, _ctx: &mut FrameCtx<'_>) {
        r.invalidate_terrain_splat_bgs(r.texture_pool.generation());
        r.absorb_terrain_families();
    }

    fn enabled(_pass: ForwardPass, _r: &Renderer, _ctx: &FrameCtx<'_>) -> bool {
        // No passes: the executor never asks.
        false
    }

    fn encode(
        _pass: ForwardPass,
        _r: &mut Renderer,
        _ctx: &mut FrameCtx<'_>,
        _enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        // No passes: nothing to encode (the token proves the executor called).
    }
}
