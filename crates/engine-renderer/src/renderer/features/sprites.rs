//! Auto-split from `encode_frame` (frame graph pass).

use std::sync::Arc;

use deerpunk_engine_common::frame::{frame_height, frame_width};

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::{
    fit_sprite, sprite_cells, sprite_cols, sprite_slot_uv, Globals, GpuInstance, Renderer,
    SpriteSlot, SPRITE_ATLAS_MAX_SIZE, SPRITE_ATLAS_MIN_SIZE, SPRITE_CELL, TEX_FORMAT,
};
use crate::snapshot::{Instance, RenderSnapshot, TexSel};

/// The 3D sprite pass. Stateless per frame: the sprite atlas (growable —
/// starts at [`SPRITE_ATLAS_MIN_SIZE`]², doubles on demand), the pipelines
/// and the fonts are shared renderer infrastructure.
pub(crate) struct Sprites;

impl Renderer {
    /// Frame-graph pass `sprites_3d` (camera phase, `cam_pass::SPRITES_3D`).
    fn sprites_3d_pass(
        &mut self,
        ctx: &mut FrameCtx<'_>,
        encoder: &mut PassEncoder<'_>,
        pipeline: &wgpu::RenderPipeline,
    ) {
        // --- Pass 1: 3D scene (clear + draw) ---
        let gpu_insts = self.build_instances_from(&ctx.snapshot.instances);
        self.write_buffers(&gpu_insts, ctx.snapshot.view_proj);
        {
            ctx.draw_acc.note_pass();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("3d pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: ctx.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            ctx.draw_acc.note_pipeline();
            pass.set_pipeline(pipeline);
            ctx.draw_acc.note_bind();
            pass.set_bind_group(0, &self.globals_bg, &[]);
            Self::draw_batched(
                &mut pass,
                &ctx.snapshot.instances,
                &self.sprite_bg,
                &self.map_bg,
                &self.font_bg,
                ctx.draw_acc,
            );
        }
    }
}

impl Renderer {
    /// Allocate a cell for every not-yet-cached sprite of `snapshot` and
    /// upload its pixels. The atlas is growable: when it runs out of cells
    /// it doubles ([`SPRITE_ATLAS_MIN_SIZE`] → [`SPRITE_ATLAS_MAX_SIZE`],
    /// once per new sprite size class), copying the cached cells over; at
    /// the cap it falls back to the cache reset.
    pub(in crate::renderer) fn upload_sprites(&mut self, snapshot: &RenderSnapshot) {
        for inst in snapshot.instances.iter().chain(snapshot.hud.iter()) {
            let Some(sprite) = &inst.sprite else {
                continue;
            };
            let ptr = Arc::as_ptr(sprite) as usize;
            if self.atlas.contains_key(&ptr) {
                continue;
            }
            let cell = match self.free_cells.pop() {
                Some(cell) => cell,
                None => {
                    if self.sprite_atlas_size < SPRITE_ATLAS_MAX_SIZE {
                        let new_size = (self.sprite_atlas_size * 2).min(SPRITE_ATLAS_MAX_SIZE);
                        self.grow_sprite_atlas(new_size);
                    } else {
                        self.clear_atlas();
                    }
                    let Some(cell) = self.free_cells.pop() else {
                        // Still full (cap reached): draw the sprite
                        // transparent this frame.
                        continue;
                    };
                    cell
                }
            };
            let (w, h, data) = fit_sprite(sprite);
            let (cell_x, cell_y) = Self::sprite_cell_origin(cell, self.sprite_atlas_size);
            self.gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.sprite_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: cell_x,
                        y: cell_y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * w),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            self.atlas.insert(ptr, SpriteSlot { cell, w, h });
        }
    }

    /// Pixel origin of a cell in an atlas of `size` (row-major grid).
    fn sprite_cell_origin(cell: usize, atlas_size: u32) -> (u32, u32) {
        let cols = sprite_cols(atlas_size);
        (
            (cell as u32 % cols) * SPRITE_CELL,
            (cell as u32 / cols) * SPRITE_CELL,
        )
    }

    /// Double the atlas to `new_size` (which must exceed the current size):
    /// allocate the larger target, copy every cached cell's pixels to its
    /// new grid position, rebuild the bind group, release the old texture.
    /// Cell indices are preserved and UVs are re-derived from the new size
    /// at draw time ([`sprite_slot_uv`]) — cached slots can never go stale.
    /// Growth is rare (once per new sprite size class).
    pub(in crate::renderer) fn grow_sprite_atlas(&mut self, new_size: u32) {
        let old_size = self.sprite_atlas_size;
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sprite atlas"),
            size: wgpu::Extent3d {
                width: new_size,
                height: new_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TEX_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        if !self.atlas.is_empty() {
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("sprite atlas grow"),
                    });
            for slot in self.atlas.values() {
                let (sx, sy) = Self::sprite_cell_origin(slot.cell, old_size);
                let (dx, dy) = Self::sprite_cell_origin(slot.cell, new_size);
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.sprite_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: sx, y: sy, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: dx, y: dy, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: slot.w,
                        height: slot.h,
                        depth_or_array_layers: 1,
                    },
                );
            }
            let command = encoder.finish();
            self.gpu.queue.submit(Some(command));
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sprite_bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sprite bg"),
                layout: &self.tex_bg_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                    },
                ],
            });
        self.sprite_bg = sprite_bg;
        self.sprite_texture = texture;
        self.sprite_atlas_size = new_size;
        let used: std::collections::HashSet<usize> = self.atlas.keys().copied().collect();
        self.free_cells = (0..sprite_cells(new_size))
            .filter(|cell| !used.contains(cell))
            .collect();
        log::info!(
            "[sprite atlas] grown {old_size}x{old_size} -> {new_size}x{new_size} ({} sprites cached)",
            self.atlas.len()
        );
    }

    /// Drop the whole sprite cache. Everything re-uploads on the following
    /// frames; the atlas also drops back to the idle size, so a scene that
    /// briefly needed the grown allocation does not keep it alive.
    pub(in crate::renderer) fn clear_atlas(&mut self) {
        self.atlas.clear();
        let old_size = self.sprite_atlas_size;
        if old_size > SPRITE_ATLAS_MIN_SIZE {
            let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sprite atlas"),
                size: wgpu::Extent3d {
                    width: SPRITE_ATLAS_MIN_SIZE,
                    height: SPRITE_ATLAS_MIN_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: TEX_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let sprite_bg = self
                .gpu
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sprite bg"),
                    layout: &self.tex_bg_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                        },
                    ],
                });
            self.sprite_bg = sprite_bg;
            self.sprite_texture = texture;
            self.sprite_atlas_size = SPRITE_ATLAS_MIN_SIZE;
            log::info!(
                "[sprite atlas] shrunk {old_size}x{old_size} -> \
                 {SPRITE_ATLAS_MIN_SIZE}x{SPRITE_ATLAS_MIN_SIZE}"
            );
        }
        self.free_cells = (0..sprite_cells(self.sprite_atlas_size)).collect();
    }

    pub(in crate::renderer) fn build_instances_from(
        &self,
        instances: &[Instance],
    ) -> Vec<GpuInstance> {
        instances
            .iter()
            .map(|inst| {
                let uv = match (inst.tex, &inst.sprite) {
                    (TexSel::Sprite, Some(sprite)) => {
                        let ptr = Arc::as_ptr(sprite) as usize;
                        self.atlas
                            .get(&ptr)
                            .map(|slot| sprite_slot_uv(slot, self.sprite_atlas_size))
                            .unwrap_or([0.0, 0.0, 1.0, 1.0])
                    }
                    _ => inst.uv,
                };
                GpuInstance {
                    x: inst.x,
                    y: inst.y,
                    rot: inst.rot,
                    hw: inst.hw,
                    hh: inst.hh,
                    _pad0: [0.0; 3],
                    uv,
                    color: inst.color,
                    shape: inst.shape as u32,
                    _pad: [0; 3],
                }
            })
            .collect()
    }

    pub(in crate::renderer) fn write_buffers(
        &mut self,
        instances: &[GpuInstance],
        view_proj: [[f32; 4]; 4],
    ) {
        // Sprites render into the scene-sized HDR target.
        let (sw, sh) = self.scene_size();
        let globals = Globals {
            screen: [sw as f32, sh as f32],
            exposure: 1.0,
            tonemap_mode: 0.0,
            view_proj,
        };
        self.gpu
            .queue
            .write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));
        self.gpu
            .queue
            .write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(instances));
        crate::render_profile::note_upload(std::mem::size_of_val(instances) as u64);
    }

    pub(in crate::renderer) fn write_hud_buffers(
        &mut self,
        instances: &[GpuInstance],
        view_proj: [[f32; 4]; 4],
    ) {
        // HUD instances are authored in output pixels and draw at output
        // resolution (never into the scaled scene target).
        let globals = Globals {
            screen: [frame_width() as f32, frame_height() as f32],
            exposure: 1.0,
            tonemap_mode: 0.0,
            view_proj,
        };
        self.gpu
            .queue
            .write_buffer(&self.hud_globals_buf, 0, bytemuck::bytes_of(&globals));
        self.gpu
            .queue
            .write_buffer(&self.hud_instance_buf, 0, bytemuck::cast_slice(instances));
        crate::render_profile::note_upload(std::mem::size_of_val(instances) as u64);
    }

    pub(in crate::renderer) fn build_pipeline(
        &mut self,
        format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let shader = self
            .gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("shader"),
                source: wgpu::ShaderSource::Wgsl(self.shaders.sprite.clone().into()),
            });
        self.gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("main pipeline"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
    }
}

impl RenderFeature for Sprites {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::SPRITES;

    fn enabled(
        _pass: ForwardPass,
        _r: &Renderer,
        ctx: &crate::frame::context::FrameCtx<'_>,
    ) -> bool {
        !ctx.snapshot.instances.is_empty()
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        debug_assert_eq!(pass, ForwardPass::Sprites3d);
        let pipeline = ctx.sprite_pipeline.clone();
        r.sprites_3d_pass(ctx, enc, &pipeline);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The growth chain doubles from the idle size to the cap: 512² → 1024²
    /// → 2048² → 4096², and the cap is a true stop (doubling past it is
    /// clamped, never skipped).
    #[test]
    fn atlas_size_classes_double_to_the_cap() {
        let mut size = SPRITE_ATLAS_MIN_SIZE;
        let mut classes = vec![(size, sprite_cells(size))];
        while size < SPRITE_ATLAS_MAX_SIZE {
            size = (size * 2).min(SPRITE_ATLAS_MAX_SIZE);
            classes.push((size, sprite_cells(size)));
        }
        assert_eq!(
            classes,
            vec![(512, 9), (1024, 36), (2048, 144), (4096, 625)],
            "cell count grows ×4 per doubling (cols are floored to whole cells)"
        );
        assert_eq!(
            (size * 2).min(SPRITE_ATLAS_MAX_SIZE),
            SPRITE_ATLAS_MAX_SIZE,
            "a full atlas at the cap never grows past it"
        );
    }

    /// UV stability across growth: a slot's derived UV addresses exactly the
    /// pixel rect its cell holds, at every atlas size — so a growth (which
    /// keeps cell indices and re-derives UVs from the new size) can never
    /// leave stale normalized coordinates behind.
    #[test]
    fn slot_uv_tracks_the_atlas_resize() {
        let slot = SpriteSlot {
            cell: 4,
            w: 149,
            h: 118,
        };
        for size in [SPRITE_ATLAS_MIN_SIZE, 1024, 2048, SPRITE_ATLAS_MAX_SIZE] {
            let uv = sprite_slot_uv(&slot, size);
            let (px, py) = Renderer::sprite_cell_origin(slot.cell, size);
            let s = size as f32;
            assert_eq!((uv[0] * s).round() as u32, px, "min u at {size}px");
            assert_eq!((uv[1] * s).round() as u32, py, "min v at {size}px");
            assert_eq!(
                ((uv[2] - uv[0]) * s).round() as u32,
                slot.w,
                "u extent at {size}px"
            );
            assert_eq!(
                ((uv[3] - uv[1]) * s).round() as u32,
                slot.h,
                "v extent at {size}px"
            );
        }
    }

    /// Every cell of every size class lies fully inside the atlas square —
    /// uploads and growth copies can never write past the target edge.
    #[test]
    fn cell_origins_stay_inside_the_atlas() {
        for size in [SPRITE_ATLAS_MIN_SIZE, 1024, 2048, SPRITE_ATLAS_MAX_SIZE] {
            for cell in 0..sprite_cells(size) {
                let (x, y) = Renderer::sprite_cell_origin(cell, size);
                assert!(
                    x + SPRITE_CELL <= size && y + SPRITE_CELL <= size,
                    "cell {cell} at {size}px origin ({x}, {y}) overflows"
                );
            }
        }
    }
}
