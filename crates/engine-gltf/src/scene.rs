//! glTF document → loader-internal scene (no engine calls; spawning happens
//! in `lib.rs`). Pure phase: every output here is testable without a GPU.
//!
//! The parse runs as fixed-order work items — all materials, then all
//! primitives, then the node walk — through [`SceneParser`], so the staged
//! loader ([`crate::SceneLoad`]) can spend a few milliseconds per call on
//! it and stay interruptible between items.

use crate::error::GltfError;
use crate::material::{orm_passthrough, MaterialBuild, OrmComposer, ShaderKind};
use crate::options::GltfLoadOptions;
use crate::textures::{
    clamp_size, flip_normal_green, image_data_to_rgba, ImageSource, SharedImage,
};
use crate::vertex::{pack_primitive, pack_skinned_primitive, PackedPrimitive};
use deerpunk_engine_common::texture_image::{CompressedFormat, TextureImage};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

/// Engine texture arrays group textures of equal size into one array per
/// role; a role holds at most 8 distinct size classes
/// (`MAX_SIZE_CLASSES` in `engine-renderer/src/texture_array.rs`, enforced
/// there by `TextureArrayError::SizeClassLimit`).
pub(crate) const MAX_TEXTURE_SIZE_CLASSES: usize = 8;

/// Heuristic glTF candela → engine point-light intensity. The engine shader
/// multiplies by ~0.35 and windows the falloff (see `mesh.wgsl`), so 1000 cd
/// ≈ engine 1.0.
pub(crate) const LIGHT_INTENSITY_SCALE: f32 = 0.001;

/// Fallback falloff radius for point lights without a `range`
/// (world units, already scaled by [`GltfLoadOptions::scale`]).
pub(crate) const LIGHT_DEFAULT_RANGE: f32 = 25.0;

/// One glTF skin: the joint list (node indices, palette row order) and the
/// optional explicit skeleton root. The inverse-bind matrices are read here
/// (validated against the joint count); the bind-pose palette and, with
/// [`GltfLoadOptions::animations_dir`] set, the animation player consume
/// them in the engine stages.
pub(crate) struct ParsedSkin {
    /// Node indices of the joints, in palette-row order (`JOINTS_0` values
    /// index this list).
    pub joints: Vec<usize>,
    /// Explicit skeleton root node (`None` → implicit, unused in this
    /// stage).
    pub skeleton: Option<usize>,
    /// One column-major `Mat4` per joint (glTF `inverseBindMatrices`
    /// order); empty when the file has none — the bind pose then equals the
    /// node TRS and no `AnimationPlayer` can be attached.
    pub inverse_binds: Vec<glam::Mat4>,
}

/// Renderer bone-palette capacity (`MAX_GPU_BONES` in
/// `engine-renderer/src/bone_gpu.rs`, mirrored by the client pool's
/// `MAX_BONES`). A bigger skin cannot render correctly through the identity
/// palette and is refused instead of silently truncating.
pub(crate) const MAX_SKIN_JOINTS: usize = 128;

/// One glTF node → one entity (mesh on the first primitive, extra primitives
/// on child entities created at spawn time).
pub(crate) struct ParsedNode {
    /// Parsed index of the parent node; `None` → parent is the scene root.
    /// Preorder DFS guarantees a parent is parsed before its children.
    pub parent: Option<usize>,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    /// Indices into [`ParsedScene::primitives`].
    pub primitives: Vec<usize>,
    /// Index into [`ParsedScene::skins`] when the node carries a `skin`;
    /// its primitives then pack skinned vertices and spawn as
    /// `SkinnedMesh3D` entities.
    pub skin: Option<usize>,
    pub light: Option<ParsedLight>,
}

/// `KHR_lights_punctual` point light, converted to engine units.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ParsedLight {
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
}

pub(crate) struct ParsedPrimitive {
    pub packed: PackedPrimitive,
    pub material: Option<usize>,
    /// The primitive carries `JOINTS_0` / `WEIGHTS_0`: skinned vertex
    /// layout, routed to the skinned shader, spawned as `SkinnedMesh3D`.
    pub skinned: bool,
}

/// Distinct texture classes per role, for the engine array-class budget: a
/// class is a `(format, size)` pair — RGBA8 and block-compressed textures of
/// one size occupy separate array classes.
#[derive(Default)]
pub(crate) struct SizeSets {
    albedo: BTreeSet<(u32, u32, u32)>,
    normal: BTreeSet<(u32, u32, u32)>,
    orm: BTreeSet<(u32, u32, u32)>,
    emissive: BTreeSet<(u32, u32, u32)>,
}

/// Class-format tag of [`SizeSets`] entries: 0 = RGBA8, otherwise the
/// [`CompressedFormat`] discriminant.
fn class_tag(format: Option<CompressedFormat>) -> u32 {
    match format {
        None => 0,
        Some(format) => 1 + format as u32,
    }
}

fn class_tag_name(tag: u32) -> &'static str {
    match tag {
        0 => "rgba8",
        1 => CompressedFormat::Astc4x4.name(),
        _ => CompressedFormat::Bc7.name(),
    }
}

impl SizeSets {
    fn insert(
        &mut self,
        role: &'static str,
        format: Option<CompressedFormat>,
        dims: (u32, u32),
    ) -> Result<(), GltfError> {
        let set = match role {
            "albedo" => &mut self.albedo,
            "normal" => &mut self.normal,
            "emissive" => &mut self.emissive,
            _ => &mut self.orm,
        };
        let class = (class_tag(format), dims.0, dims.1);
        set.insert(class);
        if set.len() > MAX_TEXTURE_SIZE_CLASSES {
            let classes: Vec<String> = set
                .iter()
                .map(|(tag, w, h)| format!("{w}x{h} ({})", class_tag_name(*tag)))
                .collect();
            return Err(GltfError::EngineLimit(format!(
                "{role} textures span {} distinct classes ({}), the engine texture arrays \
                 hold at most {MAX_TEXTURE_SIZE_CLASSES} (format, size) classes per role \
                 (engine-renderer/src/texture_array.rs). Split the scene or set \
                 GltfLoadOptions::with_max_texture_size to collapse classes.",
                set.len(),
                classes.join(", ")
            )));
        }
        Ok(())
    }
}

pub(crate) struct ParsedScene {
    /// Preorder DFS: a parent is always at a lower index than its children.
    pub nodes: Vec<ParsedNode>,
    pub primitives: Vec<ParsedPrimitive>,
    pub materials: Vec<MaterialBuild>,
    /// Per material index: any primitive using it is skinned (the Materials
    /// engine stage builds the skinned-shader variant for those).
    pub material_skinned: Vec<bool>,
    pub skins: Vec<ParsedSkin>,
    /// `animations` entries the file carries — names in file order, for the
    /// `animations_dir` clip files (`<Name>.ozz`). Unnamed animations are
    /// skipped (there is no file name to map to).
    pub animations: usize,
    /// Names of the named animations, in file order.
    pub animation_names: Vec<String>,
    /// `(store key, payload)` — keys are `img{i}` / `nrm{i}` / `orm{i}`
    /// (passthrough) / `ormc{k}` (composed).
    pub images: Vec<(String, SharedImage)>,
    /// Non-fatal feature drops / approximations, logged once by `load_scene`.
    pub warnings: Vec<String>,
}

/// Owned, per-scene parse state: resolved-image caches keyed by glTF image
/// index, published store entries, ORM composer and the material /
/// primitive / node outputs. Lives in the caller (`SceneLoad`, and the
/// tests' `parse_all` driver); a [`SceneParser`] borrows it for one work
/// item at a time.
#[derive(Default)]
pub(crate) struct ParseState {
    warnings: Vec<String>,
    /// Resolved forms by glTF image index: decoded RGBA8 or preloaded KTX2
    /// blocks, plus the green-flipped normal-map forms.
    native: HashMap<usize, SharedImage>,
    flipped: HashMap<usize, SharedImage>,
    /// `(store key, payload)` — keys are `img{i}` / `nrm{i}` / `orm{i}`
    /// (passthrough) / `ormc{k}` (composed). Entries are shared `Arc`s; no
    /// payload is cloned on the load path.
    publish: Vec<(String, SharedImage)>,
    published: HashSet<String>,
    orm: OrmComposer,
    orm_next: u32,
    sizes: SizeSets,
    materials: Vec<MaterialBuild>,
    /// Parallel to `materials`: pushed `false` per parsed material, flipped
    /// by `parse_primitive` when a skinned primitive references it.
    material_skinned: Vec<bool>,
    primitives: Vec<ParsedPrimitive>,
    nodes: Vec<ParsedNode>,
    skins: Vec<ParsedSkin>,
    animation_names: Vec<String>,
}

/// Incremental glTF document parser: one work item per call, in a fixed
/// order — all materials, then all primitives, then the node walk. Pure
/// (no engine calls), so the CPU stages of a [`crate::SceneLoad`] are
/// testable without a GPU.
pub(crate) struct SceneParser<'a> {
    doc: &'a gltf::Document,
    buffers: &'a [gltf::buffer::Data],
    /// One slot per glTF image index: KTX2-preloaded or staged-decode.
    sources: &'a mut [Option<ImageSource>],
    opts: &'a GltfLoadOptions,
    state: &'a mut ParseState,
}

impl<'a> SceneParser<'a> {
    pub(crate) fn new(
        document: &'a gltf::Document,
        buffers: &'a [gltf::buffer::Data],
        sources: &'a mut [Option<ImageSource>],
        opts: &'a GltfLoadOptions,
        state: &'a mut ParseState,
    ) -> Self {
        Self {
            doc: document,
            buffers,
            sources,
            opts,
            state,
        }
    }

    /// Resolve (once) the shared form of image `idx`: a KTX2 payload used
    /// as-is, or the decoded RGBA form drained out of the staged decode.
    fn native_image(&mut self, idx: usize, role: &'static str) -> Result<SharedImage, GltfError> {
        if let Some(img) = self.state.native.get(&idx) {
            return Ok(Arc::clone(img));
        }
        let source = self
            .sources
            .get_mut(idx)
            .and_then(Option::take)
            .ok_or_else(|| {
                GltfError::Decode(format!(
                    "image {idx} referenced by a {role} texture is missing"
                ))
            })?;
        let label = format!("image {idx} ({role})");
        let image = match source {
            ImageSource::Ktx2(image) => {
                // Loader options that reshape pixels cannot apply to
                // pre-baked blocks; both would silently change the image.
                if role == "normal" && self.opts.flip_normal_green {
                    self.state.warnings.push(format!(
                        "{label}: flip_normal_green ignored for a KTX2 texture \
                         (blocks upload as-is)"
                    ));
                }
                if self.opts.max_texture_size != 0
                    && image.width.max(image.height) > self.opts.max_texture_size
                {
                    self.state.warnings.push(format!(
                        "{label}: {}x{} exceeds max_texture_size {}; KTX2 blocks are \
                         not resized",
                        image.width, image.height, self.opts.max_texture_size
                    ));
                }
                TextureImage::Compressed(image)
            }
            ImageSource::Decode(data) => TextureImage::Rgba(clamp_size(
                image_data_to_rgba(data, &label).map_err(GltfError::Decode)?,
                self.opts.max_texture_size,
            )),
        };
        let image: SharedImage = Arc::new(image);
        self.state.native.insert(idx, Arc::clone(&image));
        Ok(image)
    }

    /// Publish image `idx` under `key`; `flip` produces the normal-map form.
    /// Returns the key, the image dimensions and its class format (for the
    /// size-class budget).
    fn publish_image(
        &mut self,
        idx: usize,
        role: &'static str,
        prefix: &str,
        flip: bool,
    ) -> Result<(String, (u32, u32), Option<CompressedFormat>), GltfError> {
        let key = format!("{prefix}{idx}");
        let native = self.native_image(idx, role)?;
        let image = if flip {
            // KTX2 normal maps have no RGBA form to flip (`native_image`
            // warns); the blocks are published as-is.
            match native.as_ref() {
                TextureImage::Rgba(rgba) | TextureImage::RgbaLinear(rgba) => {
                    let flipped = self.state.flipped.entry(idx).or_insert_with(|| {
                        let mut flipped = rgba.clone();
                        flip_normal_green(&mut flipped);
                        Arc::new(TextureImage::Rgba(flipped))
                    });
                    Arc::clone(flipped)
                }
                TextureImage::Compressed(_) => native,
            }
        } else {
            native
        };
        let (dims, format) = match image.as_ref() {
            TextureImage::Rgba(rgba) | TextureImage::RgbaLinear(rgba) => {
                ((rgba.width, rgba.height), None)
            }
            TextureImage::Compressed(compressed) => (
                (compressed.width, compressed.height),
                Some(compressed.format),
            ),
        };
        if self.state.published.insert(key.clone()) {
            self.state.publish.push((key.clone(), image));
        }
        Ok((key, dims, format))
    }
}

/// Number of glTF materials — Geometry-stage work items.
pub(crate) fn material_count(document: &gltf::Document) -> usize {
    document.materials().count()
}

/// Number of glTF primitives over all meshes — Geometry-stage work items.
pub(crate) fn primitive_count(document: &gltf::Document) -> usize {
    document
        .meshes()
        .map(|mesh| mesh.primitives().count())
        .sum()
}

/// The `index`-th primitive over all meshes, with its mesh / primitive
/// indices (the parse errors name them). `index` must be below
/// [`primitive_count`].
fn primitive_at(
    document: &gltf::Document,
    index: usize,
) -> (usize, usize, gltf::mesh::Primitive<'_>) {
    let mut remaining = index;
    for (mesh_i, mesh) in document.meshes().enumerate() {
        let count = mesh.primitives().count();
        if remaining < count {
            let prim_i = remaining;
            let prim = mesh
                .primitives()
                .nth(prim_i)
                .expect("primitive index below the mesh's primitive count");
            return (mesh_i, prim_i, prim);
        }
        remaining -= count;
    }
    panic!("primitive index {index} beyond the document's primitives");
}

impl ParsedPrimitive {
    /// Moves the packed bytes out (the staged loader uploads one primitive
    /// per engine work item), leaving an empty primitive behind.
    pub(crate) fn take_packed(&mut self) -> PackedPrimitive {
        std::mem::replace(
            &mut self.packed,
            PackedPrimitive {
                vertex_bytes: Vec::new(),
                vertex_size: 0,
                indices: Vec::new(),
                max_joint: 0,
                bounds_min: [0.0; 3],
                bounds_max: [0.0; 3],
            },
        )
    }
}

impl<'a> SceneParser<'a> {
    /// Parse glTF material `index` (below [`material_count`]).
    pub(crate) fn parse_material(&mut self, mi: usize) -> Result<(), GltfError> {
        let doc: &gltf::Document = self.doc;
        let mat = doc
            .materials()
            .nth(mi)
            .expect("material index below the counted total");
        let name = mat
            .name()
            .map(|s| s.to_owned())
            .unwrap_or_else(|| format!("material{mi}"));
        let pbr = mat.pbr_metallic_roughness();
        let mut notes: Vec<String> = Vec::new();

        let kind = match mat.alpha_mode() {
            gltf::material::AlphaMode::Opaque => ShaderKind::Opaque,
            gltf::material::AlphaMode::Mask => ShaderKind::Mask,
            gltf::material::AlphaMode::Blend => ShaderKind::Blend,
        };
        let cutoff = mat.alpha_cutoff().unwrap_or(0.5);
        if kind == ShaderKind::Mask && (cutoff - 0.5).abs() > 1e-4 {
            notes.push(format!(
                "alphaCutoff {cutoff} dropped; the cut-out shader discards at a fixed 0.5"
            ));
        }

        let strength = mat.emissive_strength().unwrap_or(1.0) * self.opts.emissive_scale;
        let emission: [f32; 3] = mat.emissive_factor().map(|e| e * strength);
        if mat.unlit() {
            notes.push("KHR_materials_unlit: rendered as regular PBR".to_owned());
        }
        if mat.transmission().is_some() {
            notes.push("KHR_materials_transmission: glass rendered as alpha blend".to_owned());
        }
        if mat.specular().is_some() {
            notes.push("KHR_materials_specular: ignored (no specular support)".to_owned());
        }
        if mat.volume().is_some() {
            notes.push("KHR_materials_volume: ignored".to_owned());
        }
        if let Some(ior) = mat.ior() {
            if (ior - 1.5).abs() > 1e-4 {
                notes.push(format!("KHR_materials_ior {ior} ignored"));
            }
        }

        // Albedo + normal textures.
        let albedo = pbr
            .base_color_texture()
            .map(|info| {
                self.publish_image(
                    texture_source_index(&info.texture()),
                    "albedo",
                    "img",
                    false,
                )
            })
            .transpose()?;
        let normal = mat
            .normal_texture()
            .map(|nt| {
                if (nt.scale() - 1.0).abs() > 1e-4 {
                    notes.push(format!(
                        "normalTexture.scale {} dropped (the shader has no normal scale)",
                        nt.scale()
                    ));
                }
                texture_source_index(&nt.texture())
            })
            .map(|idx| self.publish_image(idx, "normal", "nrm", self.opts.flip_normal_green))
            .transpose()?;
        let emissive = mat
            .emissive_texture()
            .map(|et| {
                self.publish_image(
                    texture_source_index(&et.texture()),
                    "emissive",
                    "emi",
                    false,
                )
            })
            .transpose()?;

        // ORM: metallicRoughness (G/B) + occlusion (R) compose on the CPU.
        let (occ_idx, mr_idx) = orm_texture_indices(&mat);
        let metallic_factor = pbr.metallic_factor();
        let roughness_factor = pbr.roughness_factor();
        let occ_strength = mat.occlusion_texture().map_or(1.0, |ot| ot.strength());
        let (orm_key, orm_dims, orm_format) = if mr_idx.is_none() && occ_idx.is_none() {
            // No ORM sources: omit the prop; the shader falls back to the
            // `_Metallic` / `_Roughness` uniforms via the white-ORM trick.
            (None, None, None)
        } else if orm_passthrough(
            occ_idx,
            mr_idx,
            roughness_factor,
            metallic_factor,
            occ_strength,
        ) {
            // The source image already is engine ORM — reference it as-is.
            let idx = mr_idx.expect("passthrough requires a metallicRoughness image");
            let (key, dims, format) = self.publish_image(idx, "orm", "orm", false)?;
            (Some(key), Some(dims), format)
        } else {
            for idx in [mr_idx, occ_idx].into_iter().flatten() {
                self.native_image(idx, "orm")?;
            }
            let (key, composed) = self.state.orm.compose(
                &self.state.native,
                occ_idx,
                mr_idx,
                mr_idx,
                roughness_factor,
                metallic_factor,
                occ_strength,
                &mut self.state.orm_next,
            )?;
            let dims = match composed {
                Some(orm) => {
                    let dims = (orm.width(), orm.height());
                    self.state.publish.push((key.clone(), orm));
                    self.state.published.insert(key.clone());
                    dims
                }
                None => {
                    let src = mr_idx.or(occ_idx).expect("cached ORM has a source");
                    let native = self.native_image(src, "orm")?;
                    (native.width(), native.height())
                }
            };
            (Some(key), Some(dims), None)
        };

        // Texture-array size budget (per role, distinct (format, size)
        // classes).
        if let Some((_, dims, format)) = albedo {
            self.state.sizes.insert("albedo", format, dims)?;
        }
        if let Some((_, dims, format)) = normal {
            self.state.sizes.insert("normal", format, dims)?;
        }
        if let Some(dims) = orm_dims {
            self.state.sizes.insert("orm", orm_format, dims)?;
        }
        if let Some((_, dims, format)) = emissive {
            self.state.sizes.insert("emissive", format, dims)?;
        }

        self.state.material_skinned.push(false);
        self.state.materials.push(MaterialBuild {
            kind,
            name,
            base_color: pbr.base_color_factor(),
            metallic_factor,
            roughness_factor,
            emission,
            albedo_key: albedo.map(|(k, ..)| k),
            normal_key: normal.map(|(k, ..)| k),
            orm_key,
            emissive_key: emissive.map(|(k, ..)| k),
            double_sided: mat.double_sided(),
            notes,
        });
        Ok(())
    }

    /// Parse the `index`-th primitive over all meshes (below
    /// [`primitive_count`]).
    pub(crate) fn parse_primitive(&mut self, index: usize) -> Result<(), GltfError> {
        let doc: &gltf::Document = self.doc;
        let buffers: &[gltf::buffer::Data] = self.buffers;
        let (mesh_i, prim_i, prim) = primitive_at(doc, index);
        if prim.mode() != gltf::mesh::Mode::Triangles {
            return Err(GltfError::Unsupported {
                extensions: vec![format!(
                    "mesh {mesh_i} primitive {prim_i}: mode {:?} (only TRIANGLES is packed \
                     for the engine mesh layout)",
                    prim.mode()
                )],
            });
        }
        check_unhandled_attributes(&prim, &mut self.state.warnings);
        let reader = prim.reader(|buffer| buffers.get(buffer.index()).map(|b| b.0.as_slice()));
        let positions = reader
            .read_positions()
            .map(|r| r.collect::<Vec<_>>())
            .ok_or_else(|| {
                GltfError::Decode(format!("mesh {mesh_i} primitive {prim_i} has no POSITION"))
            })?;
        let vertex_count = positions.len();
        let normals = reader.read_normals().map(|r| r.collect::<Vec<_>>());
        let uvs = reader
            .read_tex_coords(0)
            .map(|r| r.into_f32().collect::<Vec<_>>());
        for (name, len) in [
            ("NORMAL", normals.as_ref().map(Vec::len)),
            ("TEXCOORD_0", uvs.as_ref().map(Vec::len)),
        ] {
            if let Some(len) = len {
                if len != vertex_count {
                    return Err(GltfError::Decode(format!(
                        "mesh {mesh_i} primitive {prim_i}: {name} count {len} != \
                         POSITION count {vertex_count}"
                    )));
                }
            }
        }
        // Indices are independent of the vertex count (they address it);
        // widen to u32 and validate in the same pass.
        let indices = match reader.read_indices() {
            Some(r) => {
                let mut idx = Vec::new();
                for i in r.into_u32() {
                    if i as usize >= vertex_count {
                        return Err(GltfError::Decode(format!(
                            "mesh {mesh_i} primitive {prim_i}: index {i} out of range \
                             (POSITION count {vertex_count})"
                        )));
                    }
                    idx.push(i);
                }
                if idx.len() % 3 != 0 {
                    return Err(GltfError::Decode(format!(
                        "mesh {mesh_i} primitive {prim_i}: index count {} is not a \
                         multiple of 3",
                        idx.len()
                    )));
                }
                Some(idx)
            }
            None => None,
        };

        // JOINTS_0 / WEIGHTS_0 make the primitive skinned: packed in the
        // 64-byte layout and routed to the skinned shader. The spec requires
        // them together; a half-skinned primitive is malformed.
        let joints = reader
            .read_joints(0)
            .map(|r| r.into_u16().collect::<Vec<[u16; 4]>>())
            .map(|j| {
                j.into_iter()
                    .map(|q| [q[0] as u32, q[1] as u32, q[2] as u32, q[3] as u32])
                    .collect::<Vec<[u32; 4]>>()
            });
        let weights = reader
            .read_weights(0)
            .map(|r| r.into_f32().collect::<Vec<[f32; 4]>>());
        let skinned = joints.is_some() || weights.is_some();
        if let Some(j) = &joints {
            if j.len() != vertex_count {
                return Err(GltfError::Decode(format!(
                    "mesh {mesh_i} primitive {prim_i}: JOINTS_0 count {} != \
                     POSITION count {vertex_count}",
                    j.len()
                )));
            }
        }
        if let Some(w) = &weights {
            if w.len() != vertex_count {
                return Err(GltfError::Decode(format!(
                    "mesh {mesh_i} primitive {prim_i}: WEIGHTS_0 count {} != \
                     POSITION count {vertex_count}",
                    w.len()
                )));
            }
        }
        let packed = match (joints, weights) {
            (Some(joints), Some(weights)) => {
                pack_skinned_primitive(positions, normals, uvs, joints, weights, indices)
            }
            (Some(_), None) => {
                return Err(GltfError::Decode(format!(
                    "mesh {mesh_i} primitive {prim_i}: JOINTS_0 without WEIGHTS_0 \
                     (the spec requires both for skinned primitives)"
                )));
            }
            (None, Some(_)) => {
                return Err(GltfError::Decode(format!(
                    "mesh {mesh_i} primitive {prim_i}: WEIGHTS_0 without JOINTS_0 \
                     (the spec requires both for skinned primitives)"
                )));
            }
            (None, None) => pack_primitive(positions, normals, uvs, indices),
        };
        let material = prim.material().index();
        if skinned {
            if let Some(mi) = material {
                self.state.material_skinned[mi] = true;
            }
        }
        self.state.primitives.push(ParsedPrimitive {
            packed,
            material,
            skinned,
        });
        Ok(())
    }

    /// Walk the default scene's nodes (preorder DFS, parents before
    /// children) and complete the parse.
    pub(crate) fn parse_nodes(&mut self) -> Result<(), GltfError> {
        let doc: &gltf::Document = self.doc;
        let buffers: &[gltf::buffer::Data] = self.buffers;

        // Skins first: the node walk references them by index. Joint values
        // in `JOINTS_0` index the skin's joint list, so their count bounds
        // every palette lookup; anything beyond the renderer's palette size
        // cannot render and is refused outright.
        for (si, skin) in doc.skins().enumerate() {
            let joints: Vec<usize> = skin.joints().map(|n| n.index()).collect();
            if joints.len() > MAX_SKIN_JOINTS {
                return Err(GltfError::EngineLimit(format!(
                    "skin {si} ({}) has {} joints; the renderer bone palette holds \
                     at most {MAX_SKIN_JOINTS} (engine-renderer/src/bone_gpu.rs)",
                    skin.name().unwrap_or("?"),
                    joints.len()
                )));
            }
            let inverse_binds = match skin.inverse_bind_matrices() {
                Some(ibm) => {
                    let count = ibm.count();
                    if count != joints.len() {
                        return Err(GltfError::Decode(format!(
                            "skin {si} ({}) has {} inverseBindMatrices for {} joints",
                            skin.name().unwrap_or("?"),
                            count,
                            joints.len()
                        )));
                    }
                    // glTF stores column-major mat4s — exactly glam's
                    // `from_cols_array` memory order.
                    let reader =
                        skin.reader(|buffer| buffers.get(buffer.index()).map(|b| b.0.as_slice()));
                    match reader.read_inverse_bind_matrices() {
                        Some(mats) => mats.map(|m| glam::Mat4::from_cols_array_2d(&m)).collect(),
                        None => {
                            return Err(GltfError::Decode(format!(
                                "skin {si} ({}) inverseBindMatrices accessor is unreadable",
                                skin.name().unwrap_or("?")
                            )));
                        }
                    }
                }
                None => {
                    self.state.warnings.push(format!(
                        "skin {si} ({}) has no inverseBindMatrices; assuming the file's \
                         bind pose equals the joint node transforms",
                        skin.name().unwrap_or("?")
                    ));
                    Vec::new()
                }
            };
            self.state.skins.push(ParsedSkin {
                joints,
                skeleton: skin.skeleton().map(|n| n.index()),
                inverse_binds,
            });
        }

        // Clip names for the `animations_dir` archive files; unnamed
        // animations cannot map to a `<Name>.ozz` file and are skipped.
        self.state.animation_names = doc
            .animations()
            .filter_map(|animation| animation.name().map(str::to_owned))
            .collect();

        // Primitive index lookup: mesh index → (base offset, count). The
        // primitive work items laid `primitives` out in exactly this order.
        let mut mesh_base: HashMap<usize, usize> = HashMap::new();
        let mut offset = 0usize;
        for mesh in doc.meshes() {
            mesh_base.insert(mesh.index(), offset);
            offset += mesh.primitives().count();
        }

        // Nodes: preorder DFS from the default scene, parents before children.
        let scene = doc
            .default_scene()
            .or_else(|| doc.scenes().next())
            .ok_or_else(|| GltfError::Decode("file has no scene".to_owned()))?;
        let mut seen: HashSet<usize> = HashSet::new();
        let mut stack: Vec<(gltf::scene::Node<'_>, Option<usize>, u32)> =
            scene.nodes().map(|n| (n, None, 0)).collect();
        while let Some((node, parent, depth)) = stack.pop() {
            if depth > 64 {
                self.state.warnings.push(format!(
                    "node {}: subtree deeper than 64 levels, flattened",
                    node.index()
                ));
                continue;
            }
            if !seen.insert(node.index()) {
                self.state.warnings.push(format!(
                    "node {} is instanced under multiple parents; parenting the first instance only",
                    node.index()
                ));
                continue;
            }
            let light = node.light().and_then(|light| match light.kind() {
                gltf::khr_lights_punctual::Kind::Point => Some(ParsedLight {
                    color: light.color(),
                    intensity: light.intensity() * LIGHT_INTENSITY_SCALE,
                    range: light
                        .range()
                        .map(|r| r * self.opts.scale)
                        .unwrap_or(LIGHT_DEFAULT_RANGE * self.opts.scale),
                }),
                kind => {
                    let kind_name = match kind {
                        gltf::khr_lights_punctual::Kind::Directional => "directional",
                        _ => "spot",
                    };
                    self.state.warnings.push(format!(
                        "KHR_lights_punctual: {kind_name} light '{}' has no engine component \
                         mapping; skipped",
                        light.name().unwrap_or("?")
                    ));
                    None
                }
            });
            let (translation, rotation, scale) = node.transform().decomposed();
            let node_prims = node
                .mesh()
                .map(|mesh| {
                    let base = mesh_base[&mesh.index()];
                    (0..mesh.primitives().count())
                        .map(|prim_i| base + prim_i)
                        .collect::<Vec<usize>>()
                })
                .unwrap_or_default();
            let skin = node.skin().map(|s| s.index());
            // A skinned mesh under a skin whose joint list cannot address
            // its JOINTS_0 values renders wrong (wgpu clamps out-of-range
            // lookups to the palette edge) — report it instead of silently
            // deforming. And JOINTS_0 without any skin cannot render at all:
            // the skin decides the palette, refusing beats garbage.
            if let Some(si) = skin {
                let joint_count = self.state.skins[si].joints.len() as u32;
                for &pi in &node_prims {
                    let packed = &self.state.primitives[pi].packed;
                    if packed.max_joint >= joint_count {
                        self.state.warnings.push(format!(
                            "node {} uses skin {si} with {joint_count} joints, but \
                             primitive {pi} packs joint indices up to {} (clamped at \
                             the palette edge on the GPU)",
                            node.index(),
                            packed.max_joint
                        ));
                    }
                }
            } else if node_prims
                .iter()
                .any(|&pi| self.state.primitives[pi].skinned)
            {
                return Err(GltfError::Decode(format!(
                    "node {} ({}) carries a mesh with JOINTS_0 / WEIGHTS_0 but no skin; \
                     a skinned mesh without a skin cannot be bound",
                    node.index(),
                    node.name().unwrap_or("?")
                )));
            }
            let parsed_idx = self.state.nodes.len();
            self.state.nodes.push(ParsedNode {
                parent,
                translation,
                rotation,
                scale,
                primitives: node_prims,
                skin,
                light,
            });
            for child in node.children() {
                stack.push((child, Some(parsed_idx), depth + 1));
            }
        }
        Ok(())
    }

    /// Move the parsed outputs out; the parse state resets to empty (drop
    /// the parser afterwards).
    pub(crate) fn finish(&mut self) -> ParsedScene {
        let state = std::mem::take(self.state);
        ParsedScene {
            animations: self.doc.animations().count(),
            animation_names: state.animation_names,
            nodes: state.nodes,
            primitives: state.primitives,
            materials: state.materials,
            material_skinned: state.material_skinned,
            skins: state.skins,
            images: state.publish,
            warnings: state.warnings,
        }
    }
}

fn texture_source_index(texture: &gltf::texture::Texture<'_>) -> usize {
    // Textures with only a basisu / webp source (no `source` image) fail the
    // gltf crate's validation before this point; `Texture::source()` here is
    // total.
    texture.source().index()
}

/// The occlusion and metallicRoughness source indices of one material —
/// the inputs of the ORM composition decision.
pub(crate) fn orm_texture_indices(mat: &gltf::Material<'_>) -> (Option<usize>, Option<usize>) {
    let metal_rough = mat
        .pbr_metallic_roughness()
        .metallic_roughness_texture()
        .map(|info| texture_source_index(&info.texture()));
    let occ = mat
        .occlusion_texture()
        .map(|ot| texture_source_index(&ot.texture()));
    (occ, metal_rough)
}

/// glTF image indices a material's ORM composition reads: the occlusion /
/// metallicRoughness sources of every material whose factors make
/// composition necessary. The preload forces these to decode — the composer
/// needs pixels, not compressed blocks.
pub(crate) fn composer_image_indices(document: &gltf::Document) -> HashSet<usize> {
    let mut inputs = HashSet::new();
    for mat in document.materials() {
        let (occ_idx, mr_idx) = orm_texture_indices(&mat);
        let pbr = mat.pbr_metallic_roughness();
        let strength = mat.occlusion_texture().map_or(1.0, |ot| ot.strength());
        if (occ_idx.is_some() || mr_idx.is_some())
            && !orm_passthrough(
                occ_idx,
                mr_idx,
                pbr.roughness_factor(),
                pbr.metallic_factor(),
                strength,
            )
        {
            inputs.extend([occ_idx, mr_idx].into_iter().flatten());
        }
    }
    inputs
}

/// Vertex attributes and UV sets the packed 32-byte layout cannot carry.
fn check_unhandled_attributes(prim: &gltf::mesh::Primitive<'_>, warnings: &mut Vec<String>) {
    for (semantic, _) in prim.attributes() {
        match semantic {
            gltf::mesh::Semantic::Colors(_) => push_once(
                warnings,
                "vertex colors (COLOR_n) are ignored by the packed mesh layout".to_owned(),
            ),
            gltf::mesh::Semantic::TexCoords(set) if set >= 1 => push_once(
                warnings,
                format!("TEXCOORD_{set} is ignored (the shader samples TEXCOORD_0 only)"),
            ),
            _ => {}
        }
    }
}

fn push_once(list: &mut Vec<String>, item: String) {
    if !list.contains(&item) {
        list.push(item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::GltfLoadOptions;

    /// One-call parse over the incremental parser (drives all work items).
    fn parse_all(
        document: &gltf::Document,
        buffers: &[gltf::buffer::Data],
        decoded_images: &mut [gltf::image::Data],
        opts: &GltfLoadOptions,
    ) -> Result<ParsedScene, GltfError> {
        let mut sources: Vec<_> = decoded_images
            .iter_mut()
            .map(|slot| {
                Some(ImageSource::Decode(std::mem::replace(
                    slot,
                    gltf::image::Data {
                        pixels: Vec::new(),
                        format: gltf::image::Format::R8G8B8A8,
                        width: 0,
                        height: 0,
                    },
                )))
            })
            .collect();
        let mut state = ParseState::default();
        let mut parser = SceneParser::new(document, buffers, &mut sources, opts, &mut state);
        for mi in 0..material_count(document) {
            parser.parse_material(mi)?;
        }
        for pi in 0..primitive_count(document) {
            parser.parse_primitive(pi)?;
        }
        parser.parse_nodes()?;
        Ok(parser.finish())
    }

    /// Build a binary glTF: JSON chunk + embedded BIN buffer chunk.
    fn build_glb(json: &str, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = json.as_bytes().to_vec();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let mut bin_bytes = bin.to_vec();
        while bin_bytes.len() % 4 != 0 {
            bin_bytes.push(0);
        }
        let total = (12 + 8 + json_bytes.len() + 8 + bin_bytes.len()) as u32;
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&total.to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\x00");
        out.extend_from_slice(&bin_bytes);
        out
    }

    fn push_vec3(buf: &mut Vec<u8>, v: [f32; 3]) {
        for f in v {
            buf.extend_from_slice(&f.to_le_bytes());
        }
    }

    /// A skinned `.glb` (triangle with JOINTS_0 u16 / WEIGHTS_0 f32, one
    /// 2-joint skin with inverseBindMatrices) parses into the skinned
    /// layout, the skin table and the skinned material routing — no GPU.
    #[test]
    fn skinned_glb_parses() {
        let mut bin = Vec::new();
        for p in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            push_vec3(&mut bin, p); // 0: positions
        }
        for _ in 0..3 {
            push_vec3(&mut bin, [0.0, 0.0, 1.0]); // 36: normals
        }
        for uv in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
            for f in uv {
                bin.extend_from_slice(&f.to_le_bytes()); // 72: uvs
            }
        }
        for j in [[0u16, 0, 1, 1], [1, 1, 0, 0], [0, 1, 1, 0]] {
            for v in j {
                bin.extend_from_slice(&v.to_le_bytes()); // 96: JOINTS_0 u16
            }
        }
        for w in [
            [2.0f32, 0.0, 0.0, 0.0],
            [0.5, 0.25, 0.25, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ] {
            for f in w {
                bin.extend_from_slice(&f.to_le_bytes()); // 120: WEIGHTS_0
            }
        }
        for i in 0u16..3 {
            bin.extend_from_slice(&i.to_le_bytes()); // 168: indices
        }
        while bin.len() % 4 != 0 {
            bin.push(0); // pad to the MAT4 alignment (176)
        }
        assert_eq!(bin.len(), 176);
        for _ in 0..2 {
            // 176: two identity inverse bind matrices (column-major).
            for f in [
                1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ] {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let json = r#"{
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 1, 2]}],
            "nodes": [
                {"mesh": 0, "skin": 0, "name": "fox"},
                {"name": "j0", "translation": [1.0, 0.0, 0.0]},
                {"name": "j1", "translation": [2.0, 0.0, 0.0]}
            ],
            "skins": [{
                "name": "fox_skin", "joints": [1, 2], "skeleton": 1,
                "inverseBindMatrices": 5
            }],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2,
                               "JOINTS_0": 3, "WEIGHTS_0": 4},
                "indices": 6, "material": 0
            }]}],
            "materials": [{"name": "fur"}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
                {"bufferView": 3, "componentType": 5123, "count": 3, "type": "VEC4"},
                {"bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC4"},
                {"bufferView": 6, "componentType": 5126, "count": 2, "type": "MAT4"},
                {"bufferView": 5, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                {"buffer": 0, "byteOffset": 72, "byteLength": 24},
                {"buffer": 0, "byteOffset": 96, "byteLength": 24},
                {"buffer": 0, "byteOffset": 120, "byteLength": 48},
                {"buffer": 0, "byteOffset": 168, "byteLength": 6},
                {"buffer": 0, "byteOffset": 176, "byteLength": 128}
            ],
            "buffers": [{"byteLength": 304}]
        }"#;
        let glb = build_glb(json, &bin);
        let (document, buffers, mut images) = gltf::import_slice(&glb).expect("import");
        assert!(images.is_empty());
        let parsed =
            parse_all(&document, &buffers, &mut images, &GltfLoadOptions::new()).expect("parse");

        // Skin table: joint node list, explicit skeleton root, IBM matrices.
        assert_eq!(parsed.skins.len(), 1);
        let skin = &parsed.skins[0];
        assert_eq!(skin.joints, [1, 2]);
        assert_eq!(skin.skeleton, Some(1));
        assert_eq!(skin.inverse_binds.len(), 2);
        assert!(
            skin.inverse_binds
                .iter()
                .all(|m| m.abs_diff_eq(glam::Mat4::IDENTITY, 1e-6)),
            "the file's two column-major identity MAT4s must round-trip: {:?}",
            skin.inverse_binds
        );

        // The mesh node carries its skin. The walk pops scene roots in
        // reverse order, so parsed.nodes[2] is glTF node 0 (the mesh node).
        assert_eq!(parsed.nodes.len(), 3);
        assert_eq!(parsed.nodes[2].skin, Some(0));
        assert_eq!(parsed.nodes[0].skin, None);

        // The primitive packs skinned: 64-byte stride, joints round-trip,
        // weights normalized to sum 1.
        assert_eq!(parsed.primitives.len(), 1);
        let prim = &parsed.primitives[0];
        assert!(prim.skinned);
        assert_eq!(
            prim.packed.vertex_size,
            crate::vertex::SKINNED_VERTEX_STRIDE as u32
        );
        assert_eq!(prim.packed.indices, [0u32, 1, 2]);
        assert_eq!(prim.packed.max_joint, 1);
        let mut joints = Vec::new();
        let mut weights = Vec::new();
        for v in prim
            .packed
            .vertex_bytes
            .as_chunks::<{ crate::vertex::SKINNED_VERTEX_STRIDE }>()
            .0
        {
            joints.push([
                u32::from_le_bytes(v[32..36].try_into().unwrap()),
                u32::from_le_bytes(v[36..40].try_into().unwrap()),
                u32::from_le_bytes(v[40..44].try_into().unwrap()),
                u32::from_le_bytes(v[44..48].try_into().unwrap()),
            ]);
            weights.push([
                f32::from_le_bytes(v[48..52].try_into().unwrap()),
                f32::from_le_bytes(v[52..56].try_into().unwrap()),
                f32::from_le_bytes(v[56..60].try_into().unwrap()),
                f32::from_le_bytes(v[60..64].try_into().unwrap()),
            ]);
        }
        assert_eq!(joints, [[0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 1, 0]]);
        assert_eq!(
            weights,
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.5, 0.25, 0.25, 0.0],
                [1.0, 0.0, 0.0, 0.0]
            ]
        );

        // The referenced material routes skinned; animations are counted.
        assert_eq!(parsed.material_skinned, [true]);
        assert_eq!(parsed.animations, 0);
    }

    /// JOINTS_0 under a node without a skin is refused: the skin decides the
    /// palette, and a skinned mesh without one cannot be bound.
    #[test]
    fn skinned_mesh_without_skin_fails() {
        let mut bin = Vec::new();
        for p in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            push_vec3(&mut bin, p);
        }
        for _ in 0..3 {
            push_vec3(&mut bin, [0.0, 0.0, 1.0]);
        }
        for uv in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
            for f in uv {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        for j in [[0u16; 4]; 3] {
            for v in j {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        for w in [[1.0f32, 0.0, 0.0, 0.0]; 3] {
            for f in w {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        for i in 0u16..3 {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let json = r#"{
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "name": "headless"}],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2,
                               "JOINTS_0": 3, "WEIGHTS_0": 4},
                "indices": 5, "material": 0
            }]}],
            "materials": [{"name": "m"}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
                {"bufferView": 3, "componentType": 5123, "count": 3, "type": "VEC4"},
                {"bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC4"},
                {"bufferView": 5, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                {"buffer": 0, "byteOffset": 72, "byteLength": 24},
                {"buffer": 0, "byteOffset": 96, "byteLength": 24},
                {"buffer": 0, "byteOffset": 120, "byteLength": 48},
                {"buffer": 0, "byteOffset": 168, "byteLength": 6}
            ],
            "buffers": [{"byteLength": 174}]
        }"#;
        let glb = build_glb(json, &bin);
        let (document, buffers, mut images) = gltf::import_slice(&glb).expect("import");
        let err = match parse_all(&document, &buffers, &mut images, &GltfLoadOptions::new()) {
            Err(e) => e,
            Ok(_) => panic!("JOINTS_0 without a skin must be refused"),
        };
        match err {
            GltfError::Decode(msg) => assert!(msg.contains("no skin"), "{msg}"),
            other => panic!("expected Decode, got {other:?}"),
        }
    }

    /// A tiny in-memory `.glb` (triangle, u16 indices, point light, MASK
    /// material) parses into the expected counts and values — no GPU.
    #[test]
    fn tiny_glb_parses() {
        let mut bin = Vec::new();
        for p in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            push_vec3(&mut bin, p); // positions
        }
        for _ in 0..3 {
            push_vec3(&mut bin, [0.0, 0.0, 1.0]); // normals
        }
        for uv in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
            for f in uv {
                bin.extend_from_slice(&f.to_le_bytes()); // uvs
            }
        }
        for i in 0u16..3 {
            bin.extend_from_slice(&i.to_le_bytes()); // u16 indices, widened on read
        }
        assert_eq!(bin.len(), 102);

        let json = r#"{
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "extensionsRequired": ["KHR_lights_punctual"],
            "extensions": {"KHR_lights_punctual": {"lights": [
                {"type": "point", "color": [1.0, 0.8, 0.6], "intensity": 1500.0, "range": 30.0}
            ]}},
            "nodes": [{
                "mesh": 0, "name": "tri",
                "translation": [1.0, 2.0, 3.0], "scale": [2.0, 2.0, 2.0],
                "extensions": {"KHR_lights_punctual": {"light": 0}}
            }],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                "indices": 3, "material": 0
            }]}],
            "materials": [{
                "name": "cutout",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.2, 0.4, 0.6, 1.0],
                    "metallicFactor": 0.5, "roughnessFactor": 0.75
                },
                "alphaMode": "MASK", "alphaCutoff": 0.5, "doubleSided": true
            }],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
                {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                {"buffer": 0, "byteOffset": 72, "byteLength": 24},
                {"buffer": 0, "byteOffset": 96, "byteLength": 6}
            ],
            "buffers": [{"byteLength": 102}]
        }"#;
        let glb = build_glb(json, &bin);
        let (document, buffers, mut images) = gltf::import_slice(&glb).expect("import");
        assert!(images.is_empty());
        let parsed =
            parse_all(&document, &buffers, &mut images, &GltfLoadOptions::new()).expect("parse");

        // Node: transform decomposed, point light converted.
        assert_eq!(parsed.nodes.len(), 1);
        let node = &parsed.nodes[0];
        assert_eq!(node.parent, None);
        assert_eq!(node.translation, [1.0, 2.0, 3.0]);
        assert_eq!(node.scale, [2.0, 2.0, 2.0]);
        assert_eq!(node.primitives, [0]);
        let light = node.light.expect("point light");
        assert_eq!(light.color, [1.0, 0.8, 0.6]);
        assert!((light.intensity - 1.5).abs() < 1e-6); // 1500 cd × 0.001
        assert!((light.range - 30.0).abs() < 1e-6);

        // Primitive: 3 vertices at the 32-byte stride, u16 indices widened.
        assert_eq!(parsed.primitives.len(), 1);
        let packed = &parsed.primitives[0].packed;
        assert_eq!(packed.vertex_bytes.len(), 3 * crate::vertex::VERTEX_STRIDE);
        assert_eq!(packed.indices, [0u32, 1, 2]);
        assert_eq!(packed.bounds_min, [0.0, 0.0, 0.0]);
        assert_eq!(packed.bounds_max, [1.0, 1.0, 0.0]);

        // Material: MASK with factors, no textures → no images published.
        assert_eq!(parsed.materials.len(), 1);
        let mat = &parsed.materials[0];
        assert_eq!(mat.kind, ShaderKind::Mask);
        assert_eq!(mat.base_color, [0.2, 0.4, 0.6, 1.0]);
        assert!((mat.metallic_factor - 0.5).abs() < 1e-6);
        assert!((mat.roughness_factor - 0.75).abs() < 1e-6);
        assert!(mat.albedo_key.is_none() && mat.orm_key.is_none());
        assert!(parsed.images.is_empty());
    }

    /// A required extension outside the implemented set is refused.
    #[test]
    fn unsupported_required_extension_reports() {
        let json = r#"{
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": []}],
            "extensionsRequired": ["KHR_draco_mesh_compression"]
        }"#;
        let err = crate::check_required_extensions(json.as_bytes()).unwrap_err();
        match err {
            GltfError::Unsupported { extensions } => {
                assert_eq!(extensions, ["KHR_draco_mesh_compression"]);
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    /// GLB with `vertex_count` vertices and explicit u16 `indices`
    /// (TRIANGLES by default, or the given mode).
    fn glb_with_indices(vertex_count: usize, indices: &[u16], mode: u8) -> Vec<u8> {
        let mut bin = Vec::new();
        for i in 0..vertex_count {
            push_vec3(&mut bin, [i as f32, 0.0, 0.0]);
        }
        for _ in 0..vertex_count {
            push_vec3(&mut bin, [0.0, 0.0, 1.0]);
        }
        for _ in 0..vertex_count {
            for f in [0.0f32, 0.0] {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        for i in indices {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let (pos_len, nrm_len, uv_len) = (vertex_count * 12, vertex_count * 12, vertex_count * 8);
        let max_x = (vertex_count.max(1) - 1) as f32;
        let json = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "scene": 0,
                "scenes": [{{"nodes": [0]}}],
                "nodes": [{{"mesh": 0}}],
                "meshes": [{{"primitives": [{{
                    "mode": {mode},
                    "attributes": {{"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}},
                    "indices": 3
                }}]}}],
                "accessors": [
                    {{"bufferView": 0, "componentType": 5126, "count": {vertex_count}, "type": "VEC3",
                      "min": [0.0, 0.0, 0.0], "max": [{max_x}, 0.0, 0.0]}},
                    {{"bufferView": 1, "componentType": 5126, "count": {vertex_count}, "type": "VEC3"}},
                    {{"bufferView": 2, "componentType": 5126, "count": {vertex_count}, "type": "VEC2"}},
                    {{"bufferView": 3, "componentType": 5123, "count": {len}, "type": "SCALAR"}}
                ],
                "bufferViews": [
                    {{"buffer": 0, "byteOffset": 0, "byteLength": {pos_len}}},
                    {{"buffer": 0, "byteOffset": {pos_len}, "byteLength": {nrm_len}}},
                    {{"buffer": 0, "byteOffset": {pos_plus_nrm}, "byteLength": {uv_len}}},
                    {{"buffer": 0, "byteOffset": {pos_nrm_uv}, "byteLength": {idx_len}}}
                ],
                "buffers": [{{"byteLength": {total}}}]
            }}"#,
            len = indices.len(),
            pos_plus_nrm = pos_len + nrm_len,
            pos_nrm_uv = pos_len + nrm_len + uv_len,
            idx_len = indices.len() * 2,
            total = bin.len(),
        );
        build_glb(&json, &bin)
    }

    /// Index count is independent of the vertex count: 6 indices over 2
    /// vertices (the 624/121 run-log shape, minimized) must parse.
    #[test]
    fn indices_may_exceed_vertex_count() {
        let glb = glb_with_indices(2, &[0, 1, 0, 1, 0, 1], 4);
        let (document, buffers, mut images) = gltf::import_slice(&glb).expect("import");
        let parsed = parse_all(&document, &buffers, &mut images, &GltfLoadOptions::new())
            .expect("indices are not a vertex attribute");
        assert_eq!(parsed.primitives[0].packed.indices, [0u32, 1, 0, 1, 0, 1]);
        assert_eq!(
            parsed.primitives[0].packed.vertex_bytes.len(),
            2 * crate::vertex::VERTEX_STRIDE
        );
    }

    /// An index beyond the vertex range fails with a clear decode error.
    #[test]
    fn out_of_range_index_fails() {
        let glb = glb_with_indices(2, &[0, 1, 5], 4);
        let (document, buffers, mut images) = gltf::import_slice(&glb).expect("import");
        let err = match parse_all(&document, &buffers, &mut images, &GltfLoadOptions::new()) {
            Err(e) => e,
            Ok(_) => panic!("index 5 out of range for 2 vertices"),
        };
        match err {
            GltfError::Decode(msg) => assert!(msg.contains("out of range"), "{msg}"),
            other => panic!("expected Decode, got {other:?}"),
        }
    }

    /// An index count that is not a multiple of 3 fails.
    #[test]
    fn non_triangle_index_count_fails() {
        let glb = glb_with_indices(3, &[0, 1], 4);
        let (document, buffers, mut images) = gltf::import_slice(&glb).expect("import");
        let err = match parse_all(&document, &buffers, &mut images, &GltfLoadOptions::new()) {
            Err(e) => e,
            Ok(_) => panic!("2 indices are not a triangle list"),
        };
        match err {
            GltfError::Decode(msg) => assert!(msg.contains("multiple of 3"), "{msg}"),
            other => panic!("expected Decode, got {other:?}"),
        }
    }

    /// Only TRIANGLES primitives can be packed; other modes are reported as
    /// unsupported instead of silently mis-rendering.
    #[test]
    fn non_triangle_mode_fails() {
        let glb = glb_with_indices(3, &[0, 1, 2], 0); // POINTS
        let (document, buffers, mut images) = gltf::import_slice(&glb).expect("import");
        let err = match parse_all(&document, &buffers, &mut images, &GltfLoadOptions::new()) {
            Err(e) => e,
            Ok(_) => panic!("POINTS primitives are unsupported"),
        };
        match err {
            GltfError::Unsupported { extensions } => {
                assert!(extensions[0].contains("mode"), "{:?}", extensions);
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }
}
