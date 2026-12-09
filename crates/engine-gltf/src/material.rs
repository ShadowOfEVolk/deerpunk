//! glTF materials → engine materials.
//!
//! glTF's `pbrMetallicRoughness` (G = roughness, B = metallic) and
//! `occlusionTexture` (R) compose into one engine ORM image (R = occlusion,
//! G = roughness, B = metallic) on the CPU, so the engine's ORM pool always
//! holds a full ORM map — missing channels fall back to the factors.

use crate::error::GltfError;
use crate::options::GltfLoadOptions;
use crate::textures::SharedImage;
use deerpunk_engine_api::EngineApi;
use deerpunk_engine_common::material::PropertyValueSer;
use deerpunk_engine_common::texture_image::{RgbaImage, TextureImage};
use std::collections::HashMap;

/// Which shader a material renders through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShaderKind {
    /// `alphaMode: OPAQUE` → [`GltfLoadOptions::opaque_shader`].
    Opaque,
    /// MASK → [`GltfLoadOptions::cutout_shader`]: an opaque-pass cut-out
    /// (depth write, alpha test at the fixed 0.5 cutoff).
    Mask,
    /// BLEND → [`GltfLoadOptions::alpha_shader`], pass does straight alpha
    /// blending (`BlendState::ALPHA_BLENDING` on the mesh transparent pass).
    Blend,
}

/// Everything needed to create one engine material (FFI-independent data so
/// parsing is testable without an engine).
#[derive(Clone, Debug)]
pub(crate) struct MaterialBuild {
    pub kind: ShaderKind,
    pub name: String,
    /// glTF `baseColorFactor` (linear RGBA).
    pub base_color: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    /// glTF emissive factor × `KHR_materials_emissive_strength`.
    pub emission: [f32; 3],
    /// Store keys (`img3`, `nrm7`, `orm2`) — resolved against the scene
    /// prefix at creation time. `None` → omit the prop (shader default).
    pub albedo_key: Option<String>,
    pub normal_key: Option<String>,
    pub orm_key: Option<String>,
    pub emissive_key: Option<String>,
    /// glTF `doubleSided`: the OPAQUE and MASK shaders load with the
    /// `DOUBLE_SIDED` define (their `#@shader cull=none` variant); BLEND
    /// runs on the cull-free transparent pass and needs no define.
    pub double_sided: bool,
    /// Human-readable per-material notes (feature drops, approximations).
    pub notes: Vec<String>,
}

/// Compose the engine ORM image: R = occlusion, G = roughness, B = metallic.
///
/// - `rough` / `metal` sample a metallicRoughness texture (G and B channel
///   respectively), multiplied by the factors as the spec requires.
/// - Without the texture, the factor alone fills the channel.
/// - `occ` samples an occlusion texture's R channel; `occlusion_strength`
///   follows the spec (`mix(1, tex.r, strength)`); without it, R = 255.
///
/// The output size is the largest provided texture; smaller ones are
/// nearest-sampled.
pub(crate) fn compose_orm(
    occ: Option<(&[u8], u32, u32)>,
    rough: Option<(&[u8], u32, u32)>,
    metal: Option<(&[u8], u32, u32)>,
    roughness_factor: f32,
    metallic_factor: f32,
    occlusion_strength: f32,
) -> RgbaImage {
    let (width, height) = [occ, rough, metal]
        .into_iter()
        .flatten()
        .fold((1u32, 1u32), |(w, h), (_, tw, th)| (w.max(tw), h.max(th)));
    /// Nearest sample of one RGBA channel, scaled into the output grid.
    fn sample(
        src: (&[u8], u32, u32),
        x: u32,
        y: u32,
        out_w: u32,
        out_h: u32,
        channel: usize,
    ) -> f32 {
        let (px, tw, th) = src;
        let sx = ((u64::from(x) * u64::from(tw)) / u64::from(out_w)) as usize;
        let sy = ((u64::from(y) * u64::from(th)) / u64::from(out_h)) as usize;
        f32::from(px[(sy * tw as usize + sx) * 4 + channel]) / 255.0
    }

    let mut out = vec![0u8; width as usize * height as usize * 4];
    for y in 0..height {
        for x in 0..width {
            let i = (y as usize * width as usize + x as usize) * 4;
            let r = match occ {
                Some(tex) => {
                    let occl = sample(tex, x, y, width, height, 0);
                    1.0 - occlusion_strength * (1.0 - occl)
                }
                None => 1.0,
            };
            let g = match rough {
                Some(tex) => sample(tex, x, y, width, height, 1) * roughness_factor,
                None => roughness_factor,
            };
            let b = match metal {
                Some(tex) => sample(tex, x, y, width, height, 2) * metallic_factor,
                None => metallic_factor,
            };
            out[i] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[i + 1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[i + 2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[i + 3] = 255;
        }
    }
    RgbaImage {
        width,
        height,
        pixels: out,
        max_mips: None,
    }
}

/// Serialize material props the way `MaterialsApi::create` parses them: a
/// JSON array of `[name, value]` pairs, built from the engine's own property
/// type so the shape cannot drift. Texture props reference the loader store
/// through full `gltf://` URIs; omitted props fall back to the shader
/// defaults (flat normal, white ORM).
pub(crate) fn props_json(build: &MaterialBuild, scene_prefix: &str) -> Vec<u8> {
    let uri = |key: &Option<String>| {
        key.as_ref()
            .map(|k| format!("{scene_prefix}{k}"))
            .unwrap_or_else(|| "white".to_owned())
    };
    let mut props: Vec<(String, PropertyValueSer)> = vec![
        (
            "_BaseColor".into(),
            PropertyValueSer::Color(build.base_color),
        ),
        (
            "_Metallic".into(),
            PropertyValueSer::Float(build.metallic_factor),
        ),
        (
            "_Roughness".into(),
            PropertyValueSer::Float(build.roughness_factor),
        ),
        (
            "_BaseMap".into(),
            PropertyValueSer::Texture(uri(&build.albedo_key)),
        ),
    ];
    if let Some(k) = &build.normal_key {
        props.push((
            "_NormalMap".into(),
            PropertyValueSer::Texture(format!("{scene_prefix}{k}")),
        ));
    }
    if let Some(k) = &build.orm_key {
        props.push((
            "_ORMMap".into(),
            PropertyValueSer::Texture(format!("{scene_prefix}{k}")),
        ));
    }
    if let Some(k) = &build.emissive_key {
        props.push((
            "_EmissionMap".into(),
            PropertyValueSer::Texture(format!("{scene_prefix}{k}")),
        ));
    }
    if build.emission != [0.0; 3] {
        let [r, g, b] = build.emission;
        props.push(("_Emission".into(), PropertyValueSer::Color([r, g, b, 1.0])));
    }
    serde_json::to_vec(&props).expect("material props serialize")
}

/// Shader + comma-joined defines for one material variant. `skinned = false`
/// picks the per-alpha-mode shader as before; `skinned = true` renders
/// through `opts.skinned_shader` with the alpha mode carried as defines
/// (`ALPHA_CUTOFF` for MASK — the same fixed 0.5 test the cut-out shader
/// applies). `doubleSided` maps to the skinned shader's `cull=none` variant
/// for every alpha mode: even BLEND runs through this opaque-pass shader, so
/// it would cull backfaces without the define.
pub(crate) fn material_shader(
    build: &MaterialBuild,
    opts: &GltfLoadOptions,
    skinned: bool,
) -> (String, String) {
    let shader = if skinned {
        opts.skinned_shader.clone()
    } else {
        match build.kind {
            ShaderKind::Opaque => opts.opaque_shader.clone(),
            ShaderKind::Mask => opts.cutout_shader.clone(),
            ShaderKind::Blend => opts.alpha_shader.clone(),
        }
    };
    let mut defines: Vec<&'static str> = Vec::new();
    if skinned && build.kind == ShaderKind::Mask {
        defines.push("ALPHA_CUTOFF");
    }
    if build.double_sided && (skinned || build.kind != ShaderKind::Blend) {
        defines.push("DOUBLE_SIDED");
    }
    (shader, defines.join(","))
}

/// Create the engine material. Returns the `MaterialHandle` value
/// (0 = engine refused). `skinned` selects the skinned-shader variant (see
/// [`material_shader`]); the props JSON is identical for both variants of a
/// glTF material.
pub(crate) fn create_material(
    api: &EngineApi,
    build: &MaterialBuild,
    opts: &GltfLoadOptions,
    scene_prefix: &str,
    skinned: bool,
) -> u32 {
    let (shader, defines) = material_shader(build, opts, skinned);
    let json = props_json(build, scene_prefix);
    api.materials.create(&shader, &defines, &json)
}

/// ORM passthrough: when the occlusion texture and the metallicRoughness
/// texture are the same image and every factor is neutral, the source image
/// already *is* engine ORM (R = occlusion, G = roughness, B = metallic), so
/// the ORM prop references the source URI instead of composing a duplicate.
/// The mesh/gltf shaders read only the RGB of the ORM sample, so the
/// source's alpha channel is irrelevant.
pub(crate) fn orm_passthrough(
    occ: Option<usize>,
    metal_rough: Option<usize>,
    roughness_factor: f32,
    metallic_factor: f32,
    occlusion_strength: f32,
) -> bool {
    metal_rough.is_some()
        && occ == metal_rough
        && roughness_factor == 1.0
        && metallic_factor == 1.0
        && occlusion_strength == 1.0
}

/// Cache key of one composed ORM image: every input that changes the output.
pub(crate) type OrmCacheKey = (Option<usize>, Option<usize>, Option<usize>, u32, u32, u32);

/// One decoded RGBA texture plus its dimensions.
pub(crate) type TexSrc<'a> = (&'a [u8], u32, u32);

/// Hash the ORM inputs into a cache key (bit-packed factors).
pub(crate) fn orm_cache_key(
    occ: Option<usize>,
    rough: Option<usize>,
    metal: Option<usize>,
    roughness_factor: f32,
    metallic_factor: f32,
    occlusion_strength: f32,
) -> OrmCacheKey {
    (
        occ,
        rough,
        metal,
        roughness_factor.to_bits(),
        metallic_factor.to_bits(),
        occlusion_strength.to_bits(),
    )
}

/// One composed ORM per unique input set (`orm_cache_key`); textures equal in
/// content but distinct in index compose twice — acceptable, and content
/// hashing is not worth it.
pub(crate) struct OrmComposer {
    cache: HashMap<OrmCacheKey, String>,
}

impl OrmComposer {
    pub fn new() -> Self {
        Self {
            cache: HashMap::new(),
        }
    }

    /// Compose (or fetch) the ORM image for a material. Returns the store
    /// key, and the composed pixels only when newly composed (caller
    /// publishes them).
    #[allow(clippy::too_many_arguments)]
    pub fn compose(
        &mut self,
        images: &HashMap<usize, SharedImage>,
        occ: Option<usize>,
        rough: Option<usize>,
        metal: Option<usize>,
        roughness_factor: f32,
        metallic_factor: f32,
        occlusion_strength: f32,
        next_index: &mut u32,
    ) -> Result<(String, Option<SharedImage>), GltfError> {
        let key = orm_cache_key(
            occ,
            rough,
            metal,
            roughness_factor,
            metallic_factor,
            occlusion_strength,
        );
        if let Some(existing) = self.cache.get(&key) {
            return Ok((existing.clone(), None));
        }
        let tex = |idx: Option<usize>| -> Result<Option<TexSrc<'_>>, GltfError> {
            match idx {
                None => Ok(None),
                Some(i) => {
                    let img = images.get(&i).ok_or_else(|| {
                        GltfError::Decode(format!(
                            "ORM source image {i} missing from the decoded set"
                        ))
                    })?;
                    // Composer inputs always decode (the preload marks them),
                    // so compressed blocks here mean the pre-scan drifted.
                    match img.as_ref() {
                        TextureImage::Rgba(rgba) | TextureImage::RgbaLinear(rgba) => {
                            Ok(Some((rgba.pixels.as_slice(), rgba.width, rgba.height)))
                        }
                        TextureImage::Compressed(_) => Err(GltfError::Decode(format!(
                            "ORM source image {i} is KTX2-compressed but the composer \
                             needs decoded pixels (preload/parse mismatch)"
                        ))),
                    }
                }
            }
        };
        let composed = compose_orm(
            tex(occ)?,
            tex(rough)?,
            tex(metal)?,
            roughness_factor,
            metallic_factor,
            occlusion_strength,
        );
        let name = format!("ormc{next_index}");
        *next_index += 1;
        self.cache.insert(key, name.clone());
        Ok((
            name,
            // Composed occlusion/roughness/metallic is data, not colour —
            // declare it so it uploads into the linear pool class.
            Some(std::sync::Arc::new(TextureImage::RgbaLinear(composed))),
        ))
    }
}

impl Default for OrmComposer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::GltfLoadOptions;

    /// Skinned routing picks `skinned_shader` and carries the alpha mode as
    /// defines; static routing keeps the per-alpha-mode shaders and the
    /// existing DOUBLE_SIDED rule.
    #[test]
    fn material_shader_routing() {
        let opts = GltfLoadOptions::new();
        let build = |kind, double_sided| MaterialBuild {
            kind,
            name: "m".to_owned(),
            base_color: [1.0; 4],
            metallic_factor: 0.0,
            roughness_factor: 1.0,
            emission: [0.0; 3],
            albedo_key: None,
            normal_key: None,
            orm_key: None,
            emissive_key: None,
            double_sided,
            notes: Vec::new(),
        };
        // Opaque static: mesh.wgsl, no defines.
        let (shader, defines) = material_shader(&build(ShaderKind::Opaque, false), &opts, false);
        assert_eq!(shader, "file://shaders/mesh.wgsl");
        assert_eq!(defines, "");
        // Opaque skinned: the skinned shader, still no defines.
        let (shader, defines) = material_shader(&build(ShaderKind::Opaque, false), &opts, true);
        assert_eq!(shader, "file://shaders/gltf_pbr_skinned.wgsl");
        assert_eq!(defines, "");
        // MASK skinned: cut-out semantics as the ALPHA_CUTOFF define.
        let (shader, defines) = material_shader(&build(ShaderKind::Mask, false), &opts, true);
        assert_eq!(shader, "file://shaders/gltf_pbr_skinned.wgsl");
        assert_eq!(defines, "ALPHA_CUTOFF");
        // Double-sided skinned BLEND: cull-free variant on the opaque pass.
        let (shader, defines) = material_shader(&build(ShaderKind::Blend, true), &opts, true);
        assert_eq!(shader, "file://shaders/gltf_pbr_skinned.wgsl");
        assert_eq!(defines, "DOUBLE_SIDED");
        // Static double-sided BLEND stays define-free (transparent pass
        // never culls).
        let (_, defines) = material_shader(&build(ShaderKind::Blend, true), &opts, false);
        assert_eq!(defines, "");
        // Static double-sided OPAQUE keeps the DOUBLE_SIDED define.
        let (_, defines) = material_shader(&build(ShaderKind::Opaque, true), &opts, false);
        assert_eq!(defines, "DOUBLE_SIDED");
    }

    fn img(w: u32, h: u32, fill: impl Fn(u32, u32) -> [u8; 4]) -> (Vec<u8>, u32, u32) {
        let mut px = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                px.extend_from_slice(&fill(x, y));
            }
        }
        (px, w, h)
    }

    /// Factors alone: ORM is the factors in G/B, full occlusion.
    #[test]
    fn factors_fill_channels() {
        let orm = compose_orm(None, None, None, 0.5, 0.25, 1.0);
        assert_eq!(orm.dims(), (1, 1));
        assert_eq!(orm.pixels, [255, 128, 64, 255]);
    }

    /// One metallicRoughness texture: G × roughnessFactor, B × metallicFactor.
    #[test]
    fn metallic_roughness_texture() {
        let (px, w, h) = img(2, 2, |x, _| {
            if x == 0 {
                [0, 255, 128, 255]
            } else {
                [0, 128, 255, 255]
            }
        });
        let orm = compose_orm(None, Some((&px, w, h)), Some((&px, w, h)), 1.0, 1.0, 1.0);
        assert_eq!(&orm.pixels[0..4], &[255, 255, 128, 255]); // rough 1, metal 0.5
        assert_eq!(&orm.pixels[4..8], &[255, 128, 255, 255]); // rough 0.5, metal 1
    }

    /// Factors multiply the texture values (glTF spec).
    #[test]
    fn factors_multiply_texture() {
        let (px, w, h) = img(1, 1, |_, _| [0, 255, 255, 255]);
        let orm = compose_orm(None, Some((&px, w, h)), Some((&px, w, h)), 0.5, 0.25, 1.0);
        assert_eq!(orm.pixels, [255, 128, 64, 255]);
    }

    /// Separate occlusion texture: R channel, scaled by strength.
    #[test]
    fn occlusion_texture_and_strength() {
        let (occ, w, h) = img(1, 1, |_, _| [128, 0, 0, 255]);
        let orm = compose_orm(Some((&occ, w, h)), None, None, 0.0, 0.0, 0.5);
        assert_eq!(orm.pixels[0], 192); // mix(1, 0.5, 0.5)
        assert_eq!(orm.pixels[1], 0);
    }

    /// Mismatched sizes nearest-sample into the largest canvas.
    #[test]
    fn mixed_sizes() {
        let (rough, rw, rh) = img(2, 2, |x, _| [0, if x == 0 { 255 } else { 0 }, 0, 255]);
        let (metal, mw, mh) = img(1, 1, |_, _| [0, 0, 255, 255]);
        let orm = compose_orm(
            None,
            Some((&rough, rw, rh)),
            Some((&metal, mw, mh)),
            1.0,
            1.0,
            1.0,
        );
        assert_eq!(orm.dims(), (2, 2));
        assert_eq!(orm.pixels[2], 255); // 1x1 metal expands everywhere
        assert_eq!(orm.pixels[9], 255);
    }

    /// ORM passthrough: taken only when occlusion and metallicRoughness are
    /// the same image and every factor is neutral.
    #[test]
    fn orm_passthrough_decision() {
        assert!(orm_passthrough(Some(3), Some(3), 1.0, 1.0, 1.0));
        // Different source images → compose.
        assert!(!orm_passthrough(Some(3), Some(4), 1.0, 1.0, 1.0));
        // No sources → no prop at all.
        assert!(!orm_passthrough(None, None, 1.0, 1.0, 1.0));
        // MetallicRoughness without occlusion: the R channel must become
        // full occlusion, the source's R is arbitrary → compose.
        assert!(!orm_passthrough(None, Some(3), 1.0, 1.0, 1.0));
        // Any non-neutral factor changes channel values → compose.
        assert!(!orm_passthrough(Some(3), Some(3), 0.5, 1.0, 1.0));
        assert!(!orm_passthrough(Some(3), Some(3), 1.0, 0.8, 1.0));
        assert!(!orm_passthrough(Some(3), Some(3), 1.0, 1.0, 0.7));
    }

    /// Parse props the way the host's `materials_create` does.
    fn parse_props(json: &[u8]) -> Vec<(String, PropertyValueSer)> {
        serde_json::from_slice(json).expect("props parse as Vec<(String, PropertyValueSer)>")
    }

    fn build(kind: ShaderKind, emission: [f32; 3], albedo_key: Option<String>) -> MaterialBuild {
        MaterialBuild {
            kind,
            name: "test".into(),
            base_color: [1.0, 0.5, 0.25, 1.0],
            metallic_factor: 0.0,
            roughness_factor: 1.0,
            emission,
            albedo_key,
            normal_key: Some("nrm1".into()),
            orm_key: None,
            emissive_key: None,
            double_sided: false,
            notes: Vec::new(),
        }
    }

    /// The host reads `[name, value]` pairs: textures as loader URIs, factors,
    /// no `_ORMMap` / `_Emission` when the source has none, white albedo when
    /// the material has no base color texture.
    #[test]
    fn props_parse_like_the_host() {
        let props = parse_props(&props_json(
            &build(ShaderKind::Mask, [0.0; 3], Some("img0".into())),
            "gltf://s/x.gltf/",
        ));
        assert_eq!(
            props,
            vec![
                (
                    "_BaseColor".into(),
                    PropertyValueSer::Color([1.0, 0.5, 0.25, 1.0])
                ),
                ("_Metallic".into(), PropertyValueSer::Float(0.0)),
                ("_Roughness".into(), PropertyValueSer::Float(1.0)),
                (
                    "_BaseMap".into(),
                    PropertyValueSer::Texture("gltf://s/x.gltf/img0".into())
                ),
                (
                    "_NormalMap".into(),
                    PropertyValueSer::Texture("gltf://s/x.gltf/nrm1".into())
                ),
            ]
        );

        let white = parse_props(&props_json(
            &build(ShaderKind::Opaque, [0.0; 3], None),
            "gltf://s/x.gltf/",
        ));
        assert_eq!(
            white[3],
            ("_BaseMap".into(), PropertyValueSer::Texture("white".into()))
        );
    }

    /// Non-zero emission is a `_Emission` color for every shader kind (the
    /// opaque shader declares `_Emission` too).
    #[test]
    fn emission_prop_serialized() {
        for kind in [ShaderKind::Opaque, ShaderKind::Mask, ShaderKind::Blend] {
            let props = parse_props(&props_json(
                &build(kind, [0.25, 0.5, 0.75], Some("img0".into())),
                "gltf://s/x.gltf/",
            ));
            assert_eq!(
                props.last(),
                Some(&(
                    "_Emission".into(),
                    PropertyValueSer::Color([0.25, 0.5, 0.75, 1.0])
                )),
                "{kind:?}"
            );
        }
    }

    /// An `emissiveTexture` becomes a `_EmissionMap` prop with the prefixed
    /// store URI; without one the prop is omitted (shader default).
    #[test]
    fn emissive_texture_prop_serialized() {
        let mut b = build(ShaderKind::Opaque, [0.0; 3], None);
        b.emissive_key = Some("emi7".into());
        let props = parse_props(&props_json(&b, "gltf://s/x.gltf/"));
        assert_eq!(
            props.last(),
            Some(&(
                "_EmissionMap".into(),
                PropertyValueSer::Texture("gltf://s/x.gltf/emi7".into())
            )),
            "emissive texture serializes with the scene prefix"
        );

        let props = parse_props(&props_json(
            &build(ShaderKind::Opaque, [0.0; 3], None),
            "gltf://s/x.gltf/",
        ));
        assert!(
            props.iter().all(|(name, _)| name != "_EmissionMap"),
            "no emissive texture, no prop"
        );
    }
}
