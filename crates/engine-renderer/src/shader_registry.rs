//! Shader registry — loads `.wgsl` files, preprocesses `#@` metadata,
//! compiles via naga, reflects bind group layouts, caches by (path, defines).
//!
//! See `.tasks/todo/TASK-002` for the `#@` decorator format.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use deerpunk_engine_common::cvar::CvarSystem;
use deerpunk_engine_common::material::{
    shader_meta::{BlendMode, CullMode, ShaderDepth},
    RenderPass, ShaderMeta, ShaderPreprocessor, VertexLayoutSpec,
};

use crate::shader_fallback::ERROR_MESH_WGSL;

/// Stable id for a compiled shader variant.
pub type ShaderId = deerpunk_engine_common::material::ShaderId;

/// A loaded shader: metadata + WGSL source + compiled bind group layout entries.
#[derive(Clone)]
pub struct ShaderDef {
    pub id: ShaderId,
    /// Load path key (`file://shaders/brush.wgsl`, etc.).
    pub path: String,
    pub meta: ShaderMeta,
    /// Clean WGSL (no `#@`, `#define` applied) — ready for wgpu::ShaderSource.
    pub wgsl: String,
    /// Raw WGSL the last compile ran on (the `#@`/`#include` form), kept so
    /// the shadow-caster variant can be compiled from the same source.
    pub source: Arc<str>,
    /// Preprocessor defines the variant was compiled with.
    pub defines: Vec<String>,
    /// Reflected bind group layout entries (group 0 = material group).
    pub bindings: Vec<BindingEntry>,
    /// Set when the requested WGSL failed and [`ERROR_MESH_WGSL`] was substituted.
    pub compile_error: Option<String>,
    /// The `#@vertex` layout. A mesh pass always carries one: the preprocessor
    /// rejects a mesh shader without the line. Other passes have none.
    pub vertex_layout: Option<VertexLayoutSpec>,
    /// True when any function of the compiled WGSL contains a `discard`
    /// (`naga::Statement::Kill`; over-approximation). The occlusion depth
    /// prepass keeps such fragment stages — cutout texels must not write
    /// depth — and drops the fragment stage of everything else.
    pub fragment_discards: bool,
    /// Number of colour outputs the mesh fragment stage (`fs_main`) writes:
    /// 1 for the plain colour form, 2 for a `DEERPUNK_GBUFFER` variant
    /// returning the G-buffer struct (`gbuffer.wgsl`). The geometry prepass
    /// builds full MRT pipelines only from variants that declare both.
    pub fragment_colour_outputs: u32,
}

/// A reflected binding entry from naga.
#[derive(Clone, Debug)]
pub struct BindingEntry {
    pub group: u32,
    pub binding: u32,
    /// Element kind: for a `binding_array<...>` this is the kind of the array's
    /// base type (an array of `texture_2d_array` reports [`BindingKind::Texture2dArray`]).
    pub kind: BindingKind,
    /// True when the binding is a `binding_array<...>` (e.g. the texture set).
    pub array: bool,
    pub visibility: BindingVisibility,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingKind {
    Uniform,
    Storage,
    Texture2d,
    Texture2dArray,
    TextureCube,
    Sampler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingVisibility {
    Vertex,
    Fragment,
    All,
}

/// Registry of compiled shader variants. Cached by (path, sorted defines).
///
/// Beyond the explicit defines a caller passes to [`Self::load`], a shader
/// can bind preprocessor defines to cvars (`define=NAME:cvar` in its
/// `#@shader` line). The registry learns those cvars' current values from
/// the host's per-frame sync ([`Self::sync_cvars`]) and compiles one variant
/// per active define-set ([`Self::ensure_cvar_variants`]); the mesh passes
/// resolve [`Self::variant_for`] at draw time and their pipeline caches key
/// on the returned id — a cvar toggle rebuilds only the affected pipelines,
/// never materials or entities.
pub struct ShaderRegistry {
    /// ShaderId → ShaderDef. Index 0 = none.
    defs: Vec<Arc<ShaderDef>>,
    /// (path, sorted_defines) → ShaderId
    cache: HashMap<(String, String), ShaderId>,
    /// Base ShaderId → its shadow-caster variant (see
    /// [`ShaderRegistry::load_shadow_variant`]).
    shadow_variants: HashMap<ShaderId, ShaderId>,
    /// Base ShaderId → its G-buffer variant (see
    /// [`ShaderRegistry::load_gbuffer_variant`]).
    gbuffer_variants: HashMap<ShaderId, ShaderId>,
    /// Current value of every cvar a loaded shader binds (`define=NAME:cvar`),
    /// refreshed by [`Self::sync_cvars`]. Unseen cvars read as absent.
    cvar_values: HashMap<String, String>,
    /// Bumped by [`Self::sync_cvars`] whenever a bound cvar changes; the
    /// resolved-variant cache below is dropped with it.
    variant_generation: u64,
    /// Base ShaderId → the cvar-driven variant id for the current values
    /// (filled by [`Self::ensure_cvar_variants`]). Absent = the shader
    /// declares no `define=` bindings.
    cvar_variants: HashMap<ShaderId, ShaderId>,
}

impl ShaderRegistry {
    pub fn new() -> Self {
        Self {
            defs: Vec::new(),
            cache: HashMap::new(),
            shadow_variants: HashMap::new(),
            gbuffer_variants: HashMap::new(),
            cvar_values: HashMap::new(),
            variant_generation: 0,
            cvar_variants: HashMap::new(),
        }
    }

    /// Load (or get cached) shader by path + defines.
    ///
    /// `path` — e.g. `"file://shaders/pbr.wgsl"` or a raw path.
    /// `defines` — preprocessor keys for ubershader variants.
    /// `source` — the raw .wgsl file contents (caller reads the file).
    pub fn load(
        &mut self,
        path: &str,
        defines: &[String],
        source: &str,
        content_root: &Path,
    ) -> Result<ShaderId, String> {
        let defines_key = canonical_defines(defines);
        let cache_key = (path.to_string(), defines_key.clone());

        if let Some(&id) = self.cache.get(&cache_key) {
            return Ok(id);
        }

        match compile_shader_source(path, defines, source, content_root) {
            Ok((meta, wgsl, bindings, fragment_discards, fragment_colour_outputs)) => {
                let id = self.defs.len() as ShaderId + 1;
                self.defs.push(Arc::new(make_shader_def(
                    id,
                    path,
                    meta,
                    Arc::from(source),
                    defines.to_vec(),
                    wgsl,
                    bindings,
                    fragment_discards,
                    fragment_colour_outputs,
                    None,
                )));
                self.cache.insert(cache_key, id);
                crate::upload_log::shader(path, &defines_key);
                Ok(id)
            }
            Err(e) => {
                log::error!(
                    "[shader] '{path}' (defines={defines_key:?}): {e} — using engine error material"
                );
                let (meta, wgsl, bindings, fragment_discards, fragment_colour_outputs) =
                    compile_shader_source(path, &[], ERROR_MESH_WGSL, content_root)
                        .map_err(|e2| format!("engine error shader failed: {e2}"))?;
                let id = self.defs.len() as ShaderId + 1;
                self.defs.push(Arc::new(make_shader_def(
                    id,
                    path,
                    meta,
                    Arc::from(ERROR_MESH_WGSL),
                    Vec::new(),
                    wgsl,
                    bindings,
                    fragment_discards,
                    fragment_colour_outputs,
                    Some(e),
                )));
                self.cache.insert(cache_key, id);
                Ok(id)
            }
        }
    }

    /// Preprocessor define that marks the depth-only shadow-caster variant of
    /// a material shader (`r_shadows 1`).
    pub const SHADOW_CASTER_DEFINE: &'static str = "DEERPUNK_SHADOW_CASTER";

    /// Load (or fetch) the shadow-caster variant of shader `id`: the same
    /// path + defines plus [`Self::SHADOW_CASTER_DEFINE`], compiled from the
    /// source the base variant was loaded from. `None` when `id` is unknown
    /// or the variant fails to compile. Call once after `load` (material
    /// resolve time) so the mesh passes can pick the variant by
    /// [`Self::shadow_variant`] later.
    pub fn load_shadow_variant(&mut self, id: ShaderId, content_root: &Path) -> Option<ShaderId> {
        if let Some(&shadow) = self.shadow_variants.get(&id) {
            return Some(shadow);
        }
        let def = self.get(id)?;
        let mut defines = def.defines.clone();
        if !defines.iter().any(|d| d == Self::SHADOW_CASTER_DEFINE) {
            defines.push(Self::SHADOW_CASTER_DEFINE.to_string());
        }
        let source = def.source.clone();
        let path = def.path.clone();
        let shadow = self.load(&path, &defines, &source, content_root).ok()?;
        self.shadow_variants.insert(id, shadow);
        Some(shadow)
    }

    /// The shadow-caster variant of `id` (see [`Self::load_shadow_variant`]).
    pub fn shadow_variant(&self, id: ShaderId) -> Option<ShaderId> {
        self.shadow_variants.get(&id).copied()
    }

    /// Ensure every loaded shader variant has its shadow-caster variant.
    /// Called per frame while `r_shadows` is on (from the client's extract,
    /// where the registry is `&mut`), which covers shaders that loaded while
    /// shadows were off and runtime loads/hot reloads. With `r_shadows 0`
    /// nothing compiles. No-op cost per call: one map lookup per base def.
    /// Variants that already carry the `DEERPUNK_GBUFFER` define are skipped:
    /// the shadow pass draws the caster variants of the *base* shaders, never
    /// of their G-buffer twins.
    pub fn ensure_shadow_variants(&mut self, content_root: &Path) {
        let defs = self.defs.len() as ShaderId;
        for id in 1..=defs {
            let needs_variant = self.get(id).is_some_and(|def| {
                !def.defines
                    .iter()
                    .any(|d| d == Self::SHADOW_CASTER_DEFINE || d == Self::GBUFFER_DEFINE)
            });
            if needs_variant {
                self.load_shadow_variant(id, content_root);
            }
        }
    }

    /// Preprocessor define that marks the G-buffer variant of a material
    /// shader (`r_gbuffer 1`): the fragment returns the geometry-prepass
    /// outputs (`internal://shaders/inc/gbuffer.wgsl`) instead of a colour.
    pub const GBUFFER_DEFINE: &'static str = "DEERPUNK_GBUFFER";

    /// Load (or fetch) the G-buffer variant of shader `id`: the same path +
    /// defines plus [`Self::GBUFFER_DEFINE`], compiled from the source the
    /// base variant was loaded from. `None` when `id` is unknown or the
    /// variant fails to compile. The geometry prepass picks the variant by
    /// [`Self::gbuffer_variant`] when it builds pipelines.
    pub fn load_gbuffer_variant(&mut self, id: ShaderId, content_root: &Path) -> Option<ShaderId> {
        if let Some(&gbuffer) = self.gbuffer_variants.get(&id) {
            return Some(gbuffer);
        }
        let def = self.get(id)?;
        let mut defines = def.defines.clone();
        if !defines.iter().any(|d| d == Self::GBUFFER_DEFINE) {
            defines.push(Self::GBUFFER_DEFINE.to_string());
        }
        let source = def.source.clone();
        let path = def.path.clone();
        let gbuffer = self.load(&path, &defines, &source, content_root).ok()?;
        self.gbuffer_variants.insert(id, gbuffer);
        Some(gbuffer)
    }

    /// The G-buffer variant of `id` (see [`Self::load_gbuffer_variant`]).
    pub fn gbuffer_variant(&self, id: ShaderId) -> Option<ShaderId> {
        self.gbuffer_variants.get(&id).copied()
    }

    /// Ensure every loaded shader variant has its G-buffer variant. Called
    /// per frame while `r_gbuffer` is on (from the client's extract, where
    /// the registry is `&mut`); off, nothing compiles. Variants that already
    /// carry the `DEERPUNK_SHADOW_CASTER` define are skipped — the caster
    /// twins never draw into the geometry prepass, and the shadow ensure in
    /// turn skips G-buffer variants, so the two never cross-compile.
    pub fn ensure_gbuffer_variants(&mut self, content_root: &Path) {
        let defs = self.defs.len() as ShaderId;
        for id in 1..=defs {
            let needs_variant = self.get(id).is_some_and(|def| {
                !def.defines
                    .iter()
                    .any(|d| d == Self::GBUFFER_DEFINE || d == Self::SHADOW_CASTER_DEFINE)
            });
            if needs_variant {
                self.load_gbuffer_variant(id, content_root);
            }
        }
    }

    /// Learn the current values of every cvar a loaded shader binds
    /// (`define=NAME:cvar`). The host calls this per rendered frame at its
    /// cvar-forwarding point (the same place the renderer's other `r_*`
    /// knobs sync), before the client's extract. Only bound cvars are read —
    /// shaders that declare none never react to a cvar change.
    ///
    /// A changed value bumps [`Self::variant_generation`] and drops the
    /// resolved-variant cache; [`Self::ensure_cvar_variants`] then compiles
    /// the newly active define-sets before the next draw.
    pub fn sync_cvars(&mut self, cvar: &CvarSystem) {
        // The common case — no loaded shader binds a cvar — must not pay the
        // name collection each frame.
        if self.defs.iter().all(|d| d.meta.cvar_defines.is_empty()) {
            return;
        }
        let mut names: HashSet<&str> = HashSet::new();
        for def in &self.defs {
            for binding in &def.meta.cvar_defines {
                names.insert(&binding.cvar);
            }
        }
        let mut changed = false;
        for name in names {
            let value = cvar.get_string(name).unwrap_or_default();
            if self.cvar_values.get(name).map(String::as_str) != Some(value.as_str()) {
                log::info!(
                    "[shader] cvar '{name}' := '{value}' — shader variant generation {}",
                    self.variant_generation + 1
                );
                self.cvar_values.insert(name.to_string(), value);
                changed = true;
            }
        }
        if changed {
            self.variant_generation += 1;
            self.cvar_variants.clear();
        }
    }

    /// The registry's cvar-driven variant generation: bumped on every change
    /// of a bound cvar (see [`Self::sync_cvars`]).
    pub fn variant_generation(&self) -> u64 {
        self.variant_generation
    }

    /// Defines of `id`'s cvar-driven variant at the current cvar values: the
    /// def's own defines plus every `define=NAME:cvar` whose cvar is truthy.
    /// `None` when the shader declares no bindings.
    fn cvar_variant_defines(&self, id: ShaderId) -> Option<Vec<String>> {
        let def = self.get(id)?;
        if def.meta.cvar_defines.is_empty() {
            return None;
        }
        let mut defines = def.defines.clone();
        for binding in &def.meta.cvar_defines {
            if cvar_truthy(self.cvar_values.get(&binding.cvar).map(String::as_str))
                && !defines.iter().any(|d| d == &binding.define)
            {
                defines.push(binding.define.clone());
            }
        }
        Some(defines)
    }

    /// Compile the cvar-driven variant of every loaded shader that declares
    /// `define=` bindings, for the define-set the current cvar values select.
    /// Called per rendered frame from the client's extract (where the
    /// registry is `&mut`), after [`Self::sync_cvars`] — same lazy scheme as
    /// the shadow-caster and G-buffer ensures. [`Self::load`]'s (path,
    /// defines) cache makes a re-ensure one map lookup per shader; a compiled
    /// define-set survives toggles in both directions.
    pub fn ensure_cvar_variants(&mut self, content_root: &Path) {
        for id in 1..=self.defs.len() as ShaderId {
            let Some(def) = self.get(id) else { continue };
            // Shadow-caster / G-buffer twins share the source's `#@shader`
            // meta, so they would re-derive the same variants; their base
            // ensure already compiles the twins of every variant (see
            // `ensure_shadow_variants` / `ensure_gbuffer_variants`).
            if def
                .defines
                .iter()
                .any(|d| d == &Self::SHADOW_CASTER_DEFINE || d == &Self::GBUFFER_DEFINE)
            {
                continue;
            }
            let Some(defines) = self.cvar_variant_defines(id) else {
                continue;
            };
            let path = def.path.clone();
            let source = def.source.clone();
            let variant = self.load(&path, &defines, &source, content_root).ok();
            if let Some(variant) = variant {
                self.cvar_variants.insert(id, variant);
            }
        }
    }

    /// The shader id the mesh passes draw `id` with: its cvar-driven variant
    /// for the current cvar values ([`Self::ensure_cvar_variants`] compiles
    /// it in extract), or `id` when the shader declares no `define=` bindings
    /// or the active define-set is not compiled yet. Cheap — no compilation,
    /// one map lookup — so the draw loop resolves it per `CommandGroup`, and
    /// every mesh pipeline cache keys on the returned id.
    pub fn variant_for(&self, id: ShaderId) -> ShaderId {
        self.cvar_variants.get(&id).copied().unwrap_or(id)
    }

    /// Any loaded mesh shader samples `@group(2) @binding(14)` — the camera
    /// depth snapshot the mesh lighting bind group binds. The depth-snapshot
    /// pass skips when this is false (a game whose shaders never declare the
    /// binding never pays the copy).
    pub fn uses_camera_depth_snapshot(&self) -> bool {
        self.defs.iter().any(|d| {
            d.bindings.iter().any(|b| {
                b.group == 2 && b.binding == 14 && b.visibility != BindingVisibility::Vertex
            })
        })
    }

    /// Get a shader def by id.
    pub fn get(&self, id: ShaderId) -> Option<&Arc<ShaderDef>> {
        if id == 0 {
            return None;
        }
        self.defs.get(id as usize - 1)
    }

    /// Find a shader by path + defines (reverse lookup of the cache).
    pub fn get_by_path(&self, path: &str, defines: &[String]) -> Option<&Arc<ShaderDef>> {
        let defines_key = canonical_defines(defines);
        let key = (path.to_string(), defines_key);
        let &id = self.cache.get(&key)?;
        self.get(id)
    }

    /// Number of loaded shader variants.
    pub fn len(&self) -> usize {
        self.defs.len()
    }

    /// Human-readable shader path for HUD (`r_speeds 3`).
    pub fn path_for_id(&self, id: ShaderId) -> Option<&str> {
        self.get(id).map(|d| d.path.as_str())
    }

    /// All cached `(path, defines_key)` pairs (for hot-reload).
    pub fn cached_variants(&self) -> Vec<(String, String)> {
        self.cache.keys().cloned().collect()
    }

    /// Recompile WGSL for an already-loaded variant (same [`ShaderId`], new source).
    pub fn reload(
        &mut self,
        path: &str,
        defines: &[String],
        source: &str,
        content_root: &Path,
    ) -> Result<ShaderId, String> {
        let defines_key = canonical_defines(defines);
        let cache_key = (path.to_string(), defines_key.clone());
        let id = self
            .cache
            .get(&cache_key)
            .copied()
            .ok_or_else(|| format!("shader not loaded: {path}"))?;

        match compile_shader_source(path, defines, source, content_root) {
            Ok((meta, wgsl, bindings, fragment_discards, fragment_colour_outputs)) => {
                self.defs[id as usize - 1] = Arc::new(make_shader_def(
                    id,
                    path,
                    meta,
                    Arc::from(source),
                    defines.to_vec(),
                    wgsl,
                    bindings,
                    fragment_discards,
                    fragment_colour_outputs,
                    None,
                ));
            }
            Err(e) => {
                log::error!(
                    "[shader] reload '{path}' (defines={defines_key:?}): {e} — using engine error material"
                );
                let (meta, wgsl, bindings, fragment_discards, fragment_colour_outputs) =
                    compile_shader_source(path, &[], ERROR_MESH_WGSL, content_root)
                        .map_err(|e2| format!("engine error shader failed: {e2}"))?;
                self.defs[id as usize - 1] = Arc::new(make_shader_def(
                    id,
                    path,
                    meta,
                    Arc::from(ERROR_MESH_WGSL),
                    Vec::new(),
                    wgsl,
                    bindings,
                    fragment_discards,
                    fragment_colour_outputs,
                    Some(e),
                ));
            }
        }
        Ok(id)
    }
}

impl Default for ShaderRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaderDef {
    /// The `#@vertex` layout; mesh passes always carry one, because the
    /// preprocessor rejects a mesh shader without the line.
    pub fn mesh_vertex_layout(&self) -> Option<&VertexLayoutSpec> {
        self.vertex_layout.as_ref()
    }

    /// Skinned opaque mesh: bone palette in group 0 binding 1 (`mesh_skinned` layout).
    pub fn uses_skinned_mesh_vertex(&self) -> bool {
        if self.meta.skinned {
            return true;
        }
        self.meta.pass == Some(RenderPass::MeshOpaque)
            && self
                .bindings
                .iter()
                .any(|b| b.group == 0 && b.binding == 1 && b.kind == BindingKind::Uniform)
    }

    /// `#@shader pass=mesh_transparent` — alpha blend, depth write off.
    pub fn mesh_transparent(&self) -> bool {
        self.meta.pass == Some(RenderPass::MeshTransparent)
    }

    /// `#@shader blend=additive` — additive instead of alpha blending.
    pub fn additive_blend(&self) -> bool {
        self.meta.blend == BlendMode::Additive
    }

    /// `#@shader cull=...` face-culling mode of the mesh pipelines
    /// ([`CullMode::Auto`] = per-pass default).
    pub fn mesh_cull(&self) -> CullMode {
        self.meta.cull
    }

    /// `#@shader depth=none` — the draw ignores the depth buffer (always
    /// passes, never writes) in every mesh pipeline it reaches.
    pub fn mesh_depth_test(&self) -> bool {
        self.meta.depth != ShaderDepth::None
    }

    pub fn mesh_queue(&self) -> u32 {
        self.meta.queue
    }
}

/// The shader facts the geometry-prepass pipeline of `shader_id` builds
/// from: `(def, colour_outputs)`. With a `DEERPUNK_GBUFFER` variant whose
/// fragment writes both colour outputs, the def is the *variant* (its WGSL
/// and `fragment_discards` drive the MRT pipeline); otherwise the base def
/// with `colour_outputs = 0` — the depth-only behaviour, with the two pass
/// targets riding along write-masked off. Tested by
/// `gbuffer_pipeline_facts_follow_variant_outputs`.
pub fn gbuffer_pipeline_facts(
    shaders: &ShaderRegistry,
    shader_id: ShaderId,
) -> (Arc<ShaderDef>, u32) {
    let base = shaders
        .get(shader_id)
        .expect("scene slot shader_id not in ShaderRegistry");
    shaders
        .gbuffer_variant(shader_id)
        .and_then(|id| shaders.get(id))
        .filter(|variant| variant.fragment_colour_outputs >= 2)
        .map(|variant| (variant.clone(), variant.fragment_colour_outputs))
        .unwrap_or_else(|| (base.clone(), 0))
}

/// Canonicalize defines: sorted, comma-joined. Empty → "".
fn canonical_defines(defines: &[String]) -> String {
    if defines.is_empty() {
        return String::new();
    }
    let mut sorted: Vec<&str> = defines.iter().map(|s| s.as_str()).collect();
    sorted.sort_unstable();
    sorted.join(",")
}

/// Truthiness of a cvar value as a shader define switch: a numeric value is
/// on when non-zero (`r_fullbright 1`), a word value when it reads like the
/// boolean literals (`1/true/yes/on`); absent or empty is off.
fn cvar_truthy(value: Option<&str>) -> bool {
    let Some(value) = value else {
        return false;
    };
    let value = value.trim();
    if value.is_empty() {
        return false;
    }
    if let Ok(number) = value.parse::<f32>() {
        return number != 0.0;
    }
    matches!(value.to_lowercase().as_str(), "true" | "yes" | "on")
}

fn compile_shader_source(
    path: &str,
    defines: &[String],
    source: &str,
    content_root: &Path,
) -> Result<(ShaderMeta, String, Vec<BindingEntry>, bool, u32), String> {
    let base = ShaderPreprocessor::shader_include_base(content_root, path);
    let preprocessed = ShaderPreprocessor::process_at(source, defines, base.as_deref())
        .map_err(|e| format!("shader preprocess '{path}': {e}"))?;
    let module = parse_and_validate(&preprocessed.wgsl)?;
    let bindings = reflect_bindings(&module);
    let fragment_discards = module_fragment_discards(&module);
    let fragment_colour_outputs = module_fragment_colour_outputs(&module);
    Ok((
        preprocessed.meta,
        preprocessed.wgsl,
        bindings,
        fragment_discards,
        fragment_colour_outputs,
    ))
}

#[allow(clippy::too_many_arguments)]
fn make_shader_def(
    id: ShaderId,
    path: &str,
    meta: ShaderMeta,
    source: Arc<str>,
    defines: Vec<String>,
    wgsl: String,
    bindings: Vec<BindingEntry>,
    fragment_discards: bool,
    fragment_colour_outputs: u32,
    compile_error: Option<String>,
) -> ShaderDef {
    // A mesh pass without `#@vertex` never reaches this point: the preprocessor rejects it.
    let vertex_layout = meta.vertex_layout.clone();
    ShaderDef {
        id,
        path: path.to_string(),
        meta,
        source,
        defines,
        wgsl,
        bindings,
        compile_error,
        vertex_layout,
        fragment_discards,
        fragment_colour_outputs,
    }
}

/// Parse the WGSL and validate it, catching errors early.
fn parse_and_validate(wgsl: &str) -> Result<naga::Module, String> {
    use naga::valid::{Capabilities, ValidationFlags, Validator};
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| format!("naga parse: {e:?}"))?;
    let _ = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("naga validate: {e:?}"))?;
    Ok(module)
}

/// Colour output count of the module's `fs_main` entry point: 2 for a
/// G-buffer variant (the `GbufferOut` struct at locations 0/1), 1 for the
/// plain colour form, 0 for a fragment without outputs. The count is what
/// the geometry prepass keys the write masks on; outputs at other locations
/// never occur in mesh shaders.
pub(crate) fn module_fragment_colour_outputs(module: &naga::Module) -> u32 {
    let Some(ep) = module.entry_points.iter().find(|ep| ep.name == "fs_main") else {
        return 0;
    };
    let Some(result_ty) = &ep.function.result else {
        return 0;
    };
    let naga::TypeInner::Struct { members, .. } = &module.types[result_ty.ty].inner else {
        // A bare fragment result: one `@location(0)` output.
        return 1;
    };
    members
        .iter()
        .filter_map(|member| match member.binding {
            Some(naga::Binding::Location { location, .. }) => Some(location),
            _ => None,
        })
        .max()
        .map_or(0, |last| last + 1)
}

/// True when any function of the module contains a `discard` statement
/// (`naga::Statement::Kill`), nested blocks included. Over-approximates: the
/// occlusion depth prepass keeps such fragment stages, never drops one.
pub(crate) fn module_fragment_discards(module: &naga::Module) -> bool {
    fn block_discards(block: &naga::Block) -> bool {
        block.iter().any(|statement| match statement {
            naga::Statement::Kill => true,
            naga::Statement::Block(inner) => block_discards(inner),
            naga::Statement::If { accept, reject, .. } => {
                block_discards(accept) || block_discards(reject)
            }
            naga::Statement::Switch { cases, .. } => {
                cases.iter().any(|case| block_discards(&case.body))
            }
            naga::Statement::Loop {
                body,
                continuing,
                break_if: _,
            } => block_discards(body) || block_discards(continuing),
            _ => false,
        })
    }
    // Entry points (`@fragment fs_main`, …) live outside `module.functions`.
    module
        .functions
        .iter()
        .any(|(_, function)| block_discards(&function.body))
        || module
            .entry_points
            .iter()
            .any(|entry| block_discards(&entry.function.body))
}

/// Reflect bind group entries from a parsed naga module.
///
/// Extracts all `@group(N) @binding(M)` resource bindings.
fn reflect_bindings(module: &naga::Module) -> Vec<BindingEntry> {
    let mut entries = Vec::new();

    // Walk module types and global variables for @group/@binding.
    for (_, var) in module.global_variables.iter() {
        let Some(binding) = &var.binding else {
            continue;
        };
        let group = binding.group;
        let binding_idx = binding.binding;

        let (kind, array) = classify_binding(&module, var);
        let visibility = if var.space == naga::AddressSpace::Uniform {
            BindingVisibility::All
        } else {
            BindingVisibility::Fragment
        };

        entries.push(BindingEntry {
            group,
            binding: binding_idx,
            kind,
            array,
            visibility,
        });
    }

    entries.sort_by_key(|e| (e.group, e.binding));
    entries
}

/// Classify a naga global variable into a BindingKind, plus whether it is a
/// `binding_array` (`array == true`; `kind` then describes the element type).
fn classify_binding(module: &naga::Module, var: &naga::GlobalVariable) -> (BindingKind, bool) {
    fn image_kind(dim: naga::ImageDimension, arrayed: bool) -> BindingKind {
        match (dim, arrayed) {
            (naga::ImageDimension::D2, true) => BindingKind::Texture2dArray,
            (naga::ImageDimension::D2, false) => BindingKind::Texture2d,
            (naga::ImageDimension::Cube, _) => BindingKind::TextureCube,
            _ => BindingKind::Texture2d,
        }
    }
    match &module.types[var.ty].inner {
        naga::TypeInner::Image { dim, arrayed, .. } => (image_kind(*dim, *arrayed), false),
        naga::TypeInner::Sampler { .. } => (BindingKind::Sampler, false),
        naga::TypeInner::BindingArray { base, .. } => {
            let kind = match &module.types[*base].inner {
                naga::TypeInner::Image { dim, arrayed, .. } => image_kind(*dim, *arrayed),
                _ => BindingKind::Storage,
            };
            (kind, true)
        }
        // Buffers: naga keeps the pointee type on the global (`array<..>` /
        // `struct ..`); storage buffers report [`BindingKind::Storage`].
        naga::TypeInner::Array { .. } | naga::TypeInner::Struct { .. } => {
            let kind = if matches!(var.space, naga::AddressSpace::Storage { .. }) {
                BindingKind::Storage
            } else {
                BindingKind::Uniform
            };
            (kind, false)
        }
        _ => (BindingKind::Uniform, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_and_reflect() {
        let src = r#"#@shader pass=mesh_opaque queue=1000
#@vertex position float3

#@prop _BaseColor color [1,1,1,1]
@group(0) @binding(0) var<uniform> u_material: MaterialUniform;

#@prop _BaseMap texture2d white
@group(0) @binding(1) var base_map: texture_2d<f32>;

@group(0) @binding(2) var samp: sampler;

struct MaterialUniform {
    base_color: vec4<f32>,
};

@vertex
fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos, 1.0);
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return u_material.base_color;
}
"#;
        let mut reg = ShaderRegistry::new();
        let id = reg.load("test.wgsl", &[], src, Path::new(".")).unwrap();
        let def = reg.get(id).unwrap();
        assert_eq!(def.meta.pass, Some(RenderPass::MeshOpaque));
        assert_eq!(def.meta.properties.len(), 2);
        assert_eq!(def.bindings.len(), 3);
        assert_eq!(def.bindings[0].binding, 0);
        assert_eq!(def.bindings[0].kind, BindingKind::Uniform);
        assert!(!def.bindings[0].array);
        assert_eq!(def.bindings[1].binding, 1);
        assert_eq!(def.bindings[1].kind, BindingKind::Texture2d);
        assert!(!def.bindings[1].array);
        assert_eq!(def.bindings[2].binding, 2);
        assert_eq!(def.bindings[2].kind, BindingKind::Sampler);
        assert!(!def.bindings[2].array);
    }

    /// A `define=NAME:cvar` shader compiles one variant per active
    /// define-set: `variant_for` follows the bound cvar, the base def (and
    /// the materials holding its id) never change, and a shader without
    /// `define=` stays untouched by the same cvar.
    #[test]
    fn cvar_variant_follows_bound_cvar() {
        let lit_src = r#"#@shader pass=mesh_opaque define=FULLBRIGHT:r_fullbright
#@vertex position float3
@vertex fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(pos, 1.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> {
    #ifdef FULLBRIGHT
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    #else
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
    #endif
}
"#;
        let plain_src = r#"#@shader pass=mesh_opaque queue=1000
#@vertex position float3
@vertex fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(pos, 1.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.5); }
"#;
        let cvar = CvarSystem::new();
        let mut reg = ShaderRegistry::new();
        let base = reg.load("test.wgsl", &[], lit_src, Path::new(".")).unwrap();
        let plain = reg
            .load("plain.wgsl", &[], plain_src, Path::new("."))
            .unwrap();
        assert_eq!(reg.get(base).unwrap().meta.cvar_defines.len(), 1);
        assert!(reg.get(plain).unwrap().meta.cvar_defines.is_empty());

        // No value learned yet: the base id draws, nothing new compiles.
        reg.sync_cvars(&cvar);
        reg.ensure_cvar_variants(Path::new("."));
        assert_eq!(reg.variant_for(base), base);
        assert_eq!(reg.variant_for(plain), plain);

        // Cvar on: a FULLBRIGHT variant compiles and the draw resolves it;
        // the base WGSL keeps its lit branch.
        cvar.set_or_create("r_fullbright", "1");
        reg.sync_cvars(&cvar);
        reg.ensure_cvar_variants(Path::new("."));
        let variant = reg.variant_for(base);
        assert_ne!(variant, base);
        let def = reg.get(variant).unwrap();
        assert!(def.defines.iter().any(|d| d == "FULLBRIGHT"));
        assert!(def.wgsl.contains("vec4<f32>(1.0, 0.0, 0.0, 1.0)"));
        assert!(!def.wgsl.contains("#ifdef"));
        assert!(reg
            .get(base)
            .unwrap()
            .wgsl
            .contains("vec4<f32>(0.0, 1.0, 0.0, 1.0)"));
        assert_eq!(
            reg.variant_for(plain),
            plain,
            "shader without define= never reacts"
        );

        // Cvar off again: the base id draws (its compiled set is cached).
        cvar.set_or_create("r_fullbright", "0");
        reg.sync_cvars(&cvar);
        reg.ensure_cvar_variants(Path::new("."));
        assert_eq!(reg.variant_for(base), base);

        // And back on: the first variant is reused, not recompiled.
        cvar.set_or_create("r_fullbright", "1");
        reg.sync_cvars(&cvar);
        reg.ensure_cvar_variants(Path::new("."));
        assert_eq!(reg.variant_for(base), variant);
    }

    /// `binding_array` bindings report the element kind with `array == true`;
    /// storage SSBOs report `Storage` (texture-set / mesh-globals layout).
    #[test]
    fn binding_array_reflects_element_kind() {
        let src = r#"enable wgpu_binding_array;
#@shader pass=mesh_opaque queue=1000
#@vertex position float3
struct MaterialData {
    color: vec4<f32>,
};
struct LightsUniform2 {
    count: u32,
};
@group(1) @binding(0) var<storage, read> materials: array<MaterialData>;
@group(1) @binding(1) var u_albedo: binding_array<texture_2d_array<f32>, 8>;
@group(1) @binding(2) var u_2d: binding_array<texture_2d<f32>, 4>;
@group(1) @binding(3) var samp: sampler;
@group(2) @binding(0) var<uniform> lights_u: LightsUniform2;
@vertex fn vs_main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;
        let mut reg = ShaderRegistry::new();
        let id = reg.load("arr.wgsl", &[], src, Path::new(".")).unwrap();
        let def = reg.get(id).unwrap();
        let find = |g: u32, b: u32| {
            def.bindings
                .iter()
                .find(|e| e.group == g && e.binding == b)
                .unwrap()
        };
        let materials = find(1, 0);
        assert_eq!(materials.kind, BindingKind::Storage);
        assert!(!materials.array);
        let albedo = find(1, 1);
        assert_eq!(albedo.kind, BindingKind::Texture2dArray);
        assert!(albedo.array);
        let plain_2d = find(1, 2);
        assert_eq!(plain_2d.kind, BindingKind::Texture2d);
        assert!(plain_2d.array);
        assert_eq!(find(1, 3).kind, BindingKind::Sampler);
        assert!(!find(1, 3).array);
        assert_eq!(find(2, 0).kind, BindingKind::Uniform);
    }

    #[test]
    fn broken_shader_uses_error_material() {
        let mut reg = ShaderRegistry::new();
        let id = reg
            .load("bad.wgsl", &[], "not valid wgsl {{{", Path::new("."))
            .unwrap();
        let def = reg.get(id).unwrap();
        assert!(def.compile_error.is_some());
        assert!(def.wgsl.contains("0.92, 0.08, 0.78"));
    }

    #[test]
    fn cache_dedup() {
        let src = r#"#@shader pass=mesh_opaque queue=0
#@vertex position float3
@group(0) @binding(0) var<uniform> u: f32;
@vertex fn vs(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;
        let mut reg = ShaderRegistry::new();
        let id1 = reg.load("a.wgsl", &[], src, Path::new(".")).unwrap();
        let id2 = reg.load("a.wgsl", &[], src, Path::new(".")).unwrap();
        assert_eq!(id1, id2);
    }

    /// `discard` detection drives the depth prepass: a discarding fragment
    /// stage survives in the depth-only pipeline (cutout texels must not
    /// write depth), a plain one is dropped. Nested blocks count too.
    #[test]
    fn fragment_discards_flags_kill_statements() {
        let plain = r#"#@shader pass=mesh_opaque queue=0
#@vertex position float3
@group(0) @binding(0) var<uniform> u: f32;
@vertex fn vs(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;
        let cutout = r#"#@shader pass=mesh_opaque queue=0
#@vertex position float3
@group(0) @binding(0) var<uniform> u: f32;
@vertex fn vs(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    if (uv.x < 0.5) {
        discard;
    }
    return vec4<f32>(1.0);
}
"#;
        let mut reg = ShaderRegistry::new();
        let plain_id = reg.load("plain.wgsl", &[], plain, Path::new(".")).unwrap();
        assert!(!reg.get(plain_id).unwrap().fragment_discards);
        let cutout_id = reg
            .load("cutout.wgsl", &[], cutout, Path::new("."))
            .unwrap();
        assert!(reg.get(cutout_id).unwrap().fragment_discards);
    }

    /// The G-buffer variant of a shader with the fragment ifdef: compiled
    /// lazily with the define, its fragment analysis reports the two colour
    /// outputs of the G-buffer struct, and the geometry-prepass pipeline
    /// facts select it. Mirrors the showcase `mesh.wgsl` shape.
    #[test]
    fn gbuffer_variant_facts_follow_fragment_outputs() {
        let src = r#"#@shader pass=mesh_opaque queue=1000
#@vertex position float3
#ifdef DEERPUNK_GBUFFER
#include "internal://shaders/inc/gbuffer.wgsl"
#endif
@vertex fn vs_main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
#ifdef DEERPUNK_GBUFFER
@fragment fn fs_main() -> GbufferOut {
    return gbuffer_out(vec3<f32>(0.0, 1.0, 0.0), 0.5, vec3<f32>(1.0), 0.0);
}
#else
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
#endif
"#;
        let mut reg = ShaderRegistry::new();
        let id = reg.load("gbuf.wgsl", &[], src, Path::new(".")).unwrap();
        // The base form writes its plain colour output.
        assert_eq!(reg.get(id).unwrap().fragment_colour_outputs, 1);
        assert!(reg.gbuffer_variant(id).is_none());

        reg.ensure_gbuffer_variants(Path::new("."));
        let variant = reg
            .gbuffer_variant(id)
            .expect("gbuffer variant compiled lazily");
        assert_ne!(variant, id);
        let vdef = reg.get(variant).unwrap();
        assert_eq!(vdef.fragment_colour_outputs, 2);
        assert!(vdef
            .defines
            .iter()
            .any(|d| d == ShaderRegistry::GBUFFER_DEFINE));
        let (facts_def, outputs) = gbuffer_pipeline_facts(&reg, id);
        assert_eq!(facts_def.id, variant);
        assert_eq!(outputs, 2);
    }

    /// A shader without the G-buffer ifdef: its variant compiles (same WGSL,
    /// define set) but the fragment still writes a plain colour — the
    /// pipeline facts stay with the base def and zero outputs, i.e. the two
    /// pass targets ride along write-masked off (depth-only behaviour).
    #[test]
    fn gbuffer_facts_fall_back_to_base_without_outputs() {
        let src = r#"#@shader pass=mesh_opaque queue=1000
#@vertex position float3
@vertex fn vs_main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;
        let mut reg = ShaderRegistry::new();
        let id = reg.load("plain.wgsl", &[], src, Path::new(".")).unwrap();
        reg.ensure_gbuffer_variants(Path::new("."));
        assert!(reg.gbuffer_variant(id).is_some());
        let (facts_def, outputs) = gbuffer_pipeline_facts(&reg, id);
        assert_eq!(facts_def.id, id);
        assert_eq!(outputs, 0);
    }

    /// The two lazy ensures must not cross-compile each other's variants:
    /// the shadow pass draws caster variants of the *base* shaders, the
    /// geometry prepass G-buffer variants of them, never the combination.
    #[test]
    fn gbuffer_and_shadow_variants_do_not_cross_compile() {
        let src = r#"#@shader pass=mesh_opaque queue=1000
#@vertex position float3
@vertex fn vs_main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;
        let mut reg = ShaderRegistry::new();
        let id = reg.load("plain.wgsl", &[], src, Path::new(".")).unwrap();
        let root = Path::new(".");
        reg.ensure_gbuffer_variants(root);
        reg.ensure_shadow_variants(root);
        let gbuffer = reg.gbuffer_variant(id).expect("gbuffer variant");
        let caster = reg.shadow_variant(id).expect("caster variant");
        // Neither ensure compiles a variant of the other's variant, and a
        // base def is never twinned twice.
        assert!(reg.shadow_variant(gbuffer).is_none());
        assert!(reg.gbuffer_variant(caster).is_none());
        let defs_before = reg.len();
        reg.ensure_gbuffer_variants(root);
        reg.ensure_shadow_variants(root);
        assert_eq!(reg.len(), defs_before, "re-running the ensures compiles");
    }
}
#[cfg(test)]
mod billboard_gpu_tests {
    const INTERNAL: &str = "../engine-resource/assets/internal";

    fn internal_path(rel: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(INTERNAL)
            .join(rel)
    }

    fn compile(path: &str, rel: &str) -> Result<(), String> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(INTERNAL);
        let src = std::fs::read_to_string(internal_path(rel))
            .unwrap_or_else(|e| panic!("{rel} on disk: {e}"));
        super::compile_shader_source(path, &[], &src, &root).map(|_| ())
    }

    /// The native instanced particle shader (static quad + 72-byte
    /// `GpuParticle` instances) must survive preprocess + naga reflect.
    #[test]
    fn internal_billboard_instanced_shader_reflects() {
        let res = compile(
            "internal://shaders/particles/billboard_instanced.wgsl",
            "shaders/particles/billboard_instanced.wgsl",
        );
        assert!(res.is_ok(), "billboard_instanced.wgsl: {:?}", res.err());
    }
}
