//! Material store — client-side material asset storage with GPU upload.
//!
//! Path → [`MaterialHandle`] → [`GpuMaterialIndex`]. One asset shared by N
//! entities. Dedup by path and content hash. No allocs in hot path (index lookup).
//!
//! See `.tasks/todo/TASK-003` and `TASK-004` for the full design.

use std::collections::HashMap;

use deerpunk_engine_common::material::{
    MaterialAsset, MaterialHandle, PropertyValueSer, RenderPass, ShaderId, ShaderMeta,
    TextureFilter,
};
use deerpunk_engine_common::MeshTexture;

use crate::material_allocator::{MaterialAllocator, MaterialGpuEntry, MATERIAL_WHITE_ID};
use crate::shader_registry::ShaderRegistry;
use crate::texture_pool::{
    is_default_slot, with_linear_filter, COLOR_TEX_FORMAT, DATA_TEX_FORMAT, DEFAULT_EMISSIVE,
    DEFAULT_NORMAL, DEFAULT_ORM, FILTER_LINEAR_BIT,
};

/// Resolved property value — textures resolved to GPU slots, scalars inline.
#[derive(Clone, Debug)]
pub enum PropertyValue {
    Float(f32),
    Color([f32; 4]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    /// Resolved texture slot in the renderer's texture pool.
    Texture(MeshTexture),
}

/// One material entry in the store.
pub struct MaterialEntry {
    pub shader: ShaderId,
    /// Resolved properties, indexed by position in ShaderMeta.properties.
    pub props: Vec<PropertyValue>,
    /// GPU SSBO row index (lazy, 0 = not yet uploaded).
    pub gpu_index: u32,
    /// Incremented on reload; invalidates cached GPU state.
    pub generation: u64,
    /// Resolved texture slots for scene slots (filled during property resolution).
    pub albedo: MeshTexture,
    pub normal: MeshTexture,
    pub orm: MeshTexture,
    pub emissive: MeshTexture,
    /// Extra linear data maps (`_DataMap0..2`), defaulting to the pool's
    /// linear white (`DEFAULT_ORM`).
    pub data_maps: [MeshTexture; 3],
    /// Resolved scalar params for the GPU SSBO entry.
    pub color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Extra scalar params (`params.zw` of the GPU row): float shader props
    /// outside the PBR convention, in declaration order (see
    /// [`fill_draw_fields`]). Legacy channel — the first two custom floats
    /// also land in `custom` below; new shaders read `custom` positionally.
    pub extra_params: [f32; 2],
    /// Free-form custom parameter slots (`custom0..2` of the GPU row): every
    /// non-PBR prop in declaration order, packed sequentially (float 1 slot,
    /// color 4, vec3 3, vec4 4). 12 slots is the row's capacity; extra props
    /// beyond that are dropped.
    pub custom: [f32; 12],
    pub emission: [f32; 4],
    /// From shader `#@shader pass=...` (opaque vs transparent queue, etc.).
    pub render_pass: RenderPass,
    /// Distinct raw slots this material references (see
    /// [`entry_texture_slots`]); drives the texture-slot refcounts.
    texture_slots: Vec<MeshTexture>,
    /// Shader property indices for albedo, normal, ORM, emissive and
    /// `_DataMap0..2` (roles 4..6).
    texture_props: [Option<usize>; 7],
}

impl MaterialEntry {
    /// Create a default entry: every texture slot at the pool's fixed
    /// default for its property (white sRGB albedo, flat normal, white ORM,
    /// white emissive — see `texture_pool::DEFAULT_*`).
    fn white() -> Self {
        Self {
            shader: 0,
            props: Vec::new(),
            gpu_index: 0,
            generation: 0,
            albedo: MeshTexture::WHITE,
            normal: DEFAULT_NORMAL,
            orm: DEFAULT_ORM,
            emissive: DEFAULT_EMISSIVE,
            data_maps: [DEFAULT_ORM; 3],
            color: [1.0; 4],
            metallic: 0.0,
            roughness: 0.5,
            extra_params: [0.0; 2],
            custom: [0.0; 12],
            emission: [0.0; 4],
            render_pass: RenderPass::MeshOpaque,
            texture_slots: Vec::new(),
            texture_props: [None; 7],
        }
    }
}

/// Client-side material store. Owns CPU entries; GPU SSBO rows live in the
/// renderer's shared `MaterialAllocator` (the same table the renderer binds
/// as the texture set's `materials` storage), so both paths read one table.
pub struct MaterialStore {
    /// Index = MaterialHandle - 1. Handle 0 = white/default. `None` = a
    /// released slot, reused by the next created material.
    entries: Vec<Option<MaterialEntry>>,
    /// path → MaterialHandle (dedup by path).
    by_path: HashMap<String, MaterialHandle>,
    /// content hash → MaterialHandle (dedup by content).
    by_hash: HashMap<u64, MaterialHandle>,
    /// GPU texture slots by (format, resource URI): one URI can exist in
    /// both colour spaces (e.g. the same map read as albedo and as ORM data).
    texture_by_uri: HashMap<(wgpu::TextureFormat, String), MeshTexture>,
    /// Live owner count per material handle (see [`Self::retain`] /
    /// [`Self::release`]). Every handle minted by a create path starts with
    /// one owner.
    refs: HashMap<u32, u32>,
    /// Live referencing-material count per raw slot; the slot may go back to
    /// the texture pool when it reaches zero.
    slot_refs: HashMap<u32, u32>,
    row_revision: u64,
}

/// [`MaterialStore::set_texture`] result. As with [`MaterialStore::release`],
/// the caller frees returned GPU resources.
#[derive(Debug, PartialEq, Eq)]
pub enum SetTextureOutcome {
    /// Unknown handle (white / already released).
    InvalidHandle,
    /// `prop_name` is not one of the four texture slots.
    UnknownProp,
    /// Updated; free `row` if nonzero and `freed` if present.
    Updated {
        row: u32,
        freed: Option<MeshTexture>,
    },
}

/// Occupancy snapshot ([`MaterialStore::stats`]) for `memreport`.
#[derive(Clone, Copy, Debug)]
pub struct MaterialStoreStats {
    /// Live materials.
    pub live: usize,
    /// Allocated entry slots (live + released, awaiting reuse).
    pub allocated: usize,
    /// Dedup keys by path.
    pub paths: usize,
    /// Dedup keys by content hash.
    pub content_hashes: usize,
    /// `(format, uri)` → slot texture cache entries.
    pub uri_cache: usize,
    /// Sum of live owner refcounts.
    pub owners: u32,
}

/// A material whose last owner released it: the GPU resources to free.
#[derive(Debug, Default)]
pub struct MaterialRelease {
    /// Material SSBO row to free (`0` = none uploaded — white / never drawn).
    pub gpu_index: u32,
    /// Texture slots that lost their last referencing material; free them
    /// with `Renderer::release_texture_slot`.
    pub textures: Vec<MeshTexture>,
}

/// [`MaterialStore::release`] result.
#[derive(Debug)]
pub enum MaterialReleaseOutcome {
    /// The last owner let go; free these GPU resources.
    Freed(MaterialRelease),
    /// An owner was dropped; other owners keep the material alive.
    StillOwned,
    /// No live material behind the handle (never existed / already freed).
    Unknown,
}

/// Everything [`MaterialStore::reset_reclaim`] frees on a full teardown.
#[derive(Debug, Default)]
pub struct MaterialStoreReclaim {
    /// All referenced texture slots.
    pub textures: Vec<MeshTexture>,
    /// Uploaded material SSBO rows.
    pub rows: Vec<u32>,
}

/// Raw slot value without the filter flag (the canonical slot key).
fn raw_slot(slot: MeshTexture) -> u32 {
    slot.0 & !FILTER_LINEAR_BIT
}

/// Uncompressed pool format a texture property uploads with, by PBR
/// convention: `_NormalMap` and `_ORMMap` are data (linear bytes), `_BaseMap`,
/// `_EmissionMap` and any other property name are colour (sRGB, decoded by
/// the sampler). The texture's format is a property of the texture itself —
/// this mapping decides it from the material schema.
fn prop_texture_format(prop_name: &str) -> wgpu::TextureFormat {
    match prop_name {
        "_NormalMap" | "_ORMMap" | "_DataMap0" | "_DataMap1" | "_DataMap2" => DATA_TEX_FORMAT,
        _ => COLOR_TEX_FORMAT,
    }
}

/// Whether an uncompressed pool format is sRGB (decides the compressed
/// variant of the same colour space).
fn is_srgb_rgba(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
    )
}

/// Distinct raw slots one material references: the four convenience slots
/// plus any texture property, deduplicated (the `_BaseMap` property and the
/// `albedo` field are the same slot). Stored on the entry at creation and
/// consulted again on release, so the refcounts always match. The pool's
/// fixed default slots are never referenced (nothing to free).
fn entry_texture_slots(props: &[PropertyValue], entry: &MaterialEntry) -> Vec<MeshTexture> {
    let mut out: Vec<MeshTexture> = Vec::new();
    let mut push = |slot: MeshTexture| {
        let raw = raw_slot(slot);
        if is_default_slot(raw) {
            return;
        }
        if !out.iter().any(|s| raw_slot(*s) == raw) {
            out.push(MeshTexture(raw));
        }
    };
    push(entry.albedo);
    push(entry.normal);
    push(entry.orm);
    push(entry.emissive);
    push(entry.data_maps[0]);
    push(entry.data_maps[1]);
    push(entry.data_maps[2]);
    for value in props.iter() {
        if let PropertyValue::Texture(slot) = value {
            push(*slot);
        }
    }
    out
}

impl MaterialStore {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            by_path: HashMap::new(),
            by_hash: HashMap::new(),
            texture_by_uri: HashMap::new(),
            refs: HashMap::new(),
            slot_refs: HashMap::new(),
            row_revision: 0,
        }
    }

    /// Drop all loaded materials (client disconnect / map teardown) and
    /// return every GPU resource the caller must free (texture slots and
    /// material SSBO rows). Reload on next `load`; until then no handle is
    /// valid.
    pub fn reset_reclaim(&mut self) -> MaterialStoreReclaim {
        let mut rows: Vec<u32> = self
            .entries
            .iter()
            .filter_map(|e| e.as_ref())
            .filter(|e| e.gpu_index != 0)
            .map(|e| e.gpu_index)
            .collect();
        rows.sort_unstable();
        rows.dedup();
        let mut textures: Vec<MeshTexture> =
            self.slot_refs.keys().map(|&raw| MeshTexture(raw)).collect();
        // URI-cache slots without a referencing material (seeded by
        // `update_texture_uri`, or left behind by a failed create) are
        // freed too.
        textures.extend(
            self.texture_by_uri
                .values()
                .map(|&slot| MeshTexture(raw_slot(slot))),
        );
        textures.sort_by_key(|slot| slot.0);
        textures.dedup();
        self.entries.clear();
        self.by_path.clear();
        self.by_hash.clear();
        self.texture_by_uri.clear();
        self.refs.clear();
        self.slot_refs.clear();
        if !rows.is_empty() {
            self.row_revision = self.row_revision.wrapping_add(1);
        }
        MaterialStoreReclaim { textures, rows }
    }

    /// After shader hot-reload: force GPU material rows to be re-uploaded.
    pub fn bump_shader_generations(&mut self, allocator: &mut MaterialAllocator) {
        for entry in self.entries.iter_mut().filter_map(|e| e.as_mut()) {
            if entry.shader == 0 {
                continue;
            }
            entry.generation += 1;
            if entry.gpu_index != 0 {
                allocator.free_row(std::mem::take(&mut entry.gpu_index));
                self.row_revision = self.row_revision.wrapping_add(1);
            }
        }
    }

    /// Changes when a material still in use may move to another GPU row.
    pub fn row_revision(&self) -> u64 {
        self.row_revision
    }

    /// Already-loaded `.mat` path (no disk read).
    pub fn handle_for_path(&self, path: &str) -> Option<MaterialHandle> {
        self.by_path.get(path).copied()
    }

    /// Register one owner of an existing handle (see [`Self::release`]).
    /// Unknown / white / already-freed handles are refused (no-op), matching
    /// the `get` behaviour.
    pub fn retain(&mut self, handle: MaterialHandle) {
        if handle.is_none() {
            return;
        }
        let live = self
            .entries
            .get(handle.0 as usize - 1)
            .map_or(false, |e| e.is_some());
        if live {
            *self.refs.entry(handle.0).or_insert(0) += 1;
        }
    }

    /// Drop one owner of a handle. When the last owner lets go, the entry is
    /// freed (its slot number is reused by later creations — a released
    /// handle must not be used again, it resolves to white in the meantime)
    /// and [`MaterialReleaseOutcome::Freed`] names the GPU resources to free.
    /// Unknown / white / non-owned handles release nothing (`Unknown`).
    pub fn release(&mut self, handle: MaterialHandle) -> MaterialReleaseOutcome {
        if handle.is_none() {
            return MaterialReleaseOutcome::Unknown;
        }
        let Some(count) = self.refs.get_mut(&handle.0) else {
            return MaterialReleaseOutcome::Unknown;
        };
        *count -= 1;
        if *count > 0 {
            return MaterialReleaseOutcome::StillOwned;
        }
        self.refs.remove(&handle.0);

        let index = handle.0 as usize - 1;
        let Some(entry) = self.entries.get_mut(index).and_then(|e| e.take()) else {
            // No live entry behind an owned handle cannot happen (retain only
            // counts live handles, and a freed entry removes its owners).
            return MaterialReleaseOutcome::Unknown;
        };
        // Only one dedup key points at this handle per map, but a released
        // handle's slot may be reused; drop stale keys now.
        self.by_path.retain(|_, h| *h != handle);
        self.by_hash.retain(|_, h| *h != handle);

        let mut textures = Vec::new();
        for slot in entry.texture_slots {
            if let Some(count) = self.slot_refs.get_mut(&slot.0) {
                *count -= 1;
                if *count == 0 {
                    self.slot_refs.remove(&slot.0);
                    // Forget the URI cache entry so a later resolve of the
                    // same URI uploads into a fresh (possibly reused) slot
                    // instead of aliasing a freed one.
                    self.texture_by_uri.retain(|_, s| raw_slot(*s) != slot.0);
                    textures.push(slot);
                }
            }
        }
        MaterialReleaseOutcome::Freed(MaterialRelease {
            gpu_index: entry.gpu_index,
            textures,
        })
    }

    /// Get or load a material by path. Dedup by path.
    ///
    /// `source` — the raw .mat file contents (JSON or CBOR, caller reads the file).
    /// `shaders` — registry for shader resolution.
    /// `tex_resolver` — resolves texture paths to GPU slots.
    pub fn load(
        &mut self,
        path: &str,
        source: &str,
        shaders: &mut ShaderRegistry,
        tex_resolver: &mut dyn TextureResolver,
    ) -> Result<MaterialHandle, String> {
        if let Some(&h) = self.by_path.get(path) {
            self.retain(h);
            return Ok(h);
        }

        let asset = MaterialAsset::from_json(source)
            .map_err(|e| format!("material parse '{path}': {e}"))?;

        self.create_from_asset(path, &asset, shaders, tex_resolver)
    }

    /// Create a material backed by a file. Dedup by path, then by content
    /// hash: a file loaded twice is one material.
    pub fn create_from_asset(
        &mut self,
        path: &str,
        asset: &MaterialAsset,
        shaders: &mut ShaderRegistry,
        tex_resolver: &mut dyn TextureResolver,
    ) -> Result<MaterialHandle, String> {
        if let Some(&h) = self.by_path.get(path) {
            self.retain(h);
            return Ok(h);
        }
        let handle = self.create_by_content(asset, shaders, tex_resolver)?;
        self.by_path.insert(path.to_string(), handle);
        Ok(handle)
    }

    /// Create a material built at runtime (no file behind it). Keyed by
    /// content alone: the same shader, defines and properties give the same
    /// handle, and materials that differ in any property are distinct — even
    /// with the same shader and the same number of properties.
    pub fn create_runtime(
        &mut self,
        asset: &MaterialAsset,
        shaders: &mut ShaderRegistry,
        tex_resolver: &mut dyn TextureResolver,
    ) -> Result<MaterialHandle, String> {
        self.create_by_content(asset, shaders, tex_resolver)
    }

    /// [`Self::create_runtime`] with this store's GPU texture URI cache.
    pub fn create_runtime_with_gpu(
        &mut self,
        asset: &MaterialAsset,
        resources: &deerpunk_engine_common::resource::ResourceManager,
        renderer: &mut crate::renderer::Renderer,
        shaders: &mut ShaderRegistry,
    ) -> Result<MaterialHandle, String> {
        self.with_gpu_resolver(resources, renderer, |store, resolver| {
            store.create_runtime(asset, shaders, resolver)
        })
    }

    /// Load `.mat` JSON with persistent GPU texture dedup on this store.
    pub fn load_with_gpu(
        &mut self,
        path: &str,
        source: &str,
        resources: &deerpunk_engine_common::resource::ResourceManager,
        renderer: &mut crate::renderer::Renderer,
        shaders: &mut ShaderRegistry,
    ) -> Result<MaterialHandle, String> {
        if let Some(&h) = self.by_path.get(path) {
            self.retain(h);
            return Ok(h);
        }
        let asset = MaterialAsset::from_json(source)
            .map_err(|e| format!("material parse '{path}': {e}"))?;
        self.create_from_file_with_gpu(path, &asset, resources, renderer, shaders)
    }

    /// [`Self::create_from_asset`] with this store's GPU texture URI cache.
    pub fn create_from_file_with_gpu(
        &mut self,
        path: &str,
        asset: &MaterialAsset,
        resources: &deerpunk_engine_common::resource::ResourceManager,
        renderer: &mut crate::renderer::Renderer,
        shaders: &mut ShaderRegistry,
    ) -> Result<MaterialHandle, String> {
        self.with_gpu_resolver(resources, renderer, |store, resolver| {
            store.create_from_asset(path, asset, shaders, resolver)
        })
    }

    /// Run `f` with a [`GpuTextureResolver`] over this store's texture URI
    /// cache, and keep what it uploaded.
    fn with_gpu_resolver<R>(
        &mut self,
        resources: &deerpunk_engine_common::resource::ResourceManager,
        renderer: &mut crate::renderer::Renderer,
        f: impl FnOnce(&mut Self, &mut dyn TextureResolver) -> R,
    ) -> R {
        let mut texture_cache = std::mem::take(&mut self.texture_by_uri);
        let mut resolver = GpuTextureResolver {
            resources,
            renderer,
            uploaded: &mut texture_cache,
        };
        let result = f(self, &mut resolver);
        self.texture_by_uri = texture_cache;
        result
    }

    /// Content-hash dedup, then creation. No path bookkeeping.
    fn create_by_content(
        &mut self,
        asset: &MaterialAsset,
        shaders: &mut ShaderRegistry,
        tex_resolver: &mut dyn TextureResolver,
    ) -> Result<MaterialHandle, String> {
        let hash = material_asset_hash(asset);
        if let Some(&h) = self.by_hash.get(&hash) {
            self.retain(h);
            return Ok(h);
        }
        let shader_id =
            resolve_shader_id(shaders, tex_resolver, &asset.shader, &asset.shader_defines)?;
        let shader_def = shaders
            .get(shader_id)
            .ok_or_else(|| format!("shader not loaded: {}", asset.shader))?;
        let shader_meta = shader_def.meta.clone();

        // Resolve properties against shader schema.
        let props = resolve_properties(asset, &shader_meta, tex_resolver)?;

        let handle = MaterialHandle(match self.entries.iter().position(|e| e.is_none()) {
            // A released slot is reused; its old handle must be gone.
            Some(index) => {
                self.entries[index] = Some(MaterialEntry::white());
                index as u32 + 1
            }
            None => {
                self.entries.push(Some(MaterialEntry::white()));
                self.entries.len() as u32
            }
        });
        let entry = self.entries[handle.0 as usize - 1].as_mut().unwrap();
        entry.shader = shader_id;
        entry.render_pass = shader_meta.pass.unwrap_or(RenderPass::MeshOpaque);
        entry.props = props;
        fill_draw_fields(entry, &shader_meta);
        entry.texture_slots = entry_texture_slots(&entry.props, entry);
        let texture_slots = entry.texture_slots.clone();

        self.by_hash.insert(hash, handle);
        self.retain(handle);
        for slot in texture_slots {
            *self.slot_refs.entry(slot.0).or_insert(0) += 1;
        }

        crate::upload_log::material_created(&asset.shader, handle.0);

        Ok(handle)
    }

    /// Get a material entry by handle.
    pub fn get(&self, handle: MaterialHandle) -> Option<&MaterialEntry> {
        if handle.is_none() {
            return None;
        }
        self.entries
            .get(handle.0 as usize - 1)
            .and_then(|e| e.as_ref())
    }

    /// Get a material entry mutably.
    pub fn get_mut(&mut self, handle: MaterialHandle) -> Option<&mut MaterialEntry> {
        if handle.is_none() {
            return None;
        }
        self.entries
            .get_mut(handle.0 as usize - 1)
            .and_then(|e| e.as_mut())
    }

    /// Resolve a handle to its GPU material index. Uploads to the shared
    /// `MaterialAllocator` SSBO if needed (same buffer the renderer binds).
    pub fn resolve_gpu(
        &mut self,
        handle: MaterialHandle,
        allocator: &mut MaterialAllocator,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> u32 {
        self.resolve_gpu_tracked(handle, allocator, device, queue, None)
    }

    /// Like [`resolve_gpu`], optionally counts upload vs cache for [`crate::render_profile::SceneExtractGpuStats`].
    pub fn resolve_gpu_tracked(
        &mut self,
        handle: MaterialHandle,
        allocator: &mut MaterialAllocator,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        stats: Option<&mut crate::render_profile::SceneExtractGpuStats>,
    ) -> u32 {
        if handle.is_none() {
            return MATERIAL_WHITE_ID;
        }
        // A released handle resolves to the white default until its slot is
        // reused (see `release`).
        let Some(entry) = self
            .entries
            .get_mut(handle.0 as usize - 1)
            .and_then(|e| e.as_mut())
        else {
            return MATERIAL_WHITE_ID;
        };
        if entry.gpu_index != 0 {
            if let Some(s) = stats {
                s.material_cached += 1;
            }
            return entry.gpu_index;
        }

        let gpu_entry = MaterialGpuEntry {
            color: entry.color,
            params: [
                entry.metallic,
                entry.roughness,
                entry.extra_params[0],
                entry.extra_params[1],
            ],
            albedo_idx: entry.albedo.0,
            normal_idx: entry.normal.0,
            orm_idx: entry.orm.0,
            emissive_idx: entry.emissive.0,
            emission: entry.emission,
            data_maps: [
                entry.data_maps[0].0,
                entry.data_maps[1].0,
                entry.data_maps[2].0,
                0,
            ],
            sun_dir: [0.0, 0.0, 1.0, 0.0],
            ambient: [0.0; 4],
            custom0: entry.custom[0..4].try_into().expect("custom0 slice"),
            custom1: entry.custom[4..8].try_into().expect("custom1 slice"),
            custom2: entry.custom[8..12].try_into().expect("custom2 slice"),
        };
        let id = allocator.ensure_uploaded_raw(device, queue, &gpu_entry);
        entry.gpu_index = id;
        if let Some(s) = stats {
            s.material_uploads += 1;
        }
        crate::upload_log::material(&format!("handle:{}", handle.0), id);
        id
    }

    /// Full-texture replace keyed by resource URI (gamelib
    /// `v1:textures:update_texture`): rewrite the pixels of every slot the
    /// URI is already uploaded under (one per colour space), in place. The
    /// slot keys stay valid — materials keep sampling the same texture with
    /// the same filter flag, so every material referencing the URI picks up
    /// the new pixels on the next frame.
    ///
    /// A URI the store has never uploaded is materialized now with `format`
    /// — the texture's colour space, a property of the texture at creation
    /// ([`COLOR_TEX_FORMAT`] for colour, [`DATA_TEX_FORMAT`] for data maps).
    /// A later material resolving the same URI in the other colour space
    /// uploads its own copy (the cache is keyed by `(format, uri)`); later
    /// calls rewrite every copy.
    ///
    /// `pixels` — `width * height * 4` RGBA8 bytes. A resize retargets the
    /// slot's texture (the pool is size-agnostic); the slot keys stay valid.
    pub fn update_texture_uri(
        &mut self,
        uri: &str,
        width: u32,
        height: u32,
        pixels: &[u8],
        format: wgpu::TextureFormat,
        renderer: &mut crate::renderer::Renderer,
    ) -> Result<(), String> {
        // Same normalization the GPU texture resolver applies, so both paths
        // key the URI cache identically.
        let uri = deerpunk_engine_common::resource::fallback_name_to_texgen_uri(uri).unwrap_or(uri);
        let expected = (width as usize) * (height as usize) * 4;
        if pixels.len() != expected {
            return Err(format!(
                "'{uri}': {width}x{height} needs {expected} RGBA bytes, got {}",
                pixels.len()
            ));
        }
        let mut rewritten = 0;
        let mut seeded = 0;
        let mut last_error = None;
        let cached: Vec<MeshTexture> = self
            .texture_by_uri
            .iter()
            .filter(|((_, cached_uri), _)| cached_uri == uri)
            .map(|(_, &slot)| slot)
            .collect();
        if cached.is_empty() {
            let slot = renderer.upload_texture(format, pixels, width, height, None);
            if slot == MeshTexture::WHITE {
                return Err(format!(
                    "update_texture '{uri}': the texture pool refused the {width}x{height} upload (see the renderer log)"
                ));
            }
            seeded += 1;
            self.texture_by_uri.insert((format, uri.to_string()), slot);
        } else {
            for slot in cached {
                rewritten += 1;
                log::trace!(
                    "[renderer] update_texture: rewriting slot {:#x} (texture {})",
                    slot.0,
                    slot.0 >> 16
                );
                if let Err(err) = renderer.rewrite_texture_slot(slot, width, height, pixels) {
                    last_error = Some(err);
                }
            }
        }
        log::trace!(
            "[renderer] update_texture '{uri}' {width}x{height}: {rewritten} rewritten, {seeded} seeded"
        );
        if let Some(err) = last_error {
            return Err(format!("update_texture '{uri}': partially applied: {err}"));
        }
        Ok(())
    }

    /// Update a texture property on an existing material by name.
    ///
    /// Sets the convenience field (`albedo`/`normal`/`orm`/`emissive`) and
    /// invalidates the GPU cache so the next `resolve_gpu` re-uploads with
    /// the new texture. All entities sharing this handle pick up the
    /// change — no need to re-assign `DrawMaterial` per entity. The slot
    /// refcounts follow: a replaced slot may be freed, a newly referenced
    /// one is retained.
    ///
    /// `prop_name` — one of `"_BaseMap"`, `"_NormalMap"`, `"_ORMMap"`,
    /// `"_EmissionMap"`.
    pub fn set_texture(
        &mut self,
        handle: MaterialHandle,
        prop_name: &str,
        slot: MeshTexture,
    ) -> SetTextureOutcome {
        let Some(entry) = handle
            .0
            .checked_sub(1)
            .and_then(|i| self.entries.get_mut(i as usize))
            .and_then(Option::as_mut)
        else {
            return SetTextureOutcome::InvalidHandle;
        };
        let (role, field) = match prop_name {
            "_BaseMap" => (0, &mut entry.albedo),
            "_NormalMap" => (1, &mut entry.normal),
            "_ORMMap" => (2, &mut entry.orm),
            "_EmissionMap" => (3, &mut entry.emissive),
            "_DataMap0" => (4, &mut entry.data_maps[0]),
            "_DataMap1" => (5, &mut entry.data_maps[1]),
            "_DataMap2" => (6, &mut entry.data_maps[2]),
            _ => return SetTextureOutcome::UnknownProp,
        };
        // A replacement keeps the material's filtering: the flag lives in the slot.
        let slot = if field.0 & FILTER_LINEAR_BIT != 0 {
            with_linear_filter(slot)
        } else {
            slot
        };
        if *field == slot {
            return SetTextureOutcome::Updated {
                row: 0,
                freed: None,
            };
        }
        let old_raw = raw_slot(*field);
        *field = slot;
        if let Some(i) = entry.texture_props[role] {
            entry.props[i] = PropertyValue::Texture(slot);
        }
        let row = std::mem::take(&mut entry.gpu_index);
        entry.generation = entry.generation.wrapping_add(1);
        if row != 0 {
            self.row_revision = self.row_revision.wrapping_add(1);
        }
        // This handle no longer describes the original asset content.
        self.by_hash.retain(|_, h| *h != handle);

        let new_raw = raw_slot(slot);
        if old_raw == new_raw {
            return SetTextureOutcome::Updated { row, freed: None };
        }
        let still_referenced = [entry.albedo, entry.normal, entry.orm, entry.emissive]
            .into_iter()
            .chain(entry.data_maps)
            .any(|s| raw_slot(s) == old_raw)
            || entry
                .props
                .iter()
                .any(|p| matches!(p, PropertyValue::Texture(s) if raw_slot(*s) == old_raw));
        let mut freed = None;
        if !is_default_slot(old_raw) && !still_referenced {
            entry.texture_slots.retain(|s| s.0 != old_raw);
            if let Some(count) = self.slot_refs.get_mut(&old_raw) {
                *count -= 1;
                if *count == 0 {
                    self.slot_refs.remove(&old_raw);
                    self.texture_by_uri.retain(|_, s| raw_slot(*s) != old_raw);
                    freed = Some(MeshTexture(old_raw));
                }
            }
        }
        if !is_default_slot(new_raw) {
            let known = entry.texture_slots.iter().any(|s| s.0 == new_raw);
            if !known {
                entry.texture_slots.push(MeshTexture(new_raw));
                *self.slot_refs.entry(new_raw).or_insert(0) += 1;
            }
        }
        SetTextureOutcome::Updated { row, freed }
    }

    /// Texture URI cache entries as `(uri, slot)` pairs, for `memreport`'s
    /// per-texture table. The cache holds live slots only — released slots
    /// are dropped from it (see [`Self::release`]).
    pub fn texture_uri_entries(&self) -> impl Iterator<Item = (&str, MeshTexture)> + '_ {
        self.texture_by_uri
            .iter()
            .map(|((_, uri), slot)| (uri.as_str(), *slot))
    }

    /// Number of live materials (allocated minus released).
    pub fn len(&self) -> usize {
        self.entries.iter().filter(|e| e.is_some()).count()
    }

    /// Occupancy snapshot for `memreport` / leak diagnostics.
    pub fn stats(&self) -> MaterialStoreStats {
        MaterialStoreStats {
            live: self.len(),
            allocated: self.entries.len(),
            paths: self.by_path.len(),
            content_hashes: self.by_hash.len(),
            uri_cache: self.texture_by_uri.len(),
            owners: self.refs.values().sum(),
        }
    }
}

impl Default for MaterialStore {
    fn default() -> Self {
        Self::new()
    }
}

/// Load WGSL via [`ResourceManager`] (cached by URI), compile via [`ShaderRegistry`] (cached by path+defines).
fn resolve_shader_id(
    shaders: &mut ShaderRegistry,
    tex_resolver: &mut dyn TextureResolver,
    path: &str,
    defines: &[String],
) -> Result<ShaderId, String> {
    let source = tex_resolver.load_shader_source(path)?;
    let root = tex_resolver.shader_content_root();
    shaders.load(path, defines, &source, &root)
}

/// Resolve material asset properties against shader schema.
fn resolve_properties(
    asset: &MaterialAsset,
    meta: &ShaderMeta,
    tex_resolver: &mut dyn TextureResolver,
) -> Result<Vec<PropertyValue>, String> {
    let mut result = Vec::with_capacity(meta.properties.len());
    for prop_meta in &meta.properties {
        let value = asset
            .get(&prop_meta.name)
            .map(|v| resolve_value(&prop_meta.name, v, prop_meta.kind, tex_resolver))
            .transpose()?
            .unwrap_or_else(|| {
                default_value(
                    &prop_meta.name,
                    &prop_meta.default,
                    prop_meta.kind,
                    tex_resolver,
                )
            });
        let value = match value {
            // The shader's `filter=linear` marks every texture slot of its
            // materials; the shader include picks the sampler from the bit.
            PropertyValue::Texture(slot) if meta.texture_filter == TextureFilter::Linear => {
                PropertyValue::Texture(with_linear_filter(slot))
            }
            value => value,
        };
        result.push(value);
    }
    Ok(result)
}

/// Extract scene-slot-relevant fields from resolved properties.
/// Fills the MaterialEntry's albedo/normal/orm/emissive/color/metallic/
/// roughness/emission by matching property **names** against the standard
/// PBR convention (`_BaseColor`, `_Metallic`, `_Roughness`, `_BaseMap`,
/// `_NormalMap`, `_ORMMap`, `_EmissionMap`, `_Emission`).
fn fill_draw_fields(entry: &mut MaterialEntry, meta: &ShaderMeta) {
    // Sequential cursor into `entry.custom` (see the field docs): every
    // non-PBR prop packs at the next free slots, in `#@prop` order.
    let mut custom_cursor = 0usize;
    let push_custom = |entry: &mut MaterialEntry, cursor: &mut usize, values: &[f32]| {
        for &v in values {
            if *cursor < entry.custom.len() {
                entry.custom[*cursor] = v;
            }
            *cursor += 1;
        }
    };
    for i in 0..meta.properties.len().min(entry.props.len()) {
        let prop_meta = &meta.properties[i];
        // Clone to release the `entry.props` borrow before mutating `entry`.
        let value = entry.props[i].clone();
        match (prop_meta.name.as_str(), &value) {
            ("_BaseColor", PropertyValue::Color(v)) => entry.color = *v,
            ("_Emission", PropertyValue::Color(v)) => entry.emission = *v,
            ("_Metallic", PropertyValue::Float(v)) => entry.metallic = *v,
            ("_Roughness", PropertyValue::Float(v)) => entry.roughness = *v,
            ("_BaseMap", PropertyValue::Texture(slot)) => {
                entry.albedo = *slot;
                entry.texture_props[0] = Some(i);
            }
            ("_NormalMap", PropertyValue::Texture(slot)) => {
                entry.normal = *slot;
                entry.texture_props[1] = Some(i);
            }
            ("_ORMMap", PropertyValue::Texture(slot)) => {
                entry.orm = *slot;
                entry.texture_props[2] = Some(i);
            }
            ("_EmissionMap", PropertyValue::Texture(slot)) => {
                entry.emissive = *slot;
                entry.texture_props[3] = Some(i);
            }
            ("_DataMap0", PropertyValue::Texture(slot)) => {
                entry.data_maps[0] = *slot;
                entry.texture_props[4] = Some(i);
            }
            ("_DataMap1", PropertyValue::Texture(slot)) => {
                entry.data_maps[1] = *slot;
                entry.texture_props[5] = Some(i);
            }
            ("_DataMap2", PropertyValue::Texture(slot)) => {
                entry.data_maps[2] = *slot;
                entry.texture_props[6] = Some(i);
            }
            // Float props outside the PBR convention land in the free
            // `params.zw` slots of the GPU row, in declaration order
            // (shader-defined extras, e.g. the sprite's `_SpriteScreen`).
            // Legacy channel: the same floats also pack into `custom` below.
            (_, PropertyValue::Float(v)) => {
                if entry.extra_params[0] == 0.0 && entry.extra_params[1] == 0.0 {
                    entry.extra_params[0] = *v;
                } else {
                    entry.extra_params[1] = *v;
                }
                push_custom(entry, &mut custom_cursor, &[*v]);
            }
            (_, PropertyValue::Color(v)) => push_custom(entry, &mut custom_cursor, v),
            (_, PropertyValue::Vec3(v)) => push_custom(entry, &mut custom_cursor, v),
            (_, PropertyValue::Vec4(v)) => push_custom(entry, &mut custom_cursor, v),
            _ => {}
        }
    }
}

/// Resolve a serialized value to a runtime value.
fn resolve_value(
    prop_name: &str,
    ser: &PropertyValueSer,
    kind: deerpunk_engine_common::material::PropertyKind,
    tex_resolver: &mut dyn TextureResolver,
) -> Result<PropertyValue, String> {
    use deerpunk_engine_common::material::PropertyKind as K;
    match (ser, kind) {
        (PropertyValueSer::Float(v), K::Float) => Ok(PropertyValue::Float(*v)),
        (PropertyValueSer::Color(v), K::Color) => Ok(PropertyValue::Color(*v)),
        (PropertyValueSer::Vec3(v), K::Vec3) => Ok(PropertyValue::Vec3(*v)),
        (PropertyValueSer::Vec4(v), K::Vec4) => Ok(PropertyValue::Vec4(*v)),
        (PropertyValueSer::Texture(path), K::Texture2d) => {
            let slot = tex_resolver.resolve(path, prop_texture_format(prop_name))?;
            Ok(PropertyValue::Texture(slot))
        }
        (PropertyValueSer::Texture(path), K::TextureCube) => {
            let slot = tex_resolver.resolve(path, prop_texture_format(prop_name))?;
            Ok(PropertyValue::Texture(slot))
        }
        _ => Err("property value kind mismatch".to_string()),
    }
}

/// Get default value for a property.
fn default_value(
    prop_name: &str,
    default: &deerpunk_engine_common::material::PropDefault,
    kind: deerpunk_engine_common::material::PropertyKind,
    tex_resolver: &mut dyn TextureResolver,
) -> PropertyValue {
    use deerpunk_engine_common::material::{PropDefault, PropertyKind as K};
    match (default, kind) {
        (PropDefault::Float(v), K::Float) => PropertyValue::Float(*v),
        (PropDefault::Color(v), K::Color) => PropertyValue::Color(*v),
        (PropDefault::Color(v), K::Vec4) => PropertyValue::Vec4(*v),
        (PropDefault::Vec3(v), K::Vec3) => PropertyValue::Vec3(*v),
        (PropDefault::Vec4(v), K::Vec4) => PropertyValue::Vec4(*v),
        (PropDefault::Texture(name), K::Texture2d)
        | (PropDefault::Texture(name), K::TextureCube) => {
            // Data-map defaults stay on the pool's fixed linear white slot:
            // resolving "white" per material would mint a page slot and a
            // refcount for a texture nobody customizes.
            if matches!(prop_name, "_DataMap0" | "_DataMap1" | "_DataMap2") {
                return PropertyValue::Texture(crate::texture_pool::DEFAULT_ORM);
            }
            let uri = deerpunk_engine_common::resource::fallback_name_to_texgen_uri(name)
                .unwrap_or(name.as_str());
            let slot = tex_resolver
                .resolve(uri, prop_texture_format(prop_name))
                .expect("material default texture resolve");
            PropertyValue::Texture(slot)
        }
        _ => PropertyValue::Float(0.0),
    }
}

/// Hash material JSON content (URIs + scalars), before GPU texture slot assignment.
fn material_asset_hash(asset: &MaterialAsset) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    asset.shader.hash(&mut hasher);
    for def in &asset.shader_defines {
        def.hash(&mut hasher);
    }
    for (name, value) in &asset.properties {
        name.hash(&mut hasher);
        match value {
            PropertyValueSer::Float(v) => v.to_bits().hash(&mut hasher),
            PropertyValueSer::Color(v) => {
                for f in v {
                    f.to_bits().hash(&mut hasher);
                }
            }
            PropertyValueSer::Vec3(v) => {
                for f in v {
                    f.to_bits().hash(&mut hasher);
                }
            }
            PropertyValueSer::Vec4(v) => {
                for f in v {
                    f.to_bits().hash(&mut hasher);
                }
            }
            PropertyValueSer::Texture(uri) => uri.hash(&mut hasher),
        }
    }
    hasher.finish()
}

/// Trait for resolving texture paths to GPU slots.
/// Implemented by the renderer or a texture resolver wrapper.
pub trait TextureResolver {
    /// Resolve a texture URI (or `slot:N`) to a pool slot, uploading with
    /// `format` ([`COLOR_TEX_FORMAT`] / [`DATA_TEX_FORMAT`]) when the URI is
    /// not cached yet. The format is the texture's colour space and keys its
    /// dedup cache entry.
    fn resolve(&mut self, path: &str, format: wgpu::TextureFormat) -> Result<MeshTexture, String>;
    /// Raw WGSL for `asset.shader` (via [`ShaderSource`] in [`ResourceManager`]).
    fn load_shader_source(&mut self, path: &str) -> Result<String, String>;
    /// Gamedir root for `#include` in shader sources (same as [`ResourceManager::base_dir`]).
    fn shader_content_root(&self) -> std::path::PathBuf;
}

/// URI → [`ResourceManager::load`] → GPU upload. Fallback names map to `texgen://…`.
pub struct GpuTextureResolver<'a> {
    pub resources: &'a deerpunk_engine_common::resource::ResourceManager,
    pub renderer: &'a mut crate::renderer::Renderer,
    /// Dedup GPU uploads by (format, resource URI)
    /// (usually [`MaterialStore::texture_by_uri`]).
    pub uploaded: &'a mut HashMap<(wgpu::TextureFormat, String), MeshTexture>,
}

impl<'a> GpuTextureResolver<'a> {
    pub fn new(
        resources: &'a deerpunk_engine_common::resource::ResourceManager,
        renderer: &'a mut crate::renderer::Renderer,
        uploaded: &'a mut HashMap<(wgpu::TextureFormat, String), MeshTexture>,
    ) -> Self {
        Self {
            resources,
            renderer,
            uploaded,
        }
    }
}

impl<'a> TextureResolver for GpuTextureResolver<'a> {
    fn resolve(&mut self, path: &str, format: wgpu::TextureFormat) -> Result<MeshTexture, String> {
        if let Some(rest) = path.strip_prefix("slot:") {
            let n: u32 = rest
                .parse()
                .map_err(|_| format!("bad slot path '{path}'"))?;
            return Ok(MeshTexture(n));
        }
        let uri =
            deerpunk_engine_common::resource::fallback_name_to_texgen_uri(path).unwrap_or(path);

        let mut key = (format, uri.to_owned());
        if let Some(&slot) = self.uploaded.get(&key) {
            return Ok(slot);
        }

        // Engine texture loaders serve one payload type: decoded RGBA8 or
        // GPU-ready compressed blocks. Gamelib dynamic loaders (e.g. the
        // voxel atlas) still box bare `RgbaImage` payloads, hence the
        // legacy fallback load.
        use deerpunk_engine_common::texture_image::{RgbaImage, TextureImage};
        let handle = self.resources.load::<TextureImage>(uri);
        let image = match handle.try_get() {
            Some(image) => image,
            None => match self.resources.load::<RgbaImage>(uri).try_get() {
                Some(image) => TextureImage::Rgba(image),
                None => {
                    return Err(format!(
                        "texture not loaded as TextureImage or RgbaImage: '{uri}' (asset={:?})",
                        handle.id()
                    ));
                }
            },
        };
        // A payload that declares its colour space wins over the property's
        // PBR default: a loader serving linear data (lightmap atlas, style
        // rows) uploads linear even under a colour property. Undeclared
        // payloads keep the property-derived format (see
        // `prop_texture_format`).
        if matches!(&image, TextureImage::RgbaLinear(_)) && format != DATA_TEX_FORMAT {
            // A colour request can actually share an existing linear upload.
            key.0 = DATA_TEX_FORMAT;
            if let Some(&slot) = self.uploaded.get(&key) {
                return Ok(slot);
            }
        }
        let format = key.0;
        let slot = match &image {
            TextureImage::Compressed(img) => {
                let srgb = is_srgb_rgba(format);
                let slot = self
                    .renderer
                    .upload_compressed_texture(img.format, srgb, img);
                crate::upload_log::texture(
                    &format!("`{uri}` {}", img.format.name()),
                    img.width,
                    img.height,
                    img.payload_bytes(),
                );
                slot
            }
            TextureImage::Rgba(img) | TextureImage::RgbaLinear(img) => {
                let slot = self.renderer.upload_texture(
                    format,
                    &img.pixels,
                    img.width,
                    img.height,
                    img.max_mips,
                );
                crate::upload_log::texture(
                    &format!("`{uri}`"),
                    img.width,
                    img.height,
                    img.pixels.len(),
                );
                slot
            }
        };
        if slot != MeshTexture::WHITE {
            self.uploaded.insert(key, slot);
        }
        Ok(slot)
    }

    fn load_shader_source(&mut self, path: &str) -> Result<String, String> {
        use deerpunk_engine_common::resource::ShaderSource;
        let handle = self.resources.load::<ShaderSource>(path);
        let src = handle
            .try_get()
            .ok_or_else(|| format!("shader load failed: {path} (asset={:?})", handle.id()))?;
        Ok(src.wgsl)
    }

    fn shader_content_root(&self) -> std::path::PathBuf {
        self.resources.base_dir()
    }
}

/// Back-compat alias.
pub type UriTextureResolver<'a> = GpuTextureResolver<'a>;

#[cfg(test)]
mod tests {
    use super::*;

    const SHADER: &str = r#"#@shader pass=mesh_opaque queue=1000
#@vertex position float3, normal float3, uv float2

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
fn fs_main() -> @location(0) vec4<f32> {
    return u_material.base_color;
}
"#;

    /// One slot per distinct texture URI; no GPU. Slots start at index 4 —
    /// past the pool's four fixed default slots, whose slots
    /// (`texture_pool::DEFAULT_*`) are never refcounted.
    struct FakeResolver(HashMap<String, MeshTexture>);

    impl TextureResolver for FakeResolver {
        fn resolve(
            &mut self,
            path: &str,
            _format: wgpu::TextureFormat,
        ) -> Result<MeshTexture, String> {
            let next = self.0.len() as u32 + 1;
            Ok(*self
                .0
                .entry(path.to_owned())
                .or_insert(MeshTexture((next + 3) << 16)))
        }

        fn load_shader_source(&mut self, path: &str) -> Result<String, String> {
            // `linear.wgsl` is the same shader with `#@shader filter=linear`;
            // `emissive.wgsl` adds an `_EmissionMap` texture prop.
            if path == "linear.wgsl" {
                return Ok(SHADER.replacen("queue=1000", "queue=1000 filter=linear", 1));
            }
            if path == "emissive.wgsl" {
                return Ok(SHADER.replace(
                    "#@prop _BaseMap texture2d white\n@group(0) @binding(1) var base_map: texture_2d<f32>;",
                    "#@prop _BaseMap texture2d white\n@group(0) @binding(1) var base_map: texture_2d<f32>;\n\n#@prop _EmissionMap texture2d white\n@group(0) @binding(3) var emission_map: texture_2d<f32>;",
                ));
            }
            Ok(SHADER.to_owned())
        }

        fn shader_content_root(&self) -> std::path::PathBuf {
            std::path::PathBuf::new()
        }
    }

    fn asset(albedo: &str) -> MaterialAsset {
        MaterialAsset {
            shader: "test.wgsl".to_owned(),
            shader_defines: Vec::new(),
            properties: vec![(
                "_BaseMap".to_owned(),
                PropertyValueSer::Texture(albedo.to_owned()),
            )],
        }
    }

    /// Runtime materials with the same shader and property count but
    /// different values are distinct materials; identical content reuses one.
    #[test]
    fn runtime_materials_are_keyed_by_content() {
        let mut store = MaterialStore::new();
        let mut shaders = ShaderRegistry::new();
        let mut resolver = FakeResolver(HashMap::new());

        let a = store
            .create_runtime(&asset("texgen://a"), &mut shaders, &mut resolver)
            .unwrap();
        let b = store
            .create_runtime(&asset("texgen://b"), &mut shaders, &mut resolver)
            .unwrap();
        let a_again = store
            .create_runtime(&asset("texgen://a"), &mut shaders, &mut resolver)
            .unwrap();

        assert_ne!(a, b, "different textures must not share a material");
        assert_eq!(a, a_again, "identical content reuses the material");
        assert_eq!(store.get(a).unwrap().albedo, MeshTexture(0x0004_0000));
        assert_eq!(store.get(b).unwrap().albedo, MeshTexture(0x0005_0000));
        assert_eq!(store.len(), 2);
    }

    /// Releasing the last owner frees the entry; its entry slot number is
    /// reused by the next creation (a released handle resolves to white).
    #[test]
    fn release_frees_the_entry_slot() {
        let mut store = MaterialStore::new();
        let mut shaders = ShaderRegistry::new();
        let mut resolver = FakeResolver(HashMap::new());

        let a = store
            .create_runtime(&asset("texgen://a"), &mut shaders, &mut resolver)
            .unwrap();
        let release = match store.release(a) {
            MaterialReleaseOutcome::Freed(release) => release,
            other => panic!("single-owner release frees, got {other:?}"),
        };
        assert_eq!(release.gpu_index, 0, "never resolved → no GPU row");
        assert!(
            store.get(a).is_none(),
            "released material resolves to white"
        );
        assert_eq!(store.len(), 0);
        assert_eq!(store.stats().allocated, 1, "the slot awaits reuse");

        // The next creation reuses the freed slot number.
        let d = store
            .create_runtime(&asset("texgen://d"), &mut shaders, &mut resolver)
            .unwrap();
        assert_eq!(d, a, "freed entry slots are reused");
    }

    /// Texture-slot refcounts: two materials referencing one texture free it
    /// only when the last of them goes; one owner release keeps it.
    #[test]
    fn shared_texture_slots_free_with_the_last_material() {
        let mut store = MaterialStore::new();
        let mut shaders = ShaderRegistry::new();
        let mut resolver = FakeResolver(HashMap::new());

        // Same albedo URI, different shaders → two materials, one slot.
        let mut other_asset = asset("texgen://a");
        other_asset.shader = "linear.wgsl".to_owned();
        let a = store
            .create_runtime(&asset("texgen://a"), &mut shaders, &mut resolver)
            .unwrap();
        let other = store
            .create_runtime(&other_asset, &mut shaders, &mut resolver)
            .unwrap();
        assert_ne!(a, other);
        assert_eq!(
            raw_slot(store.get(a).unwrap().albedo),
            raw_slot(store.get(other).unwrap().albedo),
            "both materials reference the same texture slot"
        );

        // Content-dedup handles carry two owners: one release keeps them.
        let a_again = store
            .create_runtime(&asset("texgen://a"), &mut shaders, &mut resolver)
            .unwrap();
        assert_eq!(a_again, a, "identical content reuses the handle");
        assert!(
            matches!(store.release(a), MaterialReleaseOutcome::StillOwned),
            "a second owner holds the material alive"
        );
        assert_eq!(store.get(a_again).unwrap().albedo, MeshTexture(0x0004_0000));

        let release = match store.release(a_again) {
            MaterialReleaseOutcome::Freed(release) => release,
            other => panic!("last owner frees, got {other:?}"),
        };
        assert!(
            release.textures.is_empty(),
            "`other` still references the slot: not freed yet"
        );
        // The last referencing material frees the slot.
        let release = match store.release(other) {
            MaterialReleaseOutcome::Freed(release) => release,
            other => panic!("last owner frees, got {other:?}"),
        };
        assert_eq!(
            release.textures,
            vec![MeshTexture(0x0004_0000)],
            "each reference is refcounted once per material"
        );
    }

    /// Full teardown returns every referenced texture slot for GPU release.
    #[test]
    fn reset_reclaim_reports_all_referenced_slots() {
        let mut store = MaterialStore::new();
        let mut shaders = ShaderRegistry::new();
        let mut resolver = FakeResolver(HashMap::new());

        let a = store
            .create_runtime(&asset("texgen://a"), &mut shaders, &mut resolver)
            .unwrap();
        let b = store
            .create_runtime(&asset("texgen://b"), &mut shaders, &mut resolver)
            .unwrap();
        store.retain(a);

        let reclaim = store.reset_reclaim();
        let mut slots: Vec<_> = reclaim.textures.iter().map(|slot| slot.0).collect();
        slots.sort_unstable();
        assert_eq!(
            slots,
            vec![0x0004_0000, 0x0005_0000],
            "both referenced slots are returned (retained handle included)"
        );
        assert!(reclaim.rows.is_empty(), "nothing was resolved to GPU");
        assert_eq!(store.len(), 0);
        assert!(store.get(a).is_none());
        assert!(store.get(b).is_none());
    }

    /// `#@shader filter=linear` marks the texture slots of its materials, a
    /// nearest shader leaves them plain, and `set_texture` keeps the mark.
    #[test]
    fn shader_filter_marks_texture_slots() {
        use crate::texture_pool::slot_index;

        let mut store = MaterialStore::new();
        let mut shaders = ShaderRegistry::new();
        let mut resolver = FakeResolver(HashMap::new());

        let mut linear = asset("texgen://a");
        linear.shader = "linear.wgsl".to_owned();
        let linear = store
            .create_runtime(&linear, &mut shaders, &mut resolver)
            .unwrap();
        let nearest = store
            .create_runtime(&asset("texgen://a"), &mut shaders, &mut resolver)
            .unwrap();

        let slot = store.get(linear).unwrap().albedo.0;
        assert_ne!(slot & FILTER_LINEAR_BIT, 0, "linear shader marks its slots");
        assert_eq!(slot_index(slot), 4, "the texture index stays readable");
        assert_eq!(
            store.get(nearest).unwrap().albedo.0 & FILTER_LINEAR_BIT,
            0,
            "nearest shader leaves the slot plain"
        );

        // `nearest` still references the old slot: nothing is freed yet.
        assert!(matches!(
            store.set_texture(linear, "_BaseMap", MeshTexture(7)),
            SetTextureOutcome::Updated { freed: None, .. },
        ));
        let slot = store.get(linear).unwrap().albedo.0;
        assert_ne!(slot & FILTER_LINEAR_BIT, 0, "set_texture keeps the mark");
        assert_eq!(slot & !FILTER_LINEAR_BIT, 7);
    }

    /// `_EmissionMap` resolves into its own (emissive) role and lands in the
    /// entry's `emissive` slot; `set_texture` reaches it and a material whose
    /// shader declares no emissive map keeps the white default.
    #[test]
    fn emission_map_fills_the_emissive_slot() {
        let mut store = MaterialStore::new();
        let mut shaders = ShaderRegistry::new();
        let mut resolver = FakeResolver(HashMap::new());

        let mut glow_asset = asset("texgen://a");
        glow_asset.shader = "emissive.wgsl".to_owned();
        glow_asset.properties.push((
            "_EmissionMap".to_owned(),
            PropertyValueSer::Texture("texgen://glow".to_owned()),
        ));
        let handle = store
            .create_runtime(&glow_asset, &mut shaders, &mut resolver)
            .unwrap();
        let entry = store.get(handle).unwrap();
        assert_eq!(
            entry.emissive,
            MeshTexture(0x0005_0000),
            "second distinct URI, its own slot"
        );
        assert_ne!(entry.albedo, entry.emissive);

        assert!(matches!(
            store.set_texture(handle, "_EmissionMap", MeshTexture(9)),
            SetTextureOutcome::Updated { freed: Some(_), .. },
        ));
        assert_eq!(store.get(handle).unwrap().emissive, MeshTexture(9));

        let plain = store
            .create_runtime(&asset("texgen://b"), &mut shaders, &mut resolver)
            .unwrap();
        assert_eq!(
            store.get(plain).unwrap().emissive,
            DEFAULT_EMISSIVE,
            "a material whose shader declares no emissive map keeps the emissive default"
        );
    }

    #[test]
    fn replacing_a_texture_retires_the_row_but_keeps_other_roles_alive() {
        let mut store = MaterialStore::new();
        let mut shaders = ShaderRegistry::new();
        let mut resolver = FakeResolver(HashMap::new());
        let mut shared = asset("texgen://a");
        shared.shader = "emissive.wgsl".to_owned();
        shared.properties.push((
            "_EmissionMap".to_owned(),
            PropertyValueSer::Texture("texgen://a".to_owned()),
        ));
        let handle = store
            .create_runtime(&shared, &mut shaders, &mut resolver)
            .unwrap();
        let old = store.get(handle).unwrap().albedo;
        store.get_mut(handle).unwrap().gpu_index = 11;
        assert_eq!(
            store.set_texture(handle, "_BaseMap", old),
            SetTextureOutcome::Updated {
                row: 0,
                freed: None
            },
        );
        assert_eq!(
            store.set_texture(handle, "_BaseMap", MeshTexture::WHITE),
            SetTextureOutcome::Updated {
                row: 11,
                freed: None
            },
        );
        assert_eq!(store.get(handle).unwrap().emissive, old);
        assert_eq!(
            store.set_texture(handle, "_EmissionMap", MeshTexture::WHITE),
            SetTextureOutcome::Updated {
                row: 0,
                freed: Some(old)
            },
        );
        let loaded = store
            .create_runtime(&shared, &mut shaders, &mut resolver)
            .unwrap();
        assert_ne!(
            loaded, handle,
            "original content must not dedup to the modified entry"
        );
        assert_eq!(store.get(loaded).unwrap().albedo, old);
    }

    /// A URI-cache slot no material references (seeded by
    /// `update_texture_uri`, or left behind by a failed create) is still
    /// returned by the full teardown, so its slot is freed.
    #[test]
    fn reset_reclaim_reports_cached_but_unreferenced_slots() {
        let mut store = MaterialStore::new();
        store.texture_by_uri.insert(
            (DATA_TEX_FORMAT, "bsp://m.bsp#rows".to_string()),
            MeshTexture(0x0005_0000),
        );
        let reclaim = store.reset_reclaim();
        assert_eq!(
            reclaim.textures,
            vec![MeshTexture(0x0005_0000)],
            "the cached slot is freed even though no material references it"
        );
        assert!(store.texture_uri_entries().next().is_none());
        assert!(
            store.reset_reclaim().textures.is_empty(),
            "no slot is returned twice"
        );
    }
}
