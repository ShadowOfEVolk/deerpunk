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
use crate::texture_array::{with_linear_filter, TextureRole, FILTER_LINEAR_BIT};

/// Resolved property value — textures resolved to GPU slots, scalars inline.
#[derive(Clone, Debug)]
pub enum PropertyValue {
    Float(f32),
    Color([f32; 4]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    /// Resolved texture slot in the renderer's texture array.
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
    /// Resolved scalar params for the GPU SSBO entry.
    pub color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Extra scalar params (`params.zw` of the GPU row): float shader props
    /// outside the PBR convention, in declaration order (see
    /// [`fill_draw_fields`]).
    pub extra_params: [f32; 2],
    pub emission: [f32; 4],
    /// From shader `#@shader pass=...` (opaque vs transparent queue, etc.).
    pub render_pass: RenderPass,
    /// Distinct `(role, raw slot)` pairs this material references (see
    /// [`entry_texture_slots`]); drives the texture-slot refcounts.
    texture_slots: Vec<(TextureRole, MeshTexture)>,
}

impl MaterialEntry {
    /// Create a white/default entry.
    fn white() -> Self {
        Self {
            shader: 0,
            props: Vec::new(),
            gpu_index: 0,
            generation: 0,
            albedo: MeshTexture::WHITE,
            normal: MeshTexture::WHITE,
            orm: MeshTexture::WHITE,
            emissive: MeshTexture::WHITE,
            color: [1.0; 4],
            metallic: 0.0,
            roughness: 0.5,
            extra_params: [0.0; 2],
            emission: [0.0; 4],
            render_pass: RenderPass::MeshOpaque,
            texture_slots: Vec::new(),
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
    /// GPU texture slots by (role, resource URI): one texture can serve
    /// several roles (e.g. a grayscale map as both albedo and ORM), and each
    /// role is its own array.
    texture_by_uri: HashMap<(TextureRole, String), MeshTexture>,
    /// Live owner count per material handle (see [`Self::retain`] /
    /// [`Self::release`]). Every handle minted by a create path starts with
    /// one owner.
    refs: HashMap<u32, u32>,
    /// Live referencing-material count per (role, raw slot); the slot may go
    /// back to the texture pool when it reaches zero.
    slot_refs: HashMap<(TextureRole, u32), u32>,
}

/// [`MaterialStore::set_texture`] result: why nothing was freed, or the slot
/// the material no longer references (the caller frees it in the renderer,
/// same as [`MaterialStore::release`]).
#[derive(Debug, PartialEq, Eq)]
pub enum SetTextureOutcome {
    /// Unknown handle (white / already released).
    InvalidHandle,
    /// `prop_name` is not one of the four texture slots.
    UnknownProp,
    /// Updated; `Some` names the replaced slot to free.
    Updated {
        freed: Option<(TextureRole, MeshTexture)>,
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
    /// `(role, uri)` → slot texture cache entries.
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
    pub textures: Vec<(TextureRole, MeshTexture)>,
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
    /// All referenced texture slots, per role.
    pub textures: Vec<(TextureRole, MeshTexture)>,
    /// Uploaded material SSBO rows.
    pub rows: Vec<u32>,
}

/// Raw slot value without the filter flag (the canonical slot key).
fn raw_slot(slot: MeshTexture) -> u32 {
    slot.0 & !FILTER_LINEAR_BIT
}

/// Distinct `(role, raw slot)` pairs one material references: the four
/// convenience slots plus any texture property, deduplicated (the `_BaseMap`
/// property and the `albedo` field are the same slot). Stored on the entry at
/// creation and consulted again on release, so the refcount pairs always
/// match.
fn entry_texture_slots(
    meta: &ShaderMeta,
    props: &[PropertyValue],
    entry: &MaterialEntry,
) -> Vec<(TextureRole, MeshTexture)> {
    use TextureRole as R;
    let mut out: Vec<(TextureRole, MeshTexture)> = Vec::new();
    let mut push = |role: R, slot: MeshTexture| {
        let raw = raw_slot(slot);
        if raw == MeshTexture::WHITE.0 {
            return;
        }
        if !out.iter().any(|(r, s)| *r == role && raw_slot(*s) == raw) {
            out.push((role, MeshTexture(raw)));
        }
    };
    push(R::Albedo, entry.albedo);
    push(R::Normal, entry.normal);
    push(R::Orm, entry.orm);
    push(R::Emissive, entry.emissive);
    for (prop_meta, value) in meta.properties.iter().zip(props.iter()) {
        if let PropertyValue::Texture(slot) = value {
            push(R::from_prop_name(&prop_meta.name), *slot);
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
        let mut textures: Vec<(TextureRole, MeshTexture)> = self
            .slot_refs
            .keys()
            .map(|&(role, raw)| (role, MeshTexture(raw)))
            .collect();
        // URI-cache slots without a referencing material (seeded by
        // `update_texture_uri`, or left behind by a failed create) are
        // freed too.
        for (&(role, _), &slot) in &self.texture_by_uri {
            textures.push((role, slot));
        }
        textures.sort_by_key(|&(role, slot)| (role as u32, slot.0));
        textures.dedup();
        self.entries.clear();
        self.by_path.clear();
        self.by_hash.clear();
        self.texture_by_uri.clear();
        self.refs.clear();
        self.slot_refs.clear();
        MaterialStoreReclaim { textures, rows }
    }

    /// After shader hot-reload: force GPU material rows to be re-uploaded.
    pub fn bump_shader_generations(&mut self) {
        for entry in self.entries.iter_mut().filter_map(|e| e.as_mut()) {
            if entry.shader == 0 {
                continue;
            }
            entry.generation += 1;
            entry.gpu_index = 0;
        }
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

        let owned_slots = entry.texture_slots.clone();
        let mut textures = Vec::new();
        for (role, slot) in owned_slots {
            if let Some(count) = self.slot_refs.get_mut(&(role, slot.0)) {
                *count -= 1;
                if *count == 0 {
                    self.slot_refs.remove(&(role, slot.0));
                    // Forget the URI cache entry so a later resolve of the
                    // same URI uploads into a fresh (possibly reused) layer
                    // instead of aliasing a freed one.
                    self.texture_by_uri
                        .retain(|&(r, _), s| !(r == role && raw_slot(*s) == slot.0));
                    textures.push((role, slot));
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
        entry.texture_slots = entry_texture_slots(&shader_meta, &entry.props, entry);
        let texture_slots = entry.texture_slots.clone();

        self.by_hash.insert(hash, handle);
        self.retain(handle);
        for (role, slot) in texture_slots {
            *self.slot_refs.entry((role, slot.0)).or_insert(0) += 1;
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
            sun_dir: [0.0, 0.0, 1.0, 0.0],
            ambient: [0.0; 4],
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
    /// URI is already uploaded under, in place. The slot keys stay valid —
    /// materials keep sampling the same array layer with the same filter
    /// flag, so every material referencing the URI picks up the new pixels
    /// on the next frame.
    ///
    /// A URI the store has never uploaded is materialized now, in every
    /// texture-set role: the API is keyed by URI alone and cannot know
    /// which texture property a later material will reference it with. The
    /// per-role uploads are one-time (later calls take the rewrite path);
    /// a role whose pool refuses the upload logs the error and is retried
    /// on the next call.
    ///
    /// `pixels` — `width * height * 4` RGBA8 bytes. Resizing an
    /// already-uploaded URI is an error (v1 rewrites in place only).
    pub fn update_texture_uri(
        &mut self,
        uri: &str,
        width: u32,
        height: u32,
        pixels: &[u8],
        renderer: &mut crate::renderer::Renderer,
    ) -> Result<(), String> {
        // Same normalization the GPU texture resolver applies, so both paths
        // key the URI cache identically.
        let uri = deerpunk_engine_common::resource::fallback_name_to_texgen_uri(uri)
            .unwrap_or(uri);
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
        for role in TextureRole::ALL {
            let cached = self.texture_by_uri.get(&(role, uri.to_string())).copied();
            let result = match cached {
                Some(slot) => {
                    rewritten += 1;
                    log::trace!(
                        "[renderer] update_texture: rewriting {role:?} slot {:#x} (class {} layer {})",
                        slot.0,
                        slot.0 >> 16,
                        slot.0 & 0x7FFF
                    );
                    renderer.rewrite_texture_slot(role, slot, width, height, pixels)
                }
                None => {
                    let slot = renderer.upload_texture_for(role, pixels, width, height);
                    if slot == MeshTexture::WHITE {
                        Err(format!("{role:?} pool refused the upload (see the renderer log)"))
                    } else {
                        seeded += 1;
                        self.texture_by_uri.insert((role, uri.to_string()), slot);
                        Ok(())
                    }
                }
            };
            match result {
                Ok(()) => {}
                Err(err) => last_error = Some(err),
            }
        }
        log::trace!(
            "[renderer] update_texture '{uri}' {width}x{height}: {rewritten} rewritten, {seeded} seeded"
        );
        if rewritten + seeded == 0 {
            return Err(format!(
                "update_texture '{uri}': no texture pool took the {width}x{height} update: {}",
                last_error.unwrap_or_default()
            ));
        }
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
        let role = TextureRole::from_prop_name(prop_name);
        let Some(entry) = self
            .entries
            .get_mut(handle.0 as usize - 1)
            .and_then(|e| e.as_mut())
        else {
            return SetTextureOutcome::InvalidHandle;
        };
        // A replacement keeps the material's filtering: the flag lives in the slot.
        let current = match prop_name {
            "_BaseMap" => entry.albedo,
            "_NormalMap" => entry.normal,
            "_ORMMap" => entry.orm,
            "_EmissionMap" => entry.emissive,
            _ => return SetTextureOutcome::UnknownProp,
        };
        let slot = if current.0 & FILTER_LINEAR_BIT != 0 {
            with_linear_filter(slot)
        } else {
            slot
        };
        match prop_name {
            "_BaseMap" => entry.albedo = slot,
            "_NormalMap" => entry.normal = slot,
            "_ORMMap" => entry.orm = slot,
            "_EmissionMap" => entry.emissive = slot,
            _ => return SetTextureOutcome::UnknownProp,
        }
        // Invalidate GPU cache — next resolve_gpu re-uploads.
        entry.gpu_index = 0;
        entry.generation = entry.generation.wrapping_add(1);

        let old_raw = raw_slot(current);
        let new_raw = raw_slot(slot);
        if old_raw == new_raw {
            return SetTextureOutcome::Updated { freed: None };
        }
        // Swap the stored pairing and the refcounts with it.
        let position = entry
            .texture_slots
            .iter()
            .position(|&(r, s)| r == role && s.0 == old_raw);
        if let Some(position) = position {
            entry.texture_slots.remove(position);
        }
        let mut freed = None;
        if old_raw != MeshTexture::WHITE.0 {
            if let Some(count) = self.slot_refs.get_mut(&(role, old_raw)) {
                *count -= 1;
                if *count == 0 {
                    self.slot_refs.remove(&(role, old_raw));
                    self.texture_by_uri
                        .retain(|&(r, _), s| !(r == role && raw_slot(*s) == old_raw));
                    freed = Some((role, MeshTexture(old_raw)));
                }
            }
        }
        if new_raw != MeshTexture::WHITE.0 {
            let known = entry
                .texture_slots
                .iter()
                .any(|&(r, s)| r == role && s.0 == new_raw);
            if !known {
                entry.texture_slots.push((role, MeshTexture(new_raw)));
                *self.slot_refs.entry((role, new_raw)).or_insert(0) += 1;
            }
        }
        SetTextureOutcome::Updated { freed }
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
    for (prop_meta, value) in meta.properties.iter().zip(entry.props.iter()) {
        match (prop_meta.name.as_str(), value) {
            ("_BaseColor", PropertyValue::Color(v)) => entry.color = *v,
            ("_Emission", PropertyValue::Color(v)) => entry.emission = *v,
            ("_Metallic", PropertyValue::Float(v)) => entry.metallic = *v,
            ("_Roughness", PropertyValue::Float(v)) => entry.roughness = *v,
            ("_BaseMap", PropertyValue::Texture(slot)) => entry.albedo = *slot,
            ("_NormalMap", PropertyValue::Texture(slot)) => entry.normal = *slot,
            ("_ORMMap", PropertyValue::Texture(slot)) => entry.orm = *slot,
            ("_EmissionMap", PropertyValue::Texture(slot)) => entry.emissive = *slot,
            // Float props outside the PBR convention land in the free
            // `params.zw` slots of the GPU row, in declaration order
            // (shader-defined extras, e.g. the sprite's `_SpriteScreen`).
            (_, PropertyValue::Float(v)) => {
                if entry.extra_params[0] == 0.0 && entry.extra_params[1] == 0.0 {
                    entry.extra_params[0] = *v;
                } else {
                    entry.extra_params[1] = *v;
                }
            }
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
            let slot = tex_resolver.resolve(path, TextureRole::from_prop_name(prop_name))?;
            Ok(PropertyValue::Texture(slot))
        }
        (PropertyValueSer::Texture(path), K::TextureCube) => {
            let slot = tex_resolver.resolve(path, TextureRole::from_prop_name(prop_name))?;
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
            let uri = deerpunk_engine_common::resource::fallback_name_to_texgen_uri(name)
                .unwrap_or(name.as_str());
            let slot = tex_resolver
                .resolve(uri, TextureRole::from_prop_name(prop_name))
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
    /// Resolve a texture URI (or `slot:N`) to a slot in the texture array of
    /// `role` (albedo / normal / ORM).
    fn resolve(&mut self, path: &str, role: TextureRole) -> Result<MeshTexture, String>;
    /// Raw WGSL for `asset.shader` (via [`ShaderSource`] in [`ResourceManager`]).
    fn load_shader_source(&mut self, path: &str) -> Result<String, String>;
    /// Gamedir root for `#include` in shader sources (same as [`ResourceManager::base_dir`]).
    fn shader_content_root(&self) -> std::path::PathBuf;
}

/// URI → [`ResourceManager::load`] → GPU upload. Fallback names map to `texgen://…`.
pub struct GpuTextureResolver<'a> {
    pub resources: &'a deerpunk_engine_common::resource::ResourceManager,
    pub renderer: &'a mut crate::renderer::Renderer,
    /// Dedup GPU uploads by (role, resource URI)
    /// (usually [`MaterialStore::texture_by_uri`]).
    pub uploaded: &'a mut HashMap<(TextureRole, String), MeshTexture>,
}

impl<'a> GpuTextureResolver<'a> {
    pub fn new(
        resources: &'a deerpunk_engine_common::resource::ResourceManager,
        renderer: &'a mut crate::renderer::Renderer,
        uploaded: &'a mut HashMap<(TextureRole, String), MeshTexture>,
    ) -> Self {
        Self {
            resources,
            renderer,
            uploaded,
        }
    }
}

impl<'a> TextureResolver for GpuTextureResolver<'a> {
    fn resolve(&mut self, path: &str, role: TextureRole) -> Result<MeshTexture, String> {
        if let Some(rest) = path.strip_prefix("slot:") {
            let n: u32 = rest
                .parse()
                .map_err(|_| format!("bad slot path '{path}'"))?;
            return Ok(MeshTexture(n));
        }
        let uri =
            deerpunk_engine_common::resource::fallback_name_to_texgen_uri(path).unwrap_or(path);

        if let Some(&slot) = self.uploaded.get(&(role, uri.to_string())) {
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
        let slot = match &image {
            TextureImage::Compressed(img) => {
                let slot = self.renderer.upload_compressed_texture_for(role, img);
                crate::upload_log::texture(
                    &format!("`{uri}` {}", img.format.name()),
                    img.width,
                    img.height,
                    img.payload_bytes(),
                );
                slot
            }
            TextureImage::Rgba(img) => {
                let slot =
                    self.renderer
                        .upload_texture_for(role, &img.pixels, img.width, img.height);
                crate::upload_log::texture(
                    &format!("`{uri}`"),
                    img.width,
                    img.height,
                    img.pixels.len(),
                );
                slot
            }
        };
        self.uploaded.insert((role, uri.to_string()), slot);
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

    /// One slot per distinct texture URI; no GPU.
    struct FakeResolver(HashMap<String, MeshTexture>);

    impl TextureResolver for FakeResolver {
        fn resolve(&mut self, path: &str, _role: TextureRole) -> Result<MeshTexture, String> {
            let next = self.0.len() as u32 + 1;
            Ok(*self.0.entry(path.to_owned()).or_insert(MeshTexture(next)))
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
        assert_eq!(store.get(a).unwrap().albedo, MeshTexture(1));
        assert_eq!(store.get(b).unwrap().albedo, MeshTexture(2));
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
            "both materials reference the same array layer"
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
        assert_eq!(store.get(a_again).unwrap().albedo, MeshTexture(1));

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
        assert!(
            release
                .textures
                .contains(&(TextureRole::Albedo, MeshTexture(1)))
                && release.textures.len() == 1,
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
        let mut slots: Vec<_> = reclaim
            .textures
            .iter()
            .map(|&(role, slot)| (role, slot.0))
            .collect();
        slots.sort_by_key(|&(role, slot)| (role as u32, slot));
        assert_eq!(
            slots,
            vec![(TextureRole::Albedo, 1), (TextureRole::Albedo, 2)],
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
        use crate::texture_array::slot_layer;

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
        assert_eq!(slot_layer(slot), 1, "the layer stays readable");
        assert_eq!(
            store.get(nearest).unwrap().albedo.0 & FILTER_LINEAR_BIT,
            0,
            "nearest shader leaves the slot plain"
        );

        // `nearest` still references the old slot: nothing is freed yet.
        assert!(matches!(
            store.set_texture(linear, "_BaseMap", MeshTexture(7)),
            SetTextureOutcome::Updated { freed: None },
        ));
        let slot = store.get(linear).unwrap().albedo.0;
        assert_ne!(slot & FILTER_LINEAR_BIT, 0, "set_texture keeps the mark");
        assert_eq!(slot_layer(slot), 7);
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
            MeshTexture(2),
            "second distinct URI, own role"
        );
        assert_ne!(entry.albedo, entry.emissive);

        assert!(matches!(
            store.set_texture(handle, "_EmissionMap", MeshTexture(9)),
            SetTextureOutcome::Updated { freed: Some(_) },
        ));
        assert_eq!(store.get(handle).unwrap().emissive, MeshTexture(9));

        let plain = store
            .create_runtime(&asset("texgen://b"), &mut shaders, &mut resolver)
            .unwrap();
        assert_eq!(store.get(plain).unwrap().emissive, MeshTexture::WHITE);
    }

    /// A URI-cache slot no material references (seeded by
    /// `update_texture_uri`, or left behind by a failed create) is still
    /// returned by the full teardown, so its array layer is freed.
    #[test]
    fn reset_reclaim_reports_cached_but_unreferenced_slots() {
        let mut store = MaterialStore::new();
        store.texture_by_uri.insert(
            (TextureRole::Orm, "bsp://m.bsp#lightstyles".to_string()),
            MeshTexture(0x0001_0005),
        );
        let reclaim = store.reset_reclaim();
        assert_eq!(
            reclaim.textures,
            vec![(TextureRole::Orm, MeshTexture(0x0001_0005))],
            "the cached slot is freed even though no material references it"
        );
    }
}
