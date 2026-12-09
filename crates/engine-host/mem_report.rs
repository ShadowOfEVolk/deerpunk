//! Console `memreport` — one log dump of renderer + host memory occupancy
//! for leak diagnostics across scene loads / map changes.
//!
//! GPU buckets come from [`Renderer::vram_usage`] (`r_speeds` uses the same
//! numbers); the occupancy lines report live vs allocated (released,
//! awaiting reuse) resources so a scene-switch leak shows up as a rising
//! live count while pools stay bounded.

use std::collections::HashMap;

use deerpunk_engine_renderer::material_store::MaterialStore;
use deerpunk_engine_renderer::texture_pool::slot_index;
use deerpunk_engine_renderer::Renderer;

use crate::cmd::{CmdSystem, CommandRegistration};

/// Rows of the per-texture table logged by `memreport`.
const TEXTURE_TOP_ROWS: usize = 25;

pub fn register_commands(cmd: &mut CmdSystem) {
    cmd.register(CommandRegistration::new("memreport").execute(|ctx| {
        let Some(client) = ctx.cmd.client_engine_mut() else {
            log::warn!("[memreport] no client engine");
            return;
        };

        let vram = client.renderer().vram_usage();
        log::info!(
            "[memreport] vram mesh {} tex {} mat {} targets {} scene {}",
            fmt_bytes(vram.meshes),
            fmt_bytes(vram.textures),
            fmt_bytes(vram.materials),
            fmt_bytes(vram.targets),
            fmt_bytes(vram.scene)
        );

        let (textures, free) = client.renderer().texture_pool_stats();
        log::info!(
            "[memreport] tex pool: {textures} textures, {free} released slots"
        );

        log_texture_breakdown(client.renderer(), &client.material_store);

        let mats = client.material_store.stats();
        let alloc = &client.renderer().material_allocator;
        log::info!(
            "[memreport] materials: {} live, {} allocated slots, {} paths, {} hashes, {} uri-cache entries, {} owners; ssbo {} live rows ({} free) in {}",
            mats.live,
            mats.allocated,
            mats.paths,
            mats.content_hashes,
            mats.uri_cache,
            mats.owners,
            alloc.live_len(),
            alloc.free_row_count(),
            fmt_bytes(alloc.buffer_bytes())
        );

        log::info!(
            "[memreport] meshes: {} gpu live, {} slab bytes; scene slots {} (high water {})",
            client.renderer().mesh_gpu_live_count(),
            fmt_bytes(client.renderer().mesh_buffer_pool().total_bytes()),
            client.renderer().scene.slot_count(),
            client.renderer().scene.slot_high_water()
        );
    }));
}

/// One display row of the per-texture table: a renderer texture
/// (pool slot or pool-external atlas) joined with its resource URI.
struct TextureRow {
    /// Slot tag (`#12`, `sprite atlas`) or the URI materials reference it by.
    label: String,
    bucket: &'static str,
    width: u32,
    height: u32,
    format: String,
    mips: u32,
    bytes: u64,
    /// Released (freed, awaiting reuse): still reserved, shown because its
    /// bytes count toward the `tex` bucket.
    released: bool,
}

/// Per-texture VRAM table: every renderer texture joined with the material
/// store's URI cache, sorted by bytes desc; top [`TEXTURE_TOP_ROWS`] rows
/// plus a per-bucket summary. Diagnostic only — allocations are fine here.
fn log_texture_breakdown(renderer: &Renderer, materials: &MaterialStore) {
    let uri_by_slot: HashMap<u32, &str> = materials
        .texture_uri_entries()
        .map(|(uri, slot)| (slot_index(slot.0), uri))
        .collect();

    let mut rows: Vec<TextureRow> = renderer
        .texture_info_rows()
        .into_iter()
        .map(|info| {
            let (label, bucket) = match info.slot {
                Some(slot) => match uri_by_slot.get(&slot) {
                    Some(uri) => ((*uri).to_string(), texture_bucket(Some(uri), None)),
                    // Pool init order: albedo, emissive, normal, ORM.
                    None if (slot as usize) < 4 => {
                        let name = ["albedo", "emissive", "normal", "orm"][slot as usize];
                        (format!("default {name}"), "pool defaults")
                    }
                    None => (format!("slot #{slot}"), "other"),
                },
                None => match info.tag {
                    Some(tag) => (tag.to_string(), texture_bucket(None, Some(tag))),
                    None => ("renderer".to_string(), "other"),
                },
            };
            TextureRow {
                label,
                bucket,
                width: info.width,
                height: info.height,
                format: info.format,
                mips: info.mips,
                bytes: info.bytes,
                released: info.released,
            }
        })
        .collect();

    rows.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.label.cmp(&b.label)));
    let total: u64 = rows.iter().map(|row| row.bytes).sum();
    log::info!(
        "[memreport] textures: {} rows, {} (pool + sprite atlas + map); top {} by bytes:",
        rows.len(),
        fmt_bytes(total),
        TEXTURE_TOP_ROWS
    );
    for row in rows.iter().take(TEXTURE_TOP_ROWS) {
        log::info!(
            "[memreport] tex {} {}x{} {} m={} {} {}{}",
            row.label,
            row.width,
            row.height,
            row.format,
            row.mips,
            fmt_bytes(row.bytes),
            row.bucket,
            if row.released { " (released)" } else { "" }
        );
    }

    let mut buckets: Vec<(&'static str, usize, u64)> = Vec::new();
    for row in &rows {
        match buckets.iter_mut().find(|(name, _, _)| *name == row.bucket) {
            Some((_, count, bytes)) => {
                *count += 1;
                *bytes += row.bytes;
            }
            None => buckets.push((row.bucket, 1, row.bytes)),
        }
    }
    buckets.sort_by(|a, b| b.2.cmp(&a.2));
    let summary = buckets
        .iter()
        .map(|(name, count, bytes)| format!("{name} {count} / {}", fmt_bytes(*bytes)))
        .collect::<Vec<_>>()
        .join(", ");
    log::info!("[memreport] tex buckets: {summary}");
}

/// Bucket of one texture row: renderer-owned atlases by tag, everything
/// else by URI scheme (`bsp://` lightmaps split from regular bsp textures).
fn texture_bucket(uri: Option<&str>, tag: Option<&str>) -> &'static str {
    if let Some("sprite atlas") = tag {
        return "sprite";
    }
    let Some(uri) = uri else { return "other" };
    match uri.split_once("://") {
        Some(("bsp", rest)) if rest.contains("#lightmap") => "bsp lightmap",
        Some(("bsp", _)) => "bsp tex",
        Some(("mdl", _)) => "mdl",
        Some(("sprite", _)) => "sprite",
        _ => "other",
    }
}

fn fmt_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "K", "M", "G"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}
