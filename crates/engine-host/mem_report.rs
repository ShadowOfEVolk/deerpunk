//! Console `memreport` — one log dump of renderer + host memory occupancy
//! for leak diagnostics across scene loads / map changes.
//!
//! GPU buckets come from [`Renderer::vram_usage`] (`r_speeds` uses the same
//! numbers); the occupancy lines report live vs allocated (released,
//! awaiting reuse) resources so a scene-switch leak shows up as a rising
//! live count while pools stay bounded.

use std::collections::HashMap;
use std::sync::Arc;

use deerpunk_engine_common::mem::{self, Domain, HeapSnapshot, Rates};
use deerpunk_engine_common::world::WorldMemory;
use deerpunk_engine_ffi::GamelibHeapStats;
use deerpunk_engine_renderer::material_store::MaterialStore;
use deerpunk_engine_renderer::texture_pool::slot_index;
use deerpunk_engine_renderer::{Renderer, VramUsage};
use serde_json::Value;

use crate::cmd::{CmdSystem, CommandRegistration};
use crate::inspector::ServerInspectShare;

/// Rows of the per-texture table logged by `memreport`.
const TEXTURE_TOP_ROWS: usize = 25;

/// Indent of a domain's rates line: past the 4-space tree indent and the
/// 13-wide label column.
const RATES_INDENT: &str = "                    ";

/// `memlist` domain order: renderer first, then CPU UI and inspector, then the
/// engine heaps. Fixed here, independent of [`Domain::ALL`]; empty domains are
/// still omitted.
const MEMLIST_DOMAINS: [Domain; Domain::COUNT] = [
    Domain::Render,
    Domain::Ui,
    Domain::Inspector,
    Domain::Client,
    Domain::Server,
    Domain::Assets,
    Domain::Audio,
    Domain::Log,
    Domain::Other,
];

pub fn register_commands(cmd: &mut CmdSystem, share: Arc<ServerInspectShare>) {
    cmd.register(CommandRegistration::new("memlist").execute(move |ctx| {
        let report = gather_report(ctx.cmd, &share);
        for line in memlist_lines(&report) {
            log::info!("[memlist] {line}");
        }
    }));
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

// ── memlist ──────────────────────────────────────────────────

/// Plain-data snapshot the `memlist` formatter renders. The command closure
/// only gathers it; every layout decision lives in [`memlist_lines`].
struct MemReport {
    /// Process RSS, `None` on platforms without a reader.
    rss: Option<u64>,
    heap: HeapSnapshot,
    /// Last closed window's rates, indexed by [`Domain`].
    rates: [Rates; Domain::COUNT],
    /// Sim-thread snapshot; `None` until the first one arrives.
    server_ecs: Option<WorldMemory>,
    server_game: Option<GamelibHeapStats>,
    /// Main-thread reads (`None` without a client engine).
    client_ecs: Option<WorldMemory>,
    client_game: Option<GamelibHeapStats>,
    assets_bytes: u64,
    assets_count: u64,
    vram: Option<VramUsage>,
}

/// Gather the `memlist` inputs. Server ECS / game-dll numbers come from the
/// last published sim-thread snapshot (they cannot be read from here); client
/// numbers and VRAM are read directly on this, the main, thread.
fn gather_report(cmd: &CmdSystem, share: &ServerInspectShare) -> MemReport {
    let (server_ecs, server_game) = parse_share(share.mem_snapshot());
    let (assets_bytes, assets_count) = cmd.resources().map_or((0, 0), |r| r.memory_usage());
    let (client_ecs, client_game, vram) = match cmd.client_engine_mut() {
        Some(client) => (
            Some(client.world.memory_usage()),
            client.gamelib_heap_stats(),
            Some(client.renderer().vram_usage()),
        ),
        None => (None, None, None),
    };
    MemReport {
        rss: mem::process_rss(),
        heap: mem::snapshot(),
        rates: mem::rates(),
        server_ecs,
        server_game,
        client_ecs,
        client_game,
        assets_bytes,
        assets_count,
        vram,
    }
}

/// Decode the sim-thread `mem` snapshot into ECS + game-dll data; each side is
/// `None` when the snapshot is missing or the field is `null`.
fn parse_share(
    snapshot: Option<(u64, Arc<Value>)>,
) -> (Option<WorldMemory>, Option<GamelibHeapStats>) {
    let Some((_, value)) = snapshot else {
        return (None, None);
    };
    let ecs = value.get("ecs").and_then(|e| {
        Some(WorldMemory {
            bytes: e.get("bytes")?.as_u64()?,
            entities: e.get("entities")?.as_u64()?,
            components: e.get("components")?.as_u64()?,
        })
    });
    let game = value.get("game").and_then(|g| {
        Some(GamelibHeapStats {
            live_bytes: g.get("live_bytes")?.as_u64()?,
            peak_bytes: g.get("peak_bytes")?.as_u64()?,
            allocs: g.get("allocs")?.as_u64()?,
            ..Default::default()
        })
    });
    (ecs, game)
}

/// Render the `memlist` tree. Domains print in [`MEMLIST_DOMAINS`] order; a
/// domain with no live bytes and no live allocs is dropped, and a rates line
/// appears only once the window has data.
fn memlist_lines(report: &MemReport) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push("memlist".to_string());
    lines.push(format!(
        "  process    rss {}",
        report.rss.map_or_else(|| "n/a".to_string(), fmt_iec)
    ));
    lines.push(format!(
        "  heap       {} live · peak {} · {} allocs",
        fmt_iec(report.heap.total.live_bytes),
        fmt_iec(report.heap.total.peak_bytes),
        thousands(report.heap.total.allocs)
    ));

    for domain in MEMLIST_DOMAINS {
        let usage = report.heap.domains[domain as usize];
        if usage.live_bytes == 0 && usage.allocs == 0 {
            continue;
        }
        lines.push(format!(
            "    {:<13}   {} · {} allocs",
            domain_label(domain),
            fmt_iec(usage.live_bytes),
            thousands(usage.allocs)
        ));
        let rates = report.rates[domain as usize];
        if rates.allocs_per_sec != 0.0 {
            let frame = if domain == Domain::Server {
                "per tick"
            } else {
                "per frame"
            };
            lines.push(format!(
                "{RATES_INDENT}{} allocs/s · {}/s · {frame} {} allocs · {}",
                fmt_rate(rates.allocs_per_sec),
                fmt_iec(rates.bytes_per_sec as u64),
                thousands(rates.allocs_per_frame as u64),
                fmt_iec(rates.bytes_per_frame as u64)
            ));
        }
    }

    lines.push("  game dll   (own heaps)".to_string());
    lines.push(game_line("server", report.server_game.as_ref()));
    lines.push(game_line("client", report.client_game.as_ref()));

    lines.push("  ecs worlds".to_string());
    lines.push(ecs_line("server", report.server_ecs));
    lines.push(ecs_line("client", report.client_ecs));

    lines.push(format!(
        "  assets     {} in {} assets",
        fmt_iec(report.assets_bytes),
        thousands(report.assets_count)
    ));

    if let Some(vram) = report.vram {
        lines.push(format!("  vram       {}", fmt_iec(vram.total())));
        lines.push(format!(
            "    meshes {} · textures {} · materials {} · targets {} · scene {}",
            fmt_iec(vram.meshes),
            fmt_iec(vram.textures),
            fmt_iec(vram.materials),
            fmt_iec(vram.targets),
            fmt_iec(vram.scene)
        ));
    }
    lines
}

fn game_line(label: &str, stats: Option<&GamelibHeapStats>) -> String {
    match stats {
        Some(s) => format!(
            "    {label:<6}     {} live · peak {} · {} allocs",
            fmt_iec(s.live_bytes),
            fmt_iec(s.peak_bytes),
            thousands(s.allocs)
        ),
        None => format!("    {label:<6}     n/a"),
    }
}

fn ecs_line(label: &str, ecs: Option<WorldMemory>) -> String {
    match ecs {
        Some(m) => format!(
            "    {label:<6}     {} · {} entities · {} components",
            fmt_iec(m.bytes),
            thousands(m.entities),
            thousands(m.components)
        ),
        None => format!("    {label:<6}     n/a"),
    }
}

/// Domain label in the tree; the client/server domains are the engine heaps.
fn domain_label(domain: Domain) -> &'static str {
    match domain {
        Domain::Client => "client.engine",
        Domain::Server => "server.engine",
        Domain::Assets => "assets",
        Domain::Audio => "audio",
        Domain::Other => "other",
        Domain::Render => "render",
        Domain::Ui => "ui",
        Domain::Inspector => "inspector",
        Domain::Log => "log",
    }
}

/// IEC byte units with one decimal (`412.3 MiB`); bare bytes below 1 KiB.
fn fmt_iec(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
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

/// Group digits with spaces (`1 234 567`), matching the console's display.
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

/// Compact per-second count (`41.2k`); plain integer below 1000.
fn fmt_rate(value: f64) -> String {
    if value >= 1_000_000.0 {
        format!("{:.1}M", value / 1_000_000.0)
    } else if value >= 1_000.0 {
        format!("{:.1}k", value / 1_000.0)
    } else {
        format!("{}", value.round() as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::mem::Usage;

    /// Fixed report: six domains carry data (`Render`, `Ui`, `Client`,
    /// `Server`, `Assets`, `Other`), `Audio` is empty (must be omitted), the
    /// client game-dll and server ECS snapshots are missing (`n/a`), and both a
    /// per-frame and a per-tick rates line are present.
    fn fixed() -> MemReport {
        let mut heap = HeapSnapshot::default();
        heap.total = Usage {
            live_bytes: 33_554_432, // 32.0 MiB
            peak_bytes: 41_943_040, // 40.0 MiB
            allocs: 1_234_567,
            ..Default::default()
        };
        heap.domains[Domain::Render as usize] = Usage {
            live_bytes: 8_388_608, // 8.0 MiB
            allocs: 2_711,
            ..Default::default()
        };
        heap.domains[Domain::Ui as usize] = Usage {
            live_bytes: 262_144, // 256.0 KiB
            allocs: 1_200,
            ..Default::default()
        };
        heap.domains[Domain::Client as usize] = Usage {
            live_bytes: 1_572_864, // 1.5 MiB
            allocs: 812_340,
            ..Default::default()
        };
        heap.domains[Domain::Server as usize] = Usage {
            live_bytes: 1_048_576, // 1.0 MiB
            allocs: 12_000,
            ..Default::default()
        };
        heap.domains[Domain::Assets as usize] = Usage {
            live_bytes: 524_288, // 512.0 KiB
            allocs: 40,
            ..Default::default()
        };
        heap.domains[Domain::Audio as usize] = Usage::default();
        heap.domains[Domain::Other as usize] = Usage {
            live_bytes: 262_144, // 256.0 KiB
            allocs: 5,
            ..Default::default()
        };

        let mut rates = [Rates::default(); Domain::COUNT];
        rates[Domain::Render as usize] = Rates {
            allocs_per_sec: 2_711.0,
            bytes_per_sec: 1_048_576.0,
            allocs_per_frame: 45.0,
            bytes_per_frame: 17_408.0,
        };
        rates[Domain::Ui as usize] = Rates {
            allocs_per_sec: 600.0,
            bytes_per_sec: 32_768.0,
            allocs_per_frame: 10.0,
            bytes_per_frame: 546.0,
        };
        rates[Domain::Client as usize] = Rates {
            allocs_per_sec: 41_200.0,
            bytes_per_sec: 3_250_000.0,
            allocs_per_frame: 687.0,
            bytes_per_frame: 53_248.0,
        };
        rates[Domain::Server as usize] = Rates {
            allocs_per_sec: 900.0,
            bytes_per_sec: 20_480.0,
            allocs_per_frame: 3.0,
            bytes_per_frame: 1_024.0,
        };

        MemReport {
            rss: Some(67_108_864), // 64.0 MiB
            heap,
            rates,
            server_ecs: None,
            server_game: Some(GamelibHeapStats {
                live_bytes: 32_505_856, // 31.0 MiB
                peak_bytes: 41_943_040, // 40.0 MiB
                allocs: 210_344,
                ..Default::default()
            }),
            client_ecs: None,
            client_game: None,
            assets_bytes: 524_288,
            assets_count: 312,
            vram: Some(VramUsage {
                meshes: 67_108_864,   // 64.0 MiB
                textures: 33_554_432, // 32.0 MiB
                materials: 4_194_304, // 4.0 MiB
                targets: 8_388_608,   // 8.0 MiB
                scene: 1_048_576,     // 1.0 MiB
            }),
        }
    }

    #[test]
    fn memlist_renders_fixed_report() {
        let lines = memlist_lines(&fixed());
        let expected = [
            "memlist",
            "  process    rss 64.0 MiB",
            "  heap       32.0 MiB live · peak 40.0 MiB · 1 234 567 allocs",
            "    render          8.0 MiB · 2 711 allocs",
            "                    2.7k allocs/s · 1.0 MiB/s · per frame 45 allocs · 17.0 KiB",
            "    ui              256.0 KiB · 1 200 allocs",
            "                    600 allocs/s · 32.0 KiB/s · per frame 10 allocs · 546 B",
            "    client.engine   1.5 MiB · 812 340 allocs",
            "                    41.2k allocs/s · 3.1 MiB/s · per frame 687 allocs · 52.0 KiB",
            "    server.engine   1.0 MiB · 12 000 allocs",
            "                    900 allocs/s · 20.0 KiB/s · per tick 3 allocs · 1.0 KiB",
            "    assets          512.0 KiB · 40 allocs",
            "    other           256.0 KiB · 5 allocs",
            "  game dll   (own heaps)",
            "    server     31.0 MiB live · peak 40.0 MiB · 210 344 allocs",
            "    client     n/a",
            "  ecs worlds",
            "    server     n/a",
            "    client     n/a",
            "  assets     512.0 KiB in 312 assets",
            "  vram       109.0 MiB",
            "    meshes 64.0 MiB · textures 32.0 MiB · materials 4.0 MiB · targets 8.0 MiB · scene 1.0 MiB",
        ];
        assert_eq!(lines, expected);
        assert!(
            !lines.iter().any(|l| l.contains("audio")),
            "empty domain must be omitted"
        );
    }

    #[test]
    fn memlist_omits_vram_without_client() {
        let mut report = fixed();
        report.vram = None;
        let lines = memlist_lines(&report);
        assert!(!lines.iter().any(|l| l.starts_with("  vram")));
        assert_eq!(
            lines.last().unwrap(),
            "  assets     512.0 KiB in 312 assets"
        );
    }
}
