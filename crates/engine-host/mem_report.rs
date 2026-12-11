//! Console `memreport` — one log dump of renderer + host memory occupancy
//! for leak diagnostics across scene loads / map changes.
//!
//! GPU buckets come from [`Renderer::vram_usage`] (`r_speeds` uses the same
//! numbers); the occupancy lines report live vs allocated (released,
//! awaiting reuse) resources so a scene-switch leak shows up as a rising
//! live count while pools stay bounded.

use std::collections::HashMap;
use std::sync::Arc;

use deerpunk_engine_common::mem::{self, Domain, HeapSnapshot, MemProfReport, Rates, Usage};
use deerpunk_engine_common::world::WorldMemory;
use deerpunk_engine_renderer::material_store::MaterialStore;
use deerpunk_engine_renderer::texture_pool::slot_index;
use deerpunk_engine_renderer::{Renderer, VramUsage};
use serde_json::Value;

use crate::cmd::{CmdSystem, CommandRegistration};
use crate::inspector::ServerInspectShare;

/// Rows of the per-texture table logged by `memreport`.
const TEXTURE_TOP_ROWS: usize = 25;

/// Frames of a sampled call site shown per `memprof` entry.
const SITE_FRAMES: usize = 16;

/// Largest live blocks a `memtop` report lists by default.
const MEMTOP_DEFAULT_TOP: usize = 20;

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
    Domain::LightGrid,
    Domain::Other,
];

pub fn register_commands(cmd: &mut CmdSystem, share: Arc<ServerInspectShare>) {
    cmd.register(CommandRegistration::new("memlist").execute(move |ctx| {
        let report = gather_report(ctx.cmd, &share);
        for line in memlist_lines(&report) {
            log::info!("[memlist] {line}");
        }
    }));
    cmd.register(CommandRegistration::new("memprof").execute(|ctx| {
        match ctx.args.first().copied() {
            Some("on") => {
                let every = ctx
                    .args
                    .get(1)
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(mem::MEMPROF_DEFAULT_EVERY);
                mem::memprof_start(every);
                log::info!(
                    "[memprof] sampling on: 1 in every {} allocations, tables reset",
                    mem::memprof_every()
                );
            }
            Some("off") => {
                mem::memprof_stop();
                log::info!("[memprof] sampling off");
            }
            Some("reset") => {
                mem::memprof_reset();
                log::info!("[memprof] tables reset");
            }
            Some("top") => print_memprof(
                ctx.args
                    .get(1)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(mem::MEMPROF_DEFAULT_TOP),
            ),
            Some(n) => match n.parse::<usize>() {
                Ok(top) => print_memprof(top),
                Err(_) => log::warn!("[memprof] usage: memprof on [N] | off | reset | [top] [N]"),
            },
            None => print_memprof(mem::MEMPROF_DEFAULT_TOP),
        }
    }));
    cmd.register(CommandRegistration::new("memtop").execute(|ctx| {
        let top = ctx
            .args
            .first()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(MEMTOP_DEFAULT_TOP);
        print_memtop(top);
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
    /// Last closed window's gamelib rates, same window as `rates`.
    game_rates: [Rates; Domain::COUNT],
    /// Sim-thread snapshot; `None` until the first one arrives.
    server_ecs: Option<WorldMemory>,
    /// Main-thread read (`None` without a client engine).
    client_ecs: Option<WorldMemory>,
    assets_bytes: u64,
    assets_count: u64,
    vram: Option<VramUsage>,
}

/// Gather the `memlist` inputs. Server ECS numbers come from the last
/// published sim-thread snapshot (they cannot be read from here); client
/// numbers, the game-dll counters and VRAM are read directly on this, the
/// main, thread.
///
/// The sim-thread `mem` share still carries a `game` slot, but `memlist` no
/// longer reads it: the host's own snapshot counts gamelib allocations
/// (`HeapSnapshot::game`), so both sides come from one source.
fn gather_report(cmd: &CmdSystem, share: &ServerInspectShare) -> MemReport {
    let server_ecs = parse_share(share.mem_snapshot());
    let (assets_bytes, assets_count) = cmd.resources().map_or((0, 0), |r| r.memory_usage());
    let (client_ecs, vram) = match cmd.client_engine_mut() {
        Some(client) => (
            Some(client.world.memory_usage()),
            Some(client.renderer().vram_usage()),
        ),
        None => (None, None),
    };
    MemReport {
        rss: mem::process_rss(),
        heap: mem::snapshot(),
        rates: mem::rates(),
        game_rates: mem::game_rates(),
        server_ecs,
        client_ecs,
        assets_bytes,
        assets_count,
        vram,
    }
}

/// Decode the sim-thread `mem` snapshot into the server ECS numbers; `None`
/// when the snapshot is missing or the field is `null`.
fn parse_share(snapshot: Option<(u64, Arc<Value>)>) -> Option<WorldMemory> {
    let (_, value) = snapshot?;
    value.get("ecs").and_then(|e| {
        Some(WorldMemory {
            bytes: e.get("bytes")?.as_u64()?,
            entities: e.get("entities")?.as_u64()?,
            components: e.get("components")?.as_u64()?,
        })
    })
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
            lines.push(rates_line(domain, rates));
        }
    }

    lines.push("  game dll   (host allocator)".to_string());
    // Gamelib allocations are counted by the host, not the DLL export: the
    // server DLL runs on the sim thread (`Domain::Server`), the client DLL on
    // whatever other domain its thread was labelled with.
    lines.push(game_line(
        "server",
        &report.heap.game[Domain::Server as usize],
    ));
    let server_game_rates = report.game_rates[Domain::Server as usize];
    if server_game_rates.allocs_per_sec != 0.0 {
        lines.push(rates_line(Domain::Server, server_game_rates));
    }
    let client_game = Domain::ALL
        .iter()
        .filter(|d| **d != Domain::Server)
        .fold(Usage::default(), |acc, d| {
            add_usage(acc, report.heap.game[*d as usize])
        });
    lines.push(game_line("client", &client_game));
    let client_game_rates = Domain::ALL
        .iter()
        .filter(|d| **d != Domain::Server)
        .fold(Rates::default(), |acc, d| {
            add_rates(acc, report.game_rates[*d as usize])
        });
    if client_game_rates.allocs_per_sec != 0.0 {
        lines.push(rates_line(Domain::Client, client_game_rates));
    }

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

// ── memprof ──────────────────────────────────────────────────

/// Log a `memprof` report: the gather clones the per-site table, formatting
/// happens outside the profiler's lock.
fn print_memprof(top: usize) {
    let report = mem::memprof_report(top);
    for line in memprof_lines(&report) {
        log::info!("[memprof] {line}");
    }
}

/// Render the `memprof` report: an estimated *allocated* table (samples ×
/// period) and a *live* table (sampled blocks still allocated), each site
/// showing its top [`SITE_FRAMES`] frames.
fn memprof_lines(report: &MemProfReport) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(format!(
        "memprof {} · 1 in {} allocs · {} sites",
        if report.sampling { "on" } else { "off" },
        report.every.max(1),
        thousands(report.sites as u64)
    ));
    lines.push("allocated (est. = samples × period):".to_string());
    push_site_lines(&mut lines, &report.allocated, |s| {
        format!(
            "{} · {} allocs · {}",
            fmt_iec(s.bytes),
            thousands(s.allocs),
            site_label(s)
        )
    });
    lines.push("live (sampled blocks still allocated):".to_string());
    push_site_lines(&mut lines, &report.live, |s| {
        format!("{} · {}", fmt_iec(s.live_bytes), site_label(s))
    });
    lines
}

/// Append a site table: a header line and the site's top [`SITE_FRAMES`]
/// frames, or `(none)` when the table is empty.
fn push_site_lines(
    lines: &mut Vec<String>,
    sites: &[mem::SiteReport],
    header: impl Fn(&mem::SiteReport) -> String,
) {
    if sites.is_empty() {
        lines.push("  (none)".to_string());
        return;
    }
    for site in sites {
        lines.push(format!("  {}", header(site)));
        for frame in site.frames.lines().take(SITE_FRAMES) {
            lines.push(format!("    {frame}"));
        }
    }
}

// ── memtop ───────────────────────────────────────────────────

/// Log the largest live blocks from the always-on table (see
/// [`mem::top_blocks`]); independent of `memprof` sampling.
fn print_memtop(n: usize) {
    let blocks = mem::top_blocks();
    let heap = mem::snapshot();
    for line in memtop_lines(&blocks, &heap, n) {
        log::info!("[memtop] {line}");
    }
}

/// Render the `memtop` report: the `n` largest live blocks, each with its
/// domain label, game flag, alignment, allocation number and its share of the
/// owning heap's live bytes.
fn memtop_lines(blocks: &[mem::TopBlock], heap: &HeapSnapshot, n: usize) -> Vec<String> {
    let shown = n.min(blocks.len());
    let shown_bytes: u64 = blocks[..shown].iter().map(|b| b.size).sum();
    let mut lines = Vec::new();
    lines.push(format!(
        "memtop · {} of {} tracked · {} · heap {} live",
        shown,
        blocks.len(),
        fmt_iec(shown_bytes),
        fmt_iec(heap.total.live_bytes)
    ));
    if shown == 0 {
        lines.push("  (none tracked)".to_string());
        return lines;
    }
    for block in &blocks[..shown] {
        let domain_live = if block.game {
            heap.game[block.domain as usize].live_bytes
        } else {
            heap.domains[block.domain as usize].live_bytes
        };
        let share = if domain_live == 0 {
            0.0
        } else {
            100.0 * block.size as f64 / domain_live as f64
        };
        let label = heap_label(block.domain, block.game);
        lines.push(format!(
            "  {:>10}  {:<13}  align {:<4}  seq {:<7}  game {:<3}  {share:>5.1}% of {label}",
            fmt_iec(block.size),
            label,
            block.align,
            block.seq,
            if block.game { "yes" } else { "no" },
        ));
    }
    lines
}

/// One "game dll" line from the host's aggregate game counters.
fn game_line(label: &str, usage: &Usage) -> String {
    format!(
        "    {label:<6}     {} live · peak {} · {} allocs",
        fmt_iec(usage.live_bytes),
        fmt_iec(usage.peak_bytes),
        thousands(usage.allocs)
    )
}

/// One rates line, shared by the engine domains and the game-dll section:
/// `allocs/s · bytes/s · per frame|tick allocs · bytes`.
fn rates_line(domain: Domain, rates: Rates) -> String {
    let frame = if domain == Domain::Server {
        "per tick"
    } else {
        "per frame"
    };
    format!(
        "{RATES_INDENT}{} allocs/s · {}/s · {frame} {} allocs · {}",
        fmt_rate(rates.allocs_per_sec),
        fmt_iec(rates.bytes_per_sec as u64),
        thousands(rates.allocs_per_frame as u64),
        fmt_iec(rates.bytes_per_frame as u64)
    )
}

/// Saturating sum of two counter snapshots (guards against a wrapped counter
/// overflowing the fold).
fn add_usage(a: Usage, b: Usage) -> Usage {
    Usage {
        live_bytes: a.live_bytes.saturating_add(b.live_bytes),
        peak_bytes: a.peak_bytes.saturating_add(b.peak_bytes),
        allocs: a.allocs.saturating_add(b.allocs),
        total_allocs: a.total_allocs.saturating_add(b.total_allocs),
        total_bytes: a.total_bytes.saturating_add(b.total_bytes),
    }
}

/// Sum of two rate snapshots; rates are linear in the window deltas, so adding
/// per-domain rates aggregates them.
fn add_rates(a: Rates, b: Rates) -> Rates {
    Rates {
        allocs_per_sec: a.allocs_per_sec + b.allocs_per_sec,
        bytes_per_sec: a.bytes_per_sec + b.bytes_per_sec,
        allocs_per_frame: a.allocs_per_frame + b.allocs_per_frame,
        bytes_per_frame: a.bytes_per_frame + b.bytes_per_frame,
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
        Domain::LightGrid => "lightgrid",
    }
}

/// Heap label for a tracked block / profiler site: a gamelib allocation keeps
/// the `.game` suffix so it names the game heap, not the engine heap sharing
/// that domain.
fn heap_label(domain: Domain, game: bool) -> &'static str {
    match (domain, game) {
        (Domain::Client, true) => "client.game",
        (Domain::Server, true) => "server.game",
        _ => domain_label(domain),
    }
}

/// `memprof` site label: a gamelib sample keeps the `.game` suffix so the site
/// names the game heap, not the engine heap sharing that domain.
fn site_label(site: &mem::SiteReport) -> &'static str {
    heap_label(site.domain, site.game)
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
        // Gamelib allocations counted by the host: the server on the sim
        // thread, the client spread over the main-thread domains.
        heap.game[Domain::Server as usize] = Usage {
            live_bytes: 32_505_856, // 31.0 MiB
            peak_bytes: 41_943_040, // 40.0 MiB
            allocs: 210_344,
            ..Default::default()
        };
        heap.game[Domain::Client as usize] = Usage {
            live_bytes: 4_194_304, // 4.0 MiB
            peak_bytes: 8_388_608, // 8.0 MiB
            allocs: 12_345,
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

        let mut game_rates = [Rates::default(); Domain::COUNT];
        game_rates[Domain::Client as usize] = Rates {
            allocs_per_sec: 12_345.0,
            bytes_per_sec: 4_194_304.0,
            allocs_per_frame: 206.0,
            bytes_per_frame: 69_632.0,
        };
        game_rates[Domain::Server as usize] = Rates {
            allocs_per_sec: 210.0,
            bytes_per_sec: 1_048_576.0,
            allocs_per_frame: 7.0,
            bytes_per_frame: 32_768.0,
        };

        MemReport {
            rss: Some(67_108_864), // 64.0 MiB
            heap,
            rates,
            game_rates,
            server_ecs: None,
            client_ecs: None,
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
            "  game dll   (host allocator)",
            "    server     31.0 MiB live · peak 40.0 MiB · 210 344 allocs",
            "                    210 allocs/s · 1.0 MiB/s · per tick 7 allocs · 32.0 KiB",
            "    client     4.0 MiB live · peak 8.0 MiB · 12 345 allocs",
            "                    12.3k allocs/s · 4.0 MiB/s · per frame 206 allocs · 68.0 KiB",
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

    /// Fixed profiler report: three sites, one with five frames (only the top
    /// `SITE_FRAMES` print), one game-dll site, and one with no live bytes.
    fn fixed_prof() -> MemProfReport {
        let site =
            |frames: &str, domain: Domain, game: bool, allocs: u64, bytes: u64, live_bytes: u64| {
                mem::SiteReport {
                    frames: frames.to_string(),
                    domain,
                    game,
                    allocs,
                    bytes,
                    live_bytes,
                }
            };
        MemProfReport {
            sampling: true,
            every: 32,
            sites: 3,
            allocated: vec![
                site(
                    "a::b (f.rs:1:1)\nc::d (g.rs:2:2)\ne::f\ng::h\ni::j",
                    Domain::Client,
                    false,
                    1_280,
                    4_096,
                    2_048,
                ),
                site("x::y", Domain::Server, false, 32, 512, 0),
                site(
                    "sdk_common::heap::dispatch_alloc\ndeerpunk_game::player::tick",
                    Domain::Client,
                    true,
                    64,
                    1_024,
                    0,
                ),
            ],
            live: vec![site(
                "a::b (f.rs:1:1)\nc::d (g.rs:2:2)\ne::f\ng::h\ni::j",
                Domain::Client,
                false,
                1_280,
                4_096,
                2_048,
            )],
        }
    }

    #[test]
    fn memprof_renders_fixed_report() {
        let lines = memprof_lines(&fixed_prof());
        let expected = [
            "memprof on · 1 in 32 allocs · 3 sites",
            "allocated (est. = samples × period):",
            "  4.0 KiB · 1 280 allocs · client.engine",
            "    a::b (f.rs:1:1)",
            "    c::d (g.rs:2:2)",
            "    e::f",
            "    g::h",
            "    i::j",
            "  512 B · 32 allocs · server.engine",
            "    x::y",
            "  1.0 KiB · 64 allocs · client.game",
            "    sdk_common::heap::dispatch_alloc",
            "    deerpunk_game::player::tick",
            "live (sampled blocks still allocated):",
            "  2.0 KiB · client.engine",
            "    a::b (f.rs:1:1)",
            "    c::d (g.rs:2:2)",
            "    e::f",
            "    g::h",
            "    i::j",
        ];
        assert_eq!(lines, expected);
    }

    /// Fixed top-block list: blocks span two engine domains and the server game
    /// heap, so the header sum, the per-domain share and the `.game` label are
    /// all exercised. `N` caps the rows; an empty table says so.
    #[test]
    fn memtop_renders_fixed_report() {
        let mut heap = HeapSnapshot::default();
        heap.total.live_bytes = 1 << 30; // 1.0 GiB
        heap.domains[Domain::Client as usize].live_bytes = 1 << 29; // 512.0 MiB
        heap.domains[Domain::Server as usize].live_bytes = 1 << 28; // 256.0 MiB
        heap.game[Domain::Server as usize].live_bytes = 1 << 27; // 128.0 MiB
        let block = |ptr, size, align, domain, game, seq| mem::TopBlock {
            ptr,
            size,
            align,
            domain,
            game,
            seq,
        };
        let blocks = vec![
            block(0x1000, 1 << 28, 16, Domain::Client, false, 5),
            block(0x2000, 1 << 27, 64, Domain::Server, true, 9),
            block(0x3000, 1 << 26, 16, Domain::Server, false, 11),
        ];
        let lines = memtop_lines(&blocks, &heap, 20);
        let expected = [
            "memtop · 3 of 3 tracked · 448.0 MiB · heap 1.0 GiB live",
            "   256.0 MiB  client.engine  align 16    seq 5        game no    50.0% of client.engine",
            "   128.0 MiB  server.game    align 64    seq 9        game yes  100.0% of server.game",
            "    64.0 MiB  server.engine  align 16    seq 11       game no    25.0% of server.engine",
        ];
        assert_eq!(lines, expected);

        assert_eq!(memtop_lines(&blocks, &heap, 1).len(), 2);
        assert_eq!(
            memtop_lines(&[], &heap, 20),
            [
                "memtop · 0 of 0 tracked · 0 B · heap 1.0 GiB live",
                "  (none tracked)"
            ]
        );
    }
}
