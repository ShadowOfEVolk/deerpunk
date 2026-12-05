//! Console `memreport` — one log dump of renderer + host memory occupancy
//! for leak diagnostics across scene loads / map changes.
//!
//! GPU buckets come from [`Renderer::vram_usage`] (`r_speeds` uses the same
//! numbers); the occupancy lines report live vs allocated (released,
//! awaiting reuse) resources so a scene-switch leak shows up as a rising
//! live count while pools stay bounded.

use crate::cmd::{CmdSystem, CommandRegistration};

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

        let role_names = ["albedo", "normal", "orm", "emissive"];
        for (name, (allocated, live, released, classes)) in role_names
            .into_iter()
            .zip(client.renderer().texture_pool_layers())
        {
            log::info!(
                "[memreport] tex {name}: {live} live, {allocated} allocated, {released} released layers, {classes} classes"
            );
        }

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
