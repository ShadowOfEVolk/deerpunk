//! Renderer cvars (`r_*`, `video.cfg` / `RENDERINFO`).

use deerpunk_engine_common::cvar_def::RENDERINFO;

deerpunk_engine_common::cvar_def!(
    "r_showfps",
    "0",
    "Alias of cl_showfps (legacy).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_speeds",
    "0",
    "Render HUD (0=off, 1=GPU+draw stats, 2=+render graph+CPU encode, 3=+extract/cull detail, 4=+shader diag).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_showalloc",
    "0",
    "Nuklear mesh GPU pool bars (0=off, 1=all allocators, N>1=only allocator id N-1).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_vram_budget_mb",
    "1024",
    "Total video memory assumed for the r_speeds VRAM bar, in MB.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_fullbright",
    "0",
    "Skip mesh lighting (1=albedo only).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_vsync",
    "1",
    "Vertical sync (1=FIFO/vsync on, 0=uncapped when GPU supports Immediate).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_benchmark",
    "0",
    "Benchmark: every frame renders offscreen and the swapchain is presented at most every 250 ms, so fps counters show the uncapped rate (macOS paces nextDrawable at the display refresh even with r_vsync 0).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_loggpu",
    "0",
    "Log GPU resource uploads (0=off, 1=when uploads occur, 2=every frame).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_logbindgroups",
    "0",
    "Log each mesh-pass set_bind_group (0=off, 1=on). repeat = same slot+key as earlier in the pass.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_log_uploads",
    "0",
    "Log GPU resource uploads: mesh, material SSBO, shader compile, textures (0=off, 1=on).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_phys_debug",
    "0",
    "Wireframe world collider part under crosshair (0=off, 1=on).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_drawworld",
    "1",
    "Draw world meshes (0=skip scene mesh extract, UI and sky stay).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_drawsky",
    "1",
    "Draw the sky pass (0=clear HDR only, world stays).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_drawclouds",
    "1",
    "Draw the cloud pass (0=sky only).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_drawtransparent",
    "1",
    "Draw mesh_transparent queue (0=skip alpha-blended meshes).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_drawui",
    "1",
    "Run and draw RmlUi (0=skip layout and the UI pass).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_drawentities",
    "0",
    "Draw client entities (0=off, 1=bbox, 2=eye lines, 3=both, 4=mesh AABB).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_exposure",
    "1",
    "Exposure for tonemap. -1 = auto-exposure, otherwise fixed multiplier. 1 = GoldSrc-style.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_tonemap",
    "-1",
    "Tonemap mode: -1=passthrough (GoldSrc-style raw), 0=ACES, 1=Reinhard, 2=Hable.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!("r_bloom", "1", "Enable HDR bloom postfx (0/1).", RENDERINFO);
deerpunk_engine_common::cvar_def!(
    "r_bloom_threshold",
    "0.7",
    "Bloom luminance threshold.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!("r_bloom_intensity", "1", "Bloom add intensity.", RENDERINFO);
deerpunk_engine_common::cvar_def!(
    "r_bloom_downscale",
    "2",
    "Bloom buffer scale divisor (2=half res, 4=quarter — faster, softer).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_grain",
    "1",
    "Enable film grain postfx (0/1).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_grain_strength",
    "0.025",
    "Film grain strength.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_frustum_cull",
    "1",
    "Cull mesh draws outside the camera frustum (0=off)",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_cull_cell_size",
    "32",
    "Spatial grid cell size for frustum broad-phase (legacy; octree ignores, kept for compat)",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_occlusion_cull",
    "0",
    "GPU occlusion cull mesh draws (AABB queries, 1 frame latency; 0=off)",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_mesh_batch",
    "1",
    "Static mesh bind-state batching (same shader/textures, per-draw uniforms; 0=one draw_indexed per object)",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_mesh_batch_mdi",
    "1",
    "Batch groups use multi_draw_indexed_indirect (@builtin(instance_index) + mesh_mu_slot; ohmyblock inc/mesh_uniform_slot.wgsl)",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_grain_downscale",
    "3",
    "Film grain noise tile scale.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_cloud_speed",
    "0.04",
    "Procedural cloud wind speed (shader time scale).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_cloud_mode",
    "0",
    "Cloud pass: 0=soft volumetric blend, 1=cheap Bayer dither (no soft alpha).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_cloud_scale",
    "1",
    "Cloud pattern scale (>1 = larger clouds + world tile quantize for low res).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_godrays",
    "1",
    "Screen-space sun shafts in tonemap pass (0/1).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_godray_intensity",
    "0.58",
    "God ray brightness multiplier.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_godray_decay",
    "0.94",
    "Per-sample decay along sun direction (0.5–0.99).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_godray_density",
    "0.92",
    "Sample step scale toward sun (higher = longer rays).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_aa",
    "1",
    "Screen-space FXAA in tonemap pass (0/1).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_sky_turbidity",
    "3.0",
    "Hosek-Wilkie atmosphere turbidity 1..10 (higher = hazier).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_sky_albedo",
    "0.25",
    "Hosek-Wilkie ground albedo 0..1 (single value applied to RGB).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_sky_debug",
    "0",
    "Log Hosek SkyEnvironment each scene extract (1=on).",
    RENDERINFO
);
