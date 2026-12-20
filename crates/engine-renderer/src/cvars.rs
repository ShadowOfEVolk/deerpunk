//! Renderer cvars (`r_*`, `video.cfg` / `RENDERINFO`).

use deerpunk_engine_common::cvar_def::RENDERINFO;

deerpunk_engine_common::cvar_def!(
    "r_light_bits",
    "0",
    "Quantized lighting steps for meshes (0=off, 1..12; N = 2^N-1 intervals per unit of linear intensity).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_light_quantize_rgb",
    "0",
    "Light quantization mode (0=brightness via Rec709 luma, 1=independent RGB channels).",
    RENDERINFO
);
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
    "r_ambient_min",
    "0.015",
    "Minimum ambient/baked radiance floor for lit diffuse (linear 0..0.05; 0 = original).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_vsync",
    "1",
    "Vertical sync (1=FIFO/vsync on, 0=uncapped when GPU supports Immediate).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_low_latency",
    "1",
    "Wait for a drawable before sampling input and request one queued frame (0 = throughput mode, 2 queued frames). Ignored during benchmarks.",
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
    "Collider wireframe (0=off; +1 world part under crosshair, +2 server \
     snapshot: player capsules + prop compounds near the local player's \
     authoritative position; 3=both). \
     Server geometry is listen-server only (no remote client data).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_phys_debug_dist",
    "2048",
    "r_phys_debug prop-collider draw distance in engine units.",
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
    "r_merge_bins",
    "0",
    "Merge touching same-face index ranges of one scene object into a single indirect draw (0/1). Runs on the bins that are VISIBLE for the frame: mesh bins at insert (same-face bins of one slot share their visibility, so the merge changes only the command count), MultiMesh3D groups on every mask change (a run of consecutive visible groups with the same material/shader/stream and touching ranges collapses; a hidden group splits the run, its geometry is never merged in). Off is byte-for-byte the unmerged layout.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_occlusion",
    "1",
    "HiZ occlusion after the depth prepass (0 = the prepass still writes depth, nothing is culled by occlusion; for A/B checks).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_gbuffer",
    "1",
    "Geometry prepass (0/1): the primary camera's depth prepass also renders world-space normals (with normal maps) and albedo into two G-buffer targets the screen-space passes read — AO uses the true normals, phase-2 SSIL will consume both. 0 = depth-only prepass (the A/B cost baseline; no G-buffer shader variants compile). Shaders without a DEERPUNK_GBUFFER variant keep depth-only behaviour either way.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_gbuffer_debug",
    "0",
    "G-buffer debug view in the tonemap slot (0=off, 1=normals, 2=albedo): shows the chosen target raw so the geometry prepass can be inspected. Falls back to the normal tonemap on frames without a geometry prepass.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ao",
    "0",
    "Screen-space ambient occlusion (0=off, 1=on, 2=debug view): Bevy's Visibility Bitmask AO between the depth prepass and the mesh pass of the primary camera. Mode 2 keeps the AO running and shows its denoised visibility in the tonemap slot as grayscale, white=unoccluded (r_gbuffer_debug wins while nonzero). Off by default; a gamedir opts in with internal://shaders/inc/ao.wgsl in its lit shaders.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ao_radius",
    "0.7285",
    "Ambient occlusion radius in world units (r_ao): the maximum sample distance; the object thickness scales with it.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_volumetric_lighting",
    "1",
    "Depth-aware light scattering and floating dust around local lights (0=off, 1=on).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ssil",
    "0",
    "Screen-space indirect lighting with visibility bitmask (0/1): one-bounce GI over the lit HDR frame (Therrien et al. 2023, ported from solis_3d) — 8 slices x 8 samples per pixel through a 32-sector visibility bitmask, added as indirect*albedo*intensity to the HDR before bloom and exposure. Never modulates direct light (AO stays with r_ao). Needs the geometry prepass with the G-buffer (r_gbuffer 1) of the primary camera.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ssil_intensity",
    "6",
    "Indirect strength multiplier (r_ssil): scales the composite's indirect*albedo term. Calibrated on the showcase Cornell box; solis_3d's 0.6 assumes Bevy's brighter light units.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ssil_thickness",
    "0.5",
    "Occluder thickness in world units (r_ssil): how far light passes behind a thin sample before it counts as blocked (solis_3d default 0.5).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ssil_scale",
    "1",
    "Indirect resolution scale (r_ssil): fraction of the scene size the trace dispatches at (clamped 0.25..1; 0.5 = half width and height, upsampled in the composite).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ssil_debug",
    "0",
    "SSIL debug view in the tonemap slot (0=off, 1=indirect radiance, 2=sector visibility mask, 3=ray distance): shows the trace's output raw so the GI sweep can be inspected. Falls back to the normal tonemap on frames without a trace.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ddgi",
    "0",
    "Dynamic diffuse global illumination (0/1): an axis-aligned DDGI probe grid in WORLD UNITS (Majercik et al. 2021-style irradiance + mean-distance octahedral cards) traced against the scene depth every frame and blended with temporal hysteresis. Replaces the sky-dome ambient term of shaders that include internal://shaders/inc/ddgi.wgsl (r_ssil then stays off). All geometry cvars below are world units — games at other scales retune them.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ddgi_autofit",
    "1",
    "Fit the DDGI grid to the loaded scene automatically (0/1, r_ddgi): every scene change re-derives the grid from the scene's world AABB — origin = aabb min minus half a r_ddgi_spacing margin, probe count per axis = ceil(extent / r_ddgi_spacing) clamped 1..32. A scene wider than 32 probes per axis at the cvar spacing widens the effective spacing to extent/31 instead of truncating the grid (probe density trades for coverage). r_ddgi_origin / r_ddgi_dims are ignored while this is on; with 0 they apply as-is (manual mode).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ddgi_spacing",
    "0.45",
    "Probe spacing in world units (r_ddgi). Grid min corner = r_ddgi_origin, probe count per axis = r_ddgi_dims; probe centers sit at origin + (i+0.5)*spacing. Applies from the next frame (no rebuild needed for spacing/origin). Under r_ddgi_autofit the spacing is the density the fit subdivides the scene with (widened past the 32-probe clamp as documented there).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ddgi_dims",
    "12 12 12",
    "Probe count per axis (r_ddgi): 'nx ny nz' world-space probe grid, clamped 1..32 per axis. Changing it rebuilds the probe atlases from the next frame. Ignored while r_ddgi_autofit is on (derived from the scene bounds).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ddgi_origin",
    "-2.7 -2.7 0.3",
    "Grid min corner in world units (r_ddgi): 'x y z' — the first probe center sits half a spacing inside. Ignored while r_ddgi_autofit is on (derived from the scene bounds).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ddgi_rays",
    "6",
    "Trace rays per card texel (r_ddgi, clamped 1..8): each of the 64 inner card texels marches this many random rays against the scene depth per frame.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ddgi_hysteresis",
    "0.85",
    "Temporal blend factor (r_ddgi): 0 = replace every frame, 0.85 (default) = the classic DDGI convergence smoothness, 0.99 = maximum smoothing (slow to follow moving lights).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_ddgi_intensity",
    "1.0",
    "Indirect strength multiplier (r_ddgi): scales the traced irradiance before blending.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_render_scale",
    "1",
    "Render resolution as a fraction of the native size (clamped 0.25..1; 0.5 = half width and height). Scales the scene, post-processing, HUD, UI and captures without resizing the window. Applies from the next frame.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_shadows",
    "0",
    "Sun shadow map (0/1). Cascaded ortho maps fitted around the primary camera; off by default so existing gamedirs render unchanged. Static, skinned and terrain families cast.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_shadow_size",
    "1024",
    "Sun shadow map resolution per cascade (clamped to 256..8192; applied when the map is (re)created).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_shadow_cascades",
    "3",
    "Number of sun shadow cascades (1..4): nested ortho maps around the camera, radii geometric between r_shadow_near and r_shadow_range.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_shadow_near",
    "15",
    "Radius (world units) of the innermost sun shadow cascade — the highest-detail ring around the camera.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_shadow_range",
    "180",
    "Radius (world units) of the outermost sun shadow cascade; nothing shadows beyond it. World-unit scale lives in these cvars — content at other scales resizes the shadowed volume here.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_shadow_softness",
    "0.53",
    "Sun angular diameter in degrees for PCSS penumbra width (0.53 = the real sun; larger = softer shadows).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_shadow_schedule",
    "1",
    "Per-cascade sun shadow update scheduling (0/1). 1 = a cascade re-renders only when its sun frame, camera frame or casters changed, with staggered refresh intervals (near cascade every frame, farther ones every 2/4/8 frames) as a safety net; changed sun, camera or casters still force a same-frame update. 0 = every cascade every frame.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_shadow_debug",
    "0",
    "Sun cascade debug view in the tonemap slot (0=off, 1..4=cascade): shows that cascade's sun shadow depth layer raw — casters bright, never-drawn texels black — so the caster map can be inspected. Falls back to the normal tonemap on frames without a sun shadow pass.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_show_light_sources",
    "0",
    "Screen-facing billboard at every scene point light (0=off, 1=on): bright fill in the light's color (warm yellow when the color is empty) with a dark ring, drawn after tone mapping without depth test so sources behind walls are visible.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_transparent_sort",
    "cpu",
    "Transparent stream sort: cpu = CPU depth sort of the scene mirror, gpu = compute bitonic sort (back-to-front per group either way).",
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
    "Exposure for tonemap. <0 = auto-exposure (eye adaptation), otherwise fixed multiplier. 1 = GoldSrc-style.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_exposure_compensation",
    "0",
    "Auto-exposure exposure compensation in EV (r_exposure < 0 only). 0 = 18% grey maps to exposure 1.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_tonemap",
    "-1",
    "Tonemap mode: -1=passthrough (GoldSrc-style raw), 0=ACES, 1=Reinhard, 2=Hable.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_bloom",
    "1",
    "Enable progressive HDR bloom, composited in the tonemap pass (0/1).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_bloom_threshold",
    "1.0",
    "Bloom soft-knee threshold in post-exposure luminance (1.0 = white before tonemap).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_bloom_intensity",
    "0.05",
    "Fraction of the extracted bloom light scattered into its neighbourhood.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_bloom_knee",
    "0.5",
    "Soft-knee half-width as a fraction of r_bloom_threshold (0 = hard knee).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_bloom_mips",
    "6",
    "Bloom mip chain levels (1..8); each level halves, minimum 8x8 texels.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_bloom_downscale",
    "2",
    "Bloom mip 0 scale divisor relative to the scene target (2 = half res).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_bloom_clamp",
    "16",
    "Firefly clamp: max post-exposure tap luminance fed into the bloom chain.",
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
