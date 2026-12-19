//! Client HUD / audio cvars plus client-owned `r_*` knobs (renderer-internal
//! `r_*` cvars live in `deerpunk-engine-renderer`).

use deerpunk_engine_common::cvar_def::{ARCHIVE, RENDERINFO};

deerpunk_engine_common::cvar_def!(
    "r_particles_max",
    "1048576",
    "Particle pool capacity in particles (client sim; applied by recreating the pool).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "cl_xf_audit",
    "0",
    "Debug: every frame recompute all world poses (full walk) and log rows whose \
     stored WorldTransformComponent differs (1=on).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "cl_xf_fullwalk",
    "0",
    "Debug: world transform sync walks every table every frame (pre-change \
     full walk) instead of Flecs change detection (1=on).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "ui_log_widgets",
    "0",
    "Log UI widget load/unload/clear/show/hide (0=off, 1=on)."
);
deerpunk_engine_common::cvar_def!(
    "cl_showfps",
    "0",
    "Show current FPS (250 ms samples) and rolling 10 s max, average and min (0=off, 1=on).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "cl_showpos",
    "0",
    "Infobox pos/angles: 0=off, 1=pos+ang+view, 2=+speed, 3=+vel xyz+(speed).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "net_show",
    "0",
    "Infobox net: 0=off, 1=role+rtt+B/s, 2=+loss+players.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "phys_speeds",
    "0",
    "Infobox physics block: awake/total bodies, Rapier step timings, fastest \
     awake dynamic bodies (1=on). Source: server sim thread snapshot.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "cl_render_thread",
    "0",
    "Async render pipeline: 0=sync submit/present on main, 1=encode on main + async submit/present (`deerpunk-submit`). Values >1 treated as 1.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!("s_volume", "1", "Master audio volume (0..1).", ARCHIVE);
deerpunk_engine_common::cvar_def!("s_debug", "0", "Audio debug output (1=on).");
deerpunk_engine_common::cvar_def!(
    "r_lightgrid",
    "1",
    "Use the Light Grid for baked spatial lighting (client): 0=off, 1=on. Consumers fall back to their own sampler when the grid has no data.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_lightgrid_chunk_size",
    "64",
    "Light grid chunk edge in world units (changing it clears the grid).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_lightgrid_probe_spacing",
    "8",
    "Light grid probe spacing in world units; probes_per_axis is chunk_size/spacing (changing it clears the grid).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_lightgrid_quantize",
    "0",
    "Light grid probe storage: 0=exact f32 (lossless), 1=bf16 (changing it clears the grid).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_lightgridspeeds",
    "0",
    "Infobox light grid block: chunk/layer/probe counts and exact vs quantized bytes (1=on).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_lightgridinfo",
    "0",
    "Infobox light grid block also shows the chunk and slots under the active camera (1=on).",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_lightgridshow",
    "0",
    "Draw stored light grid probes as debug boxes through the active camera's frustum: 0=off, 1=probe boxes colored by stored (live-slot) RGB. Uniform octree regions collapse to one region box; near-black probes keep a dark grey outline.",
    RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "in_joystick",
    "1",
    "Native game controller input: 0=off (pad ignored), 1=on. The first connected pad is active; buttons bind as joy_a…joy_rt, sticks via bindaxis.",
    ARCHIVE
);
