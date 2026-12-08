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
    "cl_showfps",
    "0",
    "Show FPS in the client infobox (0=off, 1=on).",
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
deerpunk_engine_common::cvar_def!(
    "s_volume",
    "1",
    "Master audio volume (FMOD bus:/ volume, 0..1).",
    ARCHIVE
);
deerpunk_engine_common::cvar_def!("s_debug", "0", "Audio debug output (1=on).");
