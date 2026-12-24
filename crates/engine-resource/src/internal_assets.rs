//! Read-only assets embedded in the engine binary (`internal://…` URIs).

const FILES: &[(&str, &str)] = &[
    (
        "shaders/inc/dither.wgsl",
        include_str!("../assets/internal/shaders/inc/dither.wgsl"),
    ),
    (
        "shaders/inc/mesh_uniform_slot.wgsl",
        include_str!("../assets/internal/shaders/inc/mesh_uniform_slot.wgsl"),
    ),
    (
        "shaders/inc/material_data.wgsl",
        include_str!("../assets/internal/shaders/inc/material_data.wgsl"),
    ),
    (
        "shaders/inc/texture_set.wgsl",
        include_str!("../assets/internal/shaders/inc/texture_set.wgsl"),
    ),
    (
        "shaders/inc/shadow.wgsl",
        include_str!("../assets/internal/shaders/inc/shadow.wgsl"),
    ),
    (
        "shaders/inc/ao.wgsl",
        include_str!("../assets/internal/shaders/inc/ao.wgsl"),
    ),
    (
        "shaders/inc/clustered_lights.wgsl",
        include_str!("../assets/internal/shaders/inc/clustered_lights.wgsl"),
    ),
    (
        "shaders/inc/spot_lights.wgsl",
        include_str!("../assets/internal/shaders/inc/spot_lights.wgsl"),
    ),
    (
        "shaders/inc/ddgi.wgsl",
        include_str!("../assets/internal/shaders/inc/ddgi.wgsl"),
    ),
    (
        "shaders/inc/lightgrid.wgsl",
        include_str!("../assets/internal/shaders/inc/lightgrid.wgsl"),
    ),
    (
        "shaders/inc/gbuffer.wgsl",
        include_str!("../assets/internal/shaders/inc/gbuffer.wgsl"),
    ),
    (
        "shaders/inc/dbuffer.wgsl",
        include_str!("../assets/internal/shaders/inc/dbuffer.wgsl"),
    ),
    (
        "shaders/inc/color_space.wgsl",
        include_str!("../assets/internal/shaders/inc/color_space.wgsl"),
    ),
    (
        "shaders/inc/mesh_vertex.wgsl",
        include_str!("../assets/internal/shaders/inc/mesh_vertex.wgsl"),
    ),
    (
        "shaders/inc/mesh_clip.wgsl",
        include_str!("../assets/internal/shaders/inc/mesh_clip.wgsl"),
    ),
    (
        "shaders/ui.wgsl",
        include_str!("../assets/internal/shaders/ui.wgsl"),
    ),
    (
        "shaders/sprite3d.wgsl",
        include_str!("../assets/internal/shaders/sprite3d.wgsl"),
    ),
    (
        "shaders/sprite3d_linear.wgsl",
        include_str!("../assets/internal/shaders/sprite3d_linear.wgsl"),
    ),
    (
        "shaders/sprite3d_nodepth.wgsl",
        include_str!("../assets/internal/shaders/sprite3d_nodepth.wgsl"),
    ),
    (
        "shaders/sprite3d_additive.wgsl",
        include_str!("../assets/internal/shaders/sprite3d_additive.wgsl"),
    ),
    (
        "shaders/sprite3d_additive_nodepth.wgsl",
        include_str!("../assets/internal/shaders/sprite3d_additive_nodepth.wgsl"),
    ),
    (
        "shaders/inc/sprite3d_body.wgsl",
        include_str!("../assets/internal/shaders/inc/sprite3d_body.wgsl"),
    ),
];

/// Normalize `internal://` path: forward slashes, no leading `/`.
pub fn normalize_internal_path(path: &str) -> String {
    path.trim().trim_start_matches('/').replace('\\', "/")
}

/// Lookup embedded file by path (without `internal://` prefix).
pub fn internal_asset(path: &str) -> Option<&'static str> {
    let key = normalize_internal_path(path);
    FILES
        .iter()
        .find(|(k, _)| *k == key.as_str())
        .map(|(_, text)| *text)
}

/// All registered internal paths (for tooling / tests).
pub fn internal_asset_paths() -> impl Iterator<Item = &'static str> {
    FILES.iter().map(|(k, _)| *k)
}

#[cfg(test)]
mod tests {
    use super::{internal_asset, internal_asset_paths, normalize_internal_path};

    #[test]
    fn dither_embedded() {
        let s = internal_asset("shaders/inc/dither.wgsl").expect("dither");
        assert!(s.contains("dither_threshold"));
    }

    #[test]
    fn clustered_lights_embedded() {
        let s = internal_asset("shaders/inc/clustered_lights.wgsl").expect("clustered lights");
        // The accessors and bindings the mesh shaders include it for.
        assert!(s.contains("fn cluster_of"));
        assert!(s.contains("fn clustered_light_count"));
        assert!(s.contains("fn clustered_light"));
        assert!(s.contains("@group(2) @binding(5)"));
        assert!(s.contains("@group(2) @binding(8)"));
    }

    #[test]
    fn paths_listed() {
        let paths: Vec<_> = internal_asset_paths().collect();
        assert!(paths.contains(&"shaders/inc/dither.wgsl"));
    }

    #[test]
    fn normalize_strips_slashes() {
        assert_eq!(
            normalize_internal_path("/shaders/inc/dither.wgsl"),
            "shaders/inc/dither.wgsl"
        );
    }
}
