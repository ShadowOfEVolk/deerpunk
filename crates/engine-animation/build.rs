use std::path::Path;

fn collect_cc_sources(root: &Path, dir: &Path, sources: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(root.join(dir)).unwrap_or_else(|e| {
        panic!(
            "failed to read vendored ozz dir {}: {e}",
            root.join(dir).display()
        );
    }) {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_dir() {
            let rel = path.strip_prefix(root).expect("vendored path is relative");
            collect_cc_sources(root, rel, sources);
        } else if path.extension().and_then(|e| e.to_str()) == Some("cc") {
            sources.push(
                path.strip_prefix(root)
                    .expect("vendored path is relative")
                    .into(),
            );
        }
    }
}

fn main() {
    let ozz = Path::new("../../3rdparty/ozz-animation");

    let mut sources = Vec::new();
    collect_cc_sources(ozz, Path::new("src/base"), &mut sources);
    collect_cc_sources(ozz, Path::new("src/animation/runtime"), &mut sources);
    // Offline builders: runtime Skeleton/Animation can also be built at
    // runtime from raw keyframe data (ozc_skeleton_build / ozc_animation_build).
    collect_cc_sources(ozz, Path::new("src/animation/offline"), &mut sources);
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include(ozz.join("include"))
        .include(ozz.join("src"))
        .include(".")
        .warnings(false)
        // NDEBUG turns off ozz's asserts: in debug builds they would abort the
        // process on truncated/malformed archives read through the FFI wrapper.
        // Archive validity is checked explicitly in ozz_c.cpp instead.
        .define("NDEBUG", None)
        // Keep optimization on for the C++ side in all cargo profiles: the ozz
        // scalar (reference) SIMD path used on arm64 is unusably slow unoptimized,
        // and dev iteration drives sampling every frame.
        .opt_level(2);

    for source in &sources {
        let path = ozz.join(source);
        build.file(&path);
        println!("cargo:rerun-if-changed={}", path.display());
    }

    build.file("ozz_c.cpp");
    build.compile("ozz_animation_c");
    println!("cargo:rerun-if-changed=ozz_c.cpp");
    println!("cargo:rerun-if-changed=ozz_c.h");
    println!("cargo:rerun-if-changed=build.rs");
}
