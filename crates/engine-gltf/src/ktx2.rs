//! KTX2 sibling preloading for glTF textures.
//!
//! The container parsing itself lives in the shared loader
//! (`deerpunk_engine_resource::loaders::ktx2`); this module only resolves
//! the `tex.png` → `tex.ktx2` sibling convention for glTF image sources.

use deerpunk_engine_resource::texture_image::CompressedImage;
use std::path::{Path, PathBuf};

pub(crate) use deerpunk_engine_resource::loaders::ktx2::{build_ktx2, parse};

/// The KTX2 sibling of a texture URI (`…/tex.png` → `…/tex.ktx2`) when the
/// file exists. Only plain path URIs resolve; data URIs and embedded
/// buffer views return `None`.
pub(crate) fn sibling_path(base: &Path, uri: &str) -> Option<PathBuf> {
    let is_image_file = uri.ends_with(".png") || uri.ends_with(".jpg") || uri.ends_with(".jpeg");
    if !is_image_file {
        return None;
    }
    let path = base.join(uri);
    let sibling = path.with_extension("ktx2");
    sibling.is_file().then_some(sibling)
}

/// Load the KTX2 sibling of a glTF image source when [`sibling_path`]
/// resolves one. A missing sibling is `Ok(None)` (the caller decodes the
/// image); a present but unreadable or malformed file is an error naming
/// the file — a silently wrong texture would be worse than a failed load.
pub(crate) fn load_sibling(
    base: &Path,
    source: gltf::image::Source<'_>,
) -> Result<Option<CompressedImage>, String> {
    let gltf::image::Source::Uri { uri, .. } = source else {
        return Ok(None);
    };
    let Some(path) = sibling_path(base, uri) else {
        return Ok(None);
    };
    let bytes = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    deerpunk_engine_resource::loaders::ktx2::parse(&bytes)
        .map_err(|error| format!("{}: {error}", path.display()))
        .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sibling convention: `tex.png` next to `tex.ktx2` resolves; other
    /// extensions and missing files do not.
    #[test]
    fn sibling_resolution_on_temp_fixture() {
        let dir = std::env::temp_dir().join(format!("deerpunk-ktx2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        std::fs::write(dir.join("tex.ktx2"), [0u8; 4]).expect("write sibling");
        std::fs::write(dir.join("plain.ktx2"), [0u8; 4]).expect("write plain");

        assert_eq!(
            sibling_path(&dir, "tex.png"),
            Some(dir.join("tex.ktx2")),
            "png resolves to its ktx2 sibling"
        );
        assert_eq!(sibling_path(&dir, "tex.jpg"), Some(dir.join("tex.ktx2")));
        assert_eq!(sibling_path(&dir, "missing.png"), None, "no sibling file");
        assert_eq!(sibling_path(&dir, "tex.tga"), None, "non-png/jpg skips");
        // `plain.ktx2` exists, so a hypothetical `plain.png` resolves to it:
        // only the sibling file's presence matters, not the PNG itself.
        assert_eq!(
            sibling_path(&dir, "plain.png"),
            Some(dir.join("plain.ktx2"))
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The shared parser accepts what the sibling loader feeds it.
    #[test]
    fn shared_parse_accepts_fixture_file() {
        let lengths = [16usize; 3];
        let file = build_ktx2(158, 4, 4, &lengths, 0);
        let image = super::parse(&file).expect("fixture parses");
        assert_eq!(image.levels.len(), 3);
    }
}
