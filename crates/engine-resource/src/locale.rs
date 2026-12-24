//! Read-only client presentation overlay. Logical paths and asset IDs never change.
use std::path::{Component, Path, PathBuf};

/// A language pack is a sibling of the base game, not a new game directory.
#[derive(Clone, Default, Debug)]
pub struct LocaleMount(Option<PathBuf>);

impl LocaleMount {
    pub fn for_game(base: &Path, language: &str) -> Self {
        let tag = language.trim().to_ascii_lowercase();
        let tag = match tag.as_str() {
            "" | "english" | "en" => return Self::default(),
            "russian" => "ru",
            tag if tag.len() <= 32
                && tag.split(['-', '_']).all(|part| {
                    !part.is_empty() && part.bytes().all(|b| b.is_ascii_alphanumeric())
                }) =>
            {
                tag
            }
            _ => {
                log::warn!(target: "vfs", "Invalid language tag: {language:?}");
                return Self::default();
            }
        };
        let Some(mut name) = base.file_name().map(|s| s.to_owned()) else {
            return Self::default();
        };
        name.push("_");
        name.push(tag);
        let dir = base.with_file_name(name);
        if !dir.is_dir() {
            log::warn!(target: "vfs", "No language pack at {}; using base assets", dir.display());
            return Self::default();
        }
        log::info!(target: "vfs", "Mounted {} over {}", dir.display(), base.display());
        Self(Some(dir))
    }

    /// Reconstruct a host-selected mount on the other side of the DLL boundary.
    pub fn from_root(root: PathBuf) -> Self {
        Self(Some(root))
    }

    pub fn root(&self) -> Option<&Path> {
        self.0.as_deref()
    }

    /// Only asset reads use this. Code, writable profiles and config files are
    /// never searched in the overlay, even through a resource URI.
    pub fn replacement(&self, relative: &Path) -> Option<PathBuf> {
        let root = self.root()?;
        if !relative
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return None;
        }
        let first = relative.components().find_map(|c| match c {
            Component::Normal(name) => name.to_str(),
            _ => None,
        })?;
        if [
            "configs", "scripts", "profiles", "save", "maps", "prefabs", "dlls", "cl_dlls",
        ]
        .iter()
        .any(|name| first.eq_ignore_ascii_case(name))
        {
            return None;
        }
        let ext = relative.extension()?.to_str()?;
        if [
            "cfg", "rc", "lua", "luau", "dll", "exe", "so", "dylib", "wgsl", "bsp",
        ]
        .iter()
        .any(|name| ext.eq_ignore_ascii_case(name))
        {
            return None;
        }
        let file = root.join(relative);
        file.is_file().then_some(file)
    }

    pub fn resolve(&self, base: &Path, relative: &Path) -> PathBuf {
        self.replacement(relative)
            .unwrap_or_else(|| base.join(relative))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locale_overlay_is_per_file_and_never_changes_the_game_root() {
        let tmp = std::env::temp_dir().join(format!("deerpunk-locale-{}", std::process::id()));
        let base = tmp.join("game");
        let ru = tmp.join("game_ru");
        for dir in [&base, &ru] {
            std::fs::create_dir_all(dir.join("ui")).unwrap();
            std::fs::create_dir_all(dir.join("configs")).unwrap();
            for file in ["ui/label.png", "ui/init.lua", "configs/save.json"] {
                std::fs::write(dir.join(file), dir.to_str().unwrap()).unwrap();
            }
        }
        std::fs::write(base.join("ui/frame.png"), "base").unwrap();
        let mounted = LocaleMount::for_game(&base, "RU");
        assert_eq!(
            mounted.resolve(&base, Path::new("ui/label.png")),
            ru.join("ui/label.png")
        );
        for path in ["ui/frame.png", "ui/init.lua", "configs/save.json"] {
            assert_eq!(mounted.resolve(&base, Path::new(path)), base.join(path));
        }
        assert!(mounted
            .replacement(Path::new("../game_ru/ui/label.png"))
            .is_none());
        assert!(mounted.replacement(&base.join("ui/label.png")).is_none());
        for tag in ["en", "missing", "../ru", "ru/../game_ru"] {
            assert!(LocaleMount::for_game(&base, tag).root().is_none());
        }
        std::fs::remove_dir_all(tmp).unwrap();
    }
}
