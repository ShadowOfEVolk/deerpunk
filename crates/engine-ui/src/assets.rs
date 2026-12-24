use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use deerpunk_engine_common::resource::{loader::Loader, locale::LocaleMount, ResourceManager};

static UI_BASE: LazyLock<Mutex<PathBuf>> = LazyLock::new(Mutex::default);
#[derive(Default)]
struct Content {
    base: PathBuf,
    locale: LocaleMount,
}

static CONTENT_ROOT: LazyLock<Mutex<Content>> = LazyLock::new(Mutex::default);

/// Mount before booting RmlUi. All RmlUi file callbacks share this context.
pub fn set_locale(locale: LocaleMount) {
    CONTENT_ROOT.lock().unwrap().locale = locale;
}

/// RmlUi may have resolved an image or stylesheet against the absolute
/// document URL already. Only rebase paths beneath the content root.
fn localized(path: PathBuf) -> PathBuf {
    let content = CONTENT_ROOT.lock().unwrap();
    if let Ok(relative) = path.strip_prefix(&content.base) {
        if let Some(file) = content.locale.replacement(relative) {
            return file;
        }
    }
    path
}

pub(crate) fn ui_file(path: &str) -> PathBuf {
    localized(ui_base_path().join(path))
}

/// Set the root directory for RmlUi file resolves (usually `{gamedir}/ui`).
pub fn set_ui_base_path(path: impl Into<PathBuf>) {
    *UI_BASE.lock().unwrap() = path.into();
}

pub fn ui_base_path() -> PathBuf {
    UI_BASE.lock().unwrap().clone()
}

/// Game content root (`gamedir`) for `file://textures/…` in RmlUi images.
pub fn set_content_root(path: impl Into<PathBuf>) {
    CONTENT_ROOT.lock().unwrap().base = path.into();
}

pub fn content_root() -> PathBuf {
    CONTENT_ROOT.lock().unwrap().base.clone()
}

/// Resolve RmlUi image `src` / decorator path to a filesystem path.
pub fn resolve_texture_path(source: &str) -> Option<PathBuf> {
    let s = source.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(rest) = s.strip_prefix("file://") {
        let rest = rest.trim_start_matches('/');
        let root = content_root();
        if root.as_os_str().is_empty() {
            return None;
        }
        let p = localized(root.join(rest));
        return p.is_file().then_some(p);
    }
    let path = Path::new(s);
    if path.is_absolute() {
        let p = localized(path.to_path_buf());
        return p.is_file().then_some(p);
    }
    let ui = ui_file(s);
    if ui.is_file() {
        return Some(ui);
    }
    let root = content_root();
    if !root.as_os_str().is_empty() {
        let p = localized(root.join(s));
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Read bytes for a UI-relative path (`widgets/hello.rml`, `fonts/…`).
pub trait UiAssetSource: Send + Sync {
    fn read(&self, relative: &str) -> Result<Vec<u8>, String>;
    fn base(&self) -> &Path;
}

/// Simple directory-backed source under `{base}/`.
pub struct UiDirAssets {
    base: PathBuf,
}

impl UiDirAssets {
    pub fn new(base: impl Into<PathBuf>) -> Self {
        let base = base.into();
        // Strip \\?\ so RmlUi/C++ and path joins stay consistent on Windows.
        let base = {
            let s = base.to_string_lossy();
            if let Some(rest) = s.strip_prefix(r"\\?\") {
                PathBuf::from(rest)
            } else {
                base
            }
        };
        log::info!(target: "ui", "asset base = {}", base.display());
        set_ui_base_path(base.clone());
        if let Some(parent) = base.parent() {
            set_content_root(parent);
        }
        Self { base }
    }
}

impl UiAssetSource for UiDirAssets {
    fn read(&self, relative: &str) -> Result<Vec<u8>, String> {
        let path = localized(self.base.join(relative));
        std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn base(&self) -> &Path {
        &self.base
    }
}

/// `ui://widgets/hello.rml` → load text/bytes from UI base via ResourceManager.
pub struct UiProtocolLoader;

impl Loader for UiProtocolLoader {
    fn id(&self) -> &'static str {
        "ui"
    }

    fn load(
        &self,
        path: &str,
        _query: &str,
    ) -> Result<deerpunk_engine_common::resource::LoadedAsset, String> {
        use deerpunk_engine_common::resource::LoadedAsset;
        let base = ui_base_path();
        if base.as_os_str().is_empty() {
            return Err("ui base path not set (call UiDirAssets::new / set_ui_base_path)".into());
        }
        let full = localized(base.join(path));
        let data = std::fs::read(&full).map_err(|e| format!("{}: {e}", full.display()))?;
        let size = data.len() as u64;
        if path.ends_with(".rml") || path.ends_with(".rcss") || path.ends_with(".lua") {
            let text = String::from_utf8(data).map_err(|e| e.to_string())?;
            Ok(LoadedAsset {
                data: Box::new(text),
                size,
                type_name: "ui_text",
            })
        } else {
            Ok(LoadedAsset {
                data: Box::new(data),
                size,
                type_name: "ui_bytes",
            })
        }
    }
}

pub fn register_ui_loaders(rm: &ResourceManager) {
    rm.register_loader(Box::new(UiProtocolLoader));
}
