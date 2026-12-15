//! Built-in [`crate::Loader`] implementations (host / engine).

pub mod audio_clip;
mod fbx;
mod file;
mod internal;
pub mod ktx2;
pub mod obj;
mod shader;
mod texgen;
mod transform;

pub use audio_clip::AudioClip;
pub use file::FileLoader;
pub use internal::InternalLoader;
pub use shader::{ShaderLoader, ShaderSource};
pub use texgen::{fallback_name_to_texgen_uri, TexgenLoader};

use std::path::Path;

use crate::ResourceManager;

/// Register built-in host loaders (`file`, `shader`, `texgen`, plus the engine's `internal://`). Games register their own formats via [`ResourceManager::register_loader`].
pub fn register_default_loaders(rm: &ResourceManager, gamedir: &Path) {
    rm.set_base_dir(gamedir);
    rm.register_loader(Box::new(InternalLoader));
    rm.register_loader(Box::new(FileLoader {
        root: gamedir.to_path_buf(),
    }));
    rm.register_loader(Box::new(TexgenLoader));
    rm.register_loader(Box::new(ShaderLoader {
        root: gamedir.to_path_buf(),
    }));
}
