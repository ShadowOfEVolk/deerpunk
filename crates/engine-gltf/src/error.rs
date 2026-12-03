//! Failure modes of [`crate::load_scene`].

use std::fmt;

#[derive(Debug)]
pub enum GltfError {
    /// Scene file could not be read.
    Io {
        path: String,
        source: std::io::Error,
    },
    /// glTF JSON/binary decode or validation failure (including missing
    /// external buffers and undecodable images).
    Decode(String),
    /// The file requires extensions this loader does not implement; loading
    /// would silently produce a wrong scene.
    Unsupported { extensions: Vec<String> },
    /// A hard engine limit would be exceeded (e.g. the texture arrays' size
    /// classes); the engine would otherwise degrade textures to white.
    EngineLimit(String),
    /// The engine refused an operation (mesh/material creation returned an
    /// invalid handle); the partial scene was rolled back.
    EngineRefused(String),
}

impl fmt::Display for GltfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "read {path}: {source}"),
            Self::Decode(msg) => write!(f, "decode: {msg}"),
            Self::Unsupported { extensions } => write!(
                f,
                "required glTF extensions are not implemented: {}",
                extensions.join(", ")
            ),
            Self::EngineLimit(msg) => write!(f, "engine limit: {msg}"),
            Self::EngineRefused(msg) => write!(f, "engine refused: {msg}"),
        }
    }
}

impl std::error::Error for GltfError {}
