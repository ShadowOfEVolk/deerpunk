//! Error type for the animation runtime.

use std::fmt;

/// Everything that can go wrong across the ozz FFI boundary.
///
/// The C wrapper reports precise error codes but no per-call text; the
/// descriptions here carry the meaning of each code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnimationError {
    /// A null handle/pointer or an out-of-range index/buffer size was passed
    /// through the FFI boundary.
    InvalidArgument,
    /// The bytes are not a recognizable ozz `.ozz` archive (bad tag).
    BadArchive,
    /// The archive is genuine but was written by an incompatible ozz version.
    UnsupportedVersion,
    /// The archive loaded but contains no joints/tracks and is unusable.
    EmptyData,
    /// The archive loaded but failed integrity validation (e.g. truncated
    /// payload with non-monotonic joint parents).
    BadData,
    /// A C++ allocation failed inside ozz or the wrapper.
    OutOfMemory,
    /// An unexpected C++ failure (never a panic): sampling or blending job
    /// validation failed.
    Internal,
}

impl fmt::Display for AnimationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument => write!(f, "invalid argument or index"),
            Self::BadArchive => write!(f, "not an ozz .ozz archive (tag mismatch)"),
            Self::UnsupportedVersion => {
                write!(f, "ozz archive version not supported by this runtime")
            }
            Self::EmptyData => write!(f, "ozz archive contains no joints or tracks"),
            Self::BadData => write!(f, "ozz archive payload failed integrity validation"),
            Self::OutOfMemory => write!(f, "out of memory"),
            Self::Internal => write!(f, "internal ozz job failure"),
        }
    }
}

impl std::error::Error for AnimationError {}
