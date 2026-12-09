//! Skeletal animation resource binds (`v1:anim`): skeletons, clips and
//! inverse-bind palettes owned by the engine. Playback is component-driven —
//! game libraries set `AnimationPlayer` on the skinned entity; there are no
//! playback methods.

use crate::Resolver;
use glam::Mat4;

fn resolve(r: Resolver, name: &str) -> Option<*const ()> {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

type LoadFn = extern "C" fn(*mut u8, *const u8, usize) -> u32;
type FreeFn = extern "C" fn(*mut u8, u32);
type BindSetFn = extern "C" fn(*mut u8, u32, *const f32) -> u32;
type ClipFindFn = extern "C" fn(*mut u8, *const u64, usize, *const u8, usize) -> i32;
type StatsFn = extern "C" fn(*mut u8) -> usize;
type SkeletonBuildFn =
    extern "C" fn(*mut u8, *const u8, usize, *const u8, usize, *const u8, usize) -> u32;
type AnimationBuildFn = extern "C" fn(*mut u8, f32, u32, *const u8, usize) -> u32;

pub struct AnimApi {
    ctx: *mut u8,
    skeleton_load_fn: Option<LoadFn>,
    animation_load_fn: Option<LoadFn>,
    bind_set_fn: Option<BindSetFn>,
    skeleton_free_fn: Option<FreeFn>,
    animation_free_fn: Option<FreeFn>,
    bind_free_fn: Option<FreeFn>,
    clip_find_fn: Option<ClipFindFn>,
    stats_fn: Option<StatsFn>,
    skeleton_build_fn: Option<SkeletonBuildFn>,
    animation_build_fn: Option<AnimationBuildFn>,
}

unsafe impl Send for AnimApi {}
unsafe impl Sync for AnimApi {}

impl AnimApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            skeleton_load_fn: resolve(r, "v1:anim:skeleton_load")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            animation_load_fn: resolve(r, "v1:anim:animation_load")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            bind_set_fn: resolve(r, "v1:anim:bind_set")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            skeleton_free_fn: resolve(r, "v1:anim:skeleton_free")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            animation_free_fn: resolve(r, "v1:anim:animation_free")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            bind_free_fn: resolve(r, "v1:anim:bind_free")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            clip_find_fn: resolve(r, "v1:anim:clip_find")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            stats_fn: resolve(r, "v1:anim:stats").map(|p| unsafe { crate::fn_from_erased(p) }),
            skeleton_build_fn: resolve(r, "v1:anim:skeleton_build")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            animation_build_fn: resolve(r, "v1:anim:animation_build")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
        }
    }

    /// Load a `.ozz` skeleton archive (gamedir-relative or absolute path) →
    /// handle, `0` on failure.
    pub fn skeleton_load(&self, path: &str) -> u32 {
        let Some(f) = self.skeleton_load_fn else {
            return 0;
        };
        f(self.ctx, path.as_ptr(), path.len())
    }

    /// Load a `.ozz` clip archive → handle, `0` on failure.
    pub fn animation_load(&self, path: &str) -> u32 {
        let Some(f) = self.animation_load_fn else {
            return 0;
        };
        f(self.ctx, path.as_ptr(), path.len())
    }

    /// Build a skeleton at runtime from raw joint data → handle, `0` on
    /// failure. `parents` are depth-first parent indices (`-1` = root, a
    /// parent index is always smaller than its child's), `rest_soa` the SoA
    /// rest pose: `ceil(joints / 4)` elements of 40 f32 (translation 3
    /// float4 lanes, rotation quaternion 4 lanes, scale 3 lanes). `names`
    /// optionally holds one name per joint; `Some`/`None` with an empty
    /// slice means unnamed joints.
    pub fn skeleton_build(&self, parents: &[i16], rest_soa: &[f32], names: Option<&[&str]>) -> u32 {
        let Some(f) = self.skeleton_build_fn else {
            return 0;
        };
        let parents: Vec<u8> = parents.iter().flat_map(|p| p.to_le_bytes()).collect();
        let rest_soa: Vec<u8> = rest_soa.iter().flat_map(|v| v.to_le_bytes()).collect();
        // NUL-terminated name blob; empty means "no names" on the wire.
        let names: Vec<u8> = match names {
            None | Some(&[]) => Vec::new(),
            Some(names) => names
                .iter()
                .flat_map(|n| n.as_bytes().iter().copied().chain(std::iter::once(0)))
                .collect(),
        };
        f(
            self.ctx,
            parents.as_ptr(),
            parents.len(),
            rest_soa.as_ptr(),
            rest_soa.len(),
            names.as_ptr(),
            names.len(),
        )
    }

    /// Build a clip at runtime from raw per-track keyframes → handle, `0` on
    /// failure. `keys` holds flat records of 12 f32 per key: track index
    /// (i32), time, translation xyz, rotation quaternion xyzw, scale xyz.
    /// Keys may arrive in any order; per-track times must be strictly
    /// ascending. `track_count` is the number of covered tracks (tracks
    /// without keys are valid); `duration` is clamped up to the last key
    /// time.
    pub fn animation_build(&self, duration: f32, track_count: u32, keys: &[f32]) -> u32 {
        let Some(f) = self.animation_build_fn else {
            return 0;
        };
        if keys.len() % 12 != 0 {
            return 0;
        }
        let keys: Vec<u8> = keys.iter().flat_map(|v| v.to_le_bytes()).collect();
        f(self.ctx, duration, track_count, keys.as_ptr(), keys.len())
    }

    /// Store one skin's inverse-bind matrices (glTF joint-list order,
    /// column-major) → handle, `0` on failure. The engine copies the data.
    pub fn bind_set(&self, inverse_binds: &[Mat4]) -> u32 {
        let Some(f) = self.bind_set_fn else {
            return 0;
        };
        if inverse_binds.is_empty() {
            return 0;
        }
        f(
            self.ctx,
            inverse_binds.len() as u32,
            inverse_binds.as_ptr() as *const f32,
        )
    }

    pub fn skeleton_free(&self, handle: u32) {
        if let Some(f) = self.skeleton_free_fn {
            f(self.ctx, handle);
        }
    }

    pub fn animation_free(&self, handle: u32) {
        if let Some(f) = self.animation_free_fn {
            f(self.ctx, handle);
        }
    }

    pub fn bind_free(&self, handle: u32) {
        if let Some(f) = self.bind_free_fn {
            f(self.ctx, handle);
        }
    }

    /// Index of the clip in `handles` whose recorded name matches `name`
    /// (case-insensitive); `-1` = none.
    pub fn clip_find(&self, handles: &[u32], name: &str) -> i32 {
        let Some(f) = self.clip_find_fn else {
            return -1;
        };
        let handles: Vec<u64> = handles.iter().map(|h| u64::from(*h)).collect();
        f(
            self.ctx,
            handles.as_ptr(),
            handles.len(),
            name.as_ptr(),
            name.len(),
        )
    }

    /// Total number of live animation resources; the engine also logs the
    /// per-pool breakdown (`[anim] pools: …`). Leak diagnostics.
    pub fn stats(&self) -> usize {
        let Some(f) = self.stats_fn else {
            return 0;
        };
        f(self.ctx)
    }
}
