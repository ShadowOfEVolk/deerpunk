//! FFI boundary to the vendored ozz-animation runtime.
//!
//! This module owns every `unsafe` operation in the crate: raw extern
//! declarations for `ozz_c.h`, the error-code mapping, the 16-byte aligned
//! buffer primitive used for all SoA pose storage, and thin typed wrappers
//! that the safe modules call. Nothing outside this module touches raw
//! pointers.
//!
//! Buffer contract (see `ozz_c.h` for the C-side mirror): SoA pose buffers
//! hold `soa_count` elements of 10 float4 lanes (40 f32 each) and must be
//! 16-byte aligned, because ozz's `SimdFloat4` is `alignas(16)` on every
//! backend. [`AlignedVec`] provides that alignment; model-space matrices are
//! stored in `glam::Mat4` slices, which are 16-byte aligned by construction.

use std::ffi::c_char;
use std::ptr::NonNull;

use crate::error::AnimationError;

pub(crate) const OZC_OK: i32 = 0;

const OZC_ERR_INVALID_ARGUMENT: i32 = -1;
const OZC_ERR_BAD_ARCHIVE: i32 = -2;
const OZC_ERR_UNSUPPORTED_VERSION: i32 = -3;
const OZC_ERR_EMPTY_DATA: i32 = -4;
const OZC_ERR_BAD_DATA: i32 = -5;
const OZC_ERR_OUT_OF_MEMORY: i32 = -6;

/// Alignment (in bytes) required by ozz for every SoA pose and matrix buffer.
const OZZ_ALIGNMENT: usize = 16;

/// Number of f32 lanes in one SoA transform element: translation (3), rotation
/// (4) and scale (3), each lane group spanning 4 joints.
pub(crate) const SOA_LANES: usize = 10;

/// f32 lanes per SoA element.
pub(crate) const SOA_ELEMENT_F32: usize = SOA_LANES * 4;

/// f32 lanes per raw keyframe record fed to [`animation_build`]: track index
/// (i32 lane), time, translation (3), rotation quaternion (4), scale (3).
pub const KEY_ELEMENT_F32: usize = 12;

// Opaque C++ handles declared in ozz_c.h. The definitions live on the C++
// side; Rust only ever holds pointers to them.
#[repr(C)]
pub(crate) struct ozc_skeleton {
    _private: [u8; 0],
}
#[repr(C)]
pub(crate) struct ozc_animation {
    _private: [u8; 0],
}
#[repr(C)]
pub(crate) struct ozc_sampler {
    _private: [u8; 0],
}

pub(crate) use ozc_animation as OzcAnimation;
pub(crate) use ozc_sampler as OzcSampler;
pub(crate) use ozc_skeleton as OzcSkeleton;

extern "C" {
    fn ozc_skeleton_load(data: *const u8, size: usize, out: *mut *mut ozc_skeleton) -> i32;
    fn ozc_skeleton_build(
        parents: *const i16,
        joint_count: i32,
        rest_soa: *const f32,
        soa_count: i32,
        names: *const *const c_char,
        out: *mut *mut ozc_skeleton,
    ) -> i32;
    fn ozc_skeleton_destroy(skeleton: *mut ozc_skeleton);
    fn ozc_skeleton_num_joints(skeleton: *const ozc_skeleton) -> i32;
    fn ozc_skeleton_num_soa_joints(skeleton: *const ozc_skeleton) -> i32;
    fn ozc_skeleton_joint_parents(skeleton: *const ozc_skeleton, out: *mut i16, count: i32) -> i32;
    fn ozc_skeleton_joint_rest_poses_soa(
        skeleton: *const ozc_skeleton,
        out: *mut f32,
        count: i32,
    ) -> i32;
    fn ozc_skeleton_joint_name(skeleton: *const ozc_skeleton, index: i32) -> *const c_char;

    fn ozc_animation_load(data: *const u8, size: usize, out: *mut *mut ozc_animation) -> i32;
    fn ozc_animation_build(
        duration: f32,
        track_count: i32,
        keys_data: *const f32,
        keys_count: i32,
        out: *mut *mut ozc_animation,
    ) -> i32;
    fn ozc_animation_destroy(animation: *mut ozc_animation);
    fn ozc_animation_duration(animation: *const ozc_animation) -> f32;
    fn ozc_animation_num_tracks(animation: *const ozc_animation) -> i32;
    fn ozc_animation_name(animation: *const ozc_animation) -> *const c_char;

    fn ozc_sampler_create(skeleton: *const ozc_skeleton, slot_count: i32) -> *mut ozc_sampler;
    fn ozc_sampler_destroy(sampler: *mut ozc_sampler);
    fn ozc_sampler_sample(
        sampler: *mut ozc_sampler,
        animation: *const ozc_animation,
        slot: i32,
        ratio: f32,
        out: *mut f32,
        count: i32,
    ) -> i32;

    fn ozc_local_to_model(
        skeleton: *const ozc_skeleton,
        local_soa: *const f32,
        soa_count: i32,
        out_m44: *mut f32,
        joint_count: i32,
    ) -> i32;

    fn ozc_blend(
        skeleton: *const ozc_skeleton,
        layers_soa: *const *const f32,
        joint_weights: *const *const f32,
        weights: *const f32,
        layer_count: i32,
        soa_count: i32,
        out: *mut f32,
    ) -> i32;
}

/// Maps a negative `ozz_c` error code to [`AnimationError`].
pub(crate) fn check(code: i32) -> Result<(), AnimationError> {
    match code {
        OZC_OK => Ok(()),
        OZC_ERR_INVALID_ARGUMENT => Err(AnimationError::InvalidArgument),
        OZC_ERR_BAD_ARCHIVE => Err(AnimationError::BadArchive),
        OZC_ERR_UNSUPPORTED_VERSION => Err(AnimationError::UnsupportedVersion),
        OZC_ERR_EMPTY_DATA => Err(AnimationError::EmptyData),
        OZC_ERR_BAD_DATA => Err(AnimationError::BadData),
        OZC_ERR_OUT_OF_MEMORY => Err(AnimationError::OutOfMemory),
        _ => Err(AnimationError::Internal),
    }
}

/// Interprets a borrowed C string owned by the ozz object as UTF-8.
/// Importers write ASCII names; non-UTF-8 bytes yield an empty string rather
/// than a panic.
///
/// SAFETY: `ptr` must be null or a valid NUL-terminated C string that stays
/// alive as long as the owning ozz object.
unsafe fn borrowed_c_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: pointer validity established by the caller per the SAFETY
    // contract above.
    let bytes = unsafe { std::ffi::CStr::from_ptr(ptr) }.to_bytes();
    Some(std::str::from_utf8(bytes).unwrap_or(""))
}

/// A heap buffer whose storage is 16-byte aligned, as ozz requires for every
/// SoA transform buffer it reads or writes.
pub(crate) struct AlignedVec {
    ptr: NonNull<f32>,
    len: usize,
}

// The buffer is plain f32 data with no interior sharing; Send/Sync are sound
// because access is confined to `&`/`&mut` borrows of the owning `Pose`.
unsafe impl Send for AlignedVec {}
unsafe impl Sync for AlignedVec {}

impl AlignedVec {
    /// Allocates a zeroed buffer of `len` f32 values with [`OZZ_ALIGNMENT`].
    pub fn zeroed(len: usize) -> Result<Self, AnimationError> {
        let byte_len = len.checked_mul(4).ok_or(AnimationError::OutOfMemory)?;
        let layout = std::alloc::Layout::from_size_align(byte_len, OZZ_ALIGNMENT)
            .map_err(|_| AnimationError::InvalidArgument)?;
        // SAFETY: layout has non-zero size (len > 0 is enforced by callers via
        // `Pose::new`), and dealloc below repeats the identical layout.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(ptr).ok_or(AnimationError::OutOfMemory)?;
        Ok(Self {
            ptr: ptr.cast(),
            len,
        })
    }

    pub fn as_slice(&self) -> &[f32] {
        // SAFETY: `ptr` points to `len` live f32 values for the buffer's
        // lifetime; alignment and layout match the allocation.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: same allocation invariants as `as_slice`, plus exclusive
        // borrow enforced by `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedVec {
    fn drop(&mut self) {
        // SAFETY: allocated with exactly this size/align in `zeroed`.
        let layout = std::alloc::Layout::from_size_align(self.len * 4, OZZ_ALIGNMENT)
            .expect("layout was validated at allocation");
        unsafe { std::alloc::dealloc(self.ptr.as_ptr().cast(), layout) };
    }
}

// --- Skeleton wrappers ------------------------------------------------------

pub(crate) fn skeleton_load(bytes: &[u8]) -> Result<NonNull<ozc_skeleton>, AnimationError> {
    let mut ptr: *mut ozc_skeleton = std::ptr::null_mut();
    // SAFETY: `bytes` is a valid readable slice; on success the C side stores
    // a heap handle that the returned `NonNull` takes ownership of.
    let code = unsafe { ozc_skeleton_load(bytes.as_ptr(), bytes.len(), &mut ptr) };
    check(code)?;
    // SAFETY: OZC_OK guarantees `ptr` is a valid handle.
    Ok(NonNull::new(ptr).expect("success code implies non-null handle"))
}

/// SAFETY: `handle` must not be used afterwards; call exactly once per owned
/// handle.
pub(crate) unsafe fn skeleton_destroy(handle: NonNull<ozc_skeleton>) {
    unsafe { ozc_skeleton_destroy(handle.as_ptr()) };
}

pub(crate) fn skeleton_num_joints(handle: NonNull<ozc_skeleton>) -> usize {
    // SAFETY: handle is a live skeleton for the duration of the call.
    unsafe { ozc_skeleton_num_joints(handle.as_ptr()) }.max(0) as usize
}

pub(crate) fn skeleton_num_soa_joints(handle: NonNull<ozc_skeleton>) -> usize {
    // SAFETY: handle is a live skeleton for the duration of the call.
    unsafe { ozc_skeleton_num_soa_joints(handle.as_ptr()) }.max(0) as usize
}

pub(crate) fn skeleton_joint_parents(handle: NonNull<ozc_skeleton>, out: &mut [i16]) {
    // SAFETY: `out` is a valid i16 slice; the C side writes at most
    // num_joints entries, which the caller sizes.
    unsafe { ozc_skeleton_joint_parents(handle.as_ptr(), out.as_mut_ptr(), out.len() as i32) };
}

pub(crate) fn skeleton_rest_pose_soa(handle: NonNull<ozc_skeleton>, out: &mut [f32]) {
    // SAFETY: `out` is a valid f32 slice with 16-byte alignment (it comes from
    // a `Pose`); the C side writes num_soa_joints * SOA_ELEMENT_F32 lanes,
    // which the caller sizes.
    unsafe {
        ozc_skeleton_joint_rest_poses_soa(handle.as_ptr(), out.as_mut_ptr(), out.len() as i32)
    };
}

pub(crate) fn skeleton_joint_name(
    handle: NonNull<ozc_skeleton>,
    index: usize,
) -> Option<&'static str> {
    // SAFETY: handle is a live skeleton; the returned string is owned by that
    // skeleton and lives as long as the handle, which the caller ties to
    // `&self`. Names come from the ozz importer as NUL-terminated ASCII.
    unsafe { borrowed_c_str(ozc_skeleton_joint_name(handle.as_ptr(), index as i32)) }
}

/// Builds a skeleton from raw joint data instead of an `.ozz` archive.
/// `parents` are depth-first parent indices (-1 root); `rest_soa` holds
/// `soa_count` SoA elements; `names` is `None` or one borrowed pointer per
/// joint (NULL entries allowed, built by the caller from live `CString`s).
pub(crate) fn skeleton_build(
    parents: &[i16],
    rest_soa: &[f32],
    names: Option<&[*const c_char]>,
) -> Result<NonNull<ozc_skeleton>, AnimationError> {
    let joint_count = parents.len();
    if rest_soa.len() % SOA_ELEMENT_F32 != 0
        || rest_soa.len() / SOA_ELEMENT_F32 != (joint_count + 3) / 4
    {
        return Err(AnimationError::InvalidArgument);
    }
    let names_ptr = match names {
        Some(names) => {
            if names.len() != joint_count {
                return Err(AnimationError::InvalidArgument);
            }
            names.as_ptr()
        }
        None => std::ptr::null(),
    };
    let mut ptr: *mut ozc_skeleton = std::ptr::null_mut();
    // SAFETY: `parents`/`rest_soa` are valid readable slices sized per the
    // layout documented in ozz_c.h (`soa_count` derived above); `names_ptr` is
    // null or points to `joint_count` valid C strings owned by the caller for
    // the duration of the call. On success the C side stores a heap handle
    // that the returned `NonNull` takes ownership of.
    let code = unsafe {
        ozc_skeleton_build(
            parents.as_ptr(),
            joint_count as i32,
            rest_soa.as_ptr(),
            (rest_soa.len() / SOA_ELEMENT_F32) as i32,
            names_ptr,
            &mut ptr,
        )
    };
    check(code)?;
    // SAFETY: OZC_OK guarantees `ptr` is a valid handle.
    Ok(NonNull::new(ptr).expect("success code implies non-null handle"))
}

// --- Animation wrappers -----------------------------------------------------

pub(crate) fn animation_load(bytes: &[u8]) -> Result<NonNull<ozc_animation>, AnimationError> {
    let mut ptr: *mut ozc_animation = std::ptr::null_mut();
    // SAFETY: see `skeleton_load`; same load contract.
    let code = unsafe { ozc_animation_load(bytes.as_ptr(), bytes.len(), &mut ptr) };
    check(code)?;
    // SAFETY: OZC_OK guarantees `ptr` is a valid handle.
    Ok(NonNull::new(ptr).expect("success code implies non-null handle"))
}

/// SAFETY: `handle` must not be used afterwards; call exactly once per owned
/// handle.
pub(crate) unsafe fn animation_destroy(handle: NonNull<ozc_animation>) {
    unsafe { ozc_animation_destroy(handle.as_ptr()) };
}

pub(crate) fn animation_duration(handle: NonNull<ozc_animation>) -> f32 {
    // SAFETY: handle is a live animation for the duration of the call.
    unsafe { ozc_animation_duration(handle.as_ptr()) }
}

pub(crate) fn animation_num_tracks(handle: NonNull<ozc_animation>) -> usize {
    // SAFETY: handle is a live animation for the duration of the call.
    unsafe { ozc_animation_num_tracks(handle.as_ptr()) }.max(0) as usize
}

pub(crate) fn animation_name(handle: NonNull<ozc_animation>) -> Option<&'static str> {
    // SAFETY: handle is a live animation; the string is owned by it and the
    // caller ties the borrow to `&self`.
    unsafe { borrowed_c_str(ozc_animation_name(handle.as_ptr())) }
}

/// Builds an animation clip from raw per-track keyframes instead of an
/// `.ozz` archive. `keys` holds flat records of [`KEY_ELEMENT_F32`] f32 lanes
/// (track index i32, time, translation xyz, rotation quaternion xyzw, scale
/// xyz); see `ozz_c.h` for the exact layout and validation rules.
pub(crate) fn animation_build(
    duration: f32,
    track_count: usize,
    keys: &[f32],
) -> Result<NonNull<ozc_animation>, AnimationError> {
    if keys.len() % KEY_ELEMENT_F32 != 0 {
        return Err(AnimationError::InvalidArgument);
    }
    let mut ptr: *mut ozc_animation = std::ptr::null_mut();
    // SAFETY: `keys` is a valid readable slice of `keys.len() / 12` records;
    // scalar C-side reads need no alignment beyond f32's. On success the C
    // side stores a heap handle that the returned `NonNull` owns.
    let code = unsafe {
        ozc_animation_build(
            duration,
            track_count as i32,
            keys.as_ptr(),
            (keys.len() / KEY_ELEMENT_F32) as i32,
            &mut ptr,
        )
    };
    check(code)?;
    // SAFETY: OZC_OK guarantees `ptr` is a valid handle.
    Ok(NonNull::new(ptr).expect("success code implies non-null handle"))
}

// --- Sampler wrappers -------------------------------------------------------

pub(crate) fn sampler_create(
    skeleton: NonNull<ozc_skeleton>,
    slot_count: usize,
) -> Result<NonNull<ozc_sampler>, AnimationError> {
    // SAFETY: skeleton handle is live; on success the C side returns a heap
    // handle the sampler owns.
    let ptr = unsafe { ozc_sampler_create(skeleton.as_ptr(), slot_count as i32) };
    NonNull::new(ptr).ok_or(AnimationError::OutOfMemory)
}

/// SAFETY: `handle` must not be used afterwards; call exactly once per owned
/// handle.
pub(crate) unsafe fn sampler_destroy(handle: NonNull<ozc_sampler>) {
    unsafe { ozc_sampler_destroy(handle.as_ptr()) };
}

pub(crate) fn sampler_sample(
    sampler: NonNull<ozc_sampler>,
    animation: NonNull<ozc_animation>,
    slot: usize,
    ratio: f32,
    out: &mut [f32],
) -> Result<(), AnimationError> {
    // SAFETY: both handles are live and borrowed for the duration of the
    // call; `out` is a 16-byte aligned Pose buffer large enough for the
    // animation's SoA tracks (checked on both sides of the boundary).
    let code = unsafe {
        ozc_sampler_sample(
            sampler.as_ptr(),
            animation.as_ptr(),
            slot as i32,
            ratio,
            out.as_mut_ptr(),
            out.len() as i32,
        )
    };
    check(code)
}

// --- Pose operations --------------------------------------------------------

/// Writes model-space matrices (glam column-major layout, 16-byte aligned by
/// construction) for every joint of `skeleton`.
pub(crate) fn local_to_model(
    skeleton: NonNull<ozc_skeleton>,
    local_soa: &[f32],
    out_m44: &mut [glam::Mat4],
) -> Result<(), AnimationError> {
    let soa_count = local_soa.len() / SOA_ELEMENT_F32;
    // SAFETY: `local_soa` is a 16-byte aligned Pose buffer with
    // `soa_count` elements; `out_m44` is a `glam::Mat4` slice whose memory
    // layout matches ozz Float4x4 (four aligned float4 columns).
    let code = unsafe {
        ozc_local_to_model(
            skeleton.as_ptr(),
            local_soa.as_ptr(),
            soa_count as i32,
            out_m44.as_mut_ptr() as *mut f32,
            out_m44.len() as i32,
        )
    };
    check(code)
}

/// Blends pose/weight/joint-weight layers into `out`. Up to 8 layers are
/// staged on the stack, matching the C-side scratch bound.
pub(crate) fn blend(
    skeleton: NonNull<ozc_skeleton>,
    layers: &[crate::pose::BlendLayer<'_>],
    soa_count: usize,
    out: &mut [f32],
) -> Result<(), AnimationError> {
    let mut pose_ptrs = [std::ptr::null::<f32>(); 8];
    let mut joint_ptrs = [std::ptr::null::<f32>(); 8];
    let mut weights = [0f32; 8];
    if layers.len() <= pose_ptrs.len() {
        for (slot, layer) in layers.iter().enumerate() {
            pose_ptrs[slot] = layer.pose.as_f32().as_ptr();
            joint_ptrs[slot] = layer.joints.map_or(std::ptr::null(), |s| s.as_ptr());
            weights[slot] = layer.weight;
        }
        // SAFETY: every pose pointer is a 16-byte aligned buffer with `soa_count`
        // elements (guaranteed by `Pose`); `out` likewise; handles are live.
        let code = unsafe {
            ozc_blend(
                skeleton.as_ptr(),
                pose_ptrs.as_ptr(),
                joint_ptrs.as_ptr(),
                weights.as_ptr(),
                layers.len() as i32,
                soa_count as i32,
                out.as_mut_ptr(),
            )
        };
        check(code)
    } else {
        let mut pose_vec = Vec::with_capacity(layers.len());
        let mut joint_vec = Vec::with_capacity(layers.len());
        let mut weight_vec = Vec::with_capacity(layers.len());
        for layer in layers {
            pose_vec.push(layer.pose.as_f32().as_ptr());
            joint_vec.push(layer.joints.map_or(std::ptr::null(), |s| s.as_ptr()));
            weight_vec.push(layer.weight);
        }
        // SAFETY: same buffer contract as the stack path; the pointer arrays
        // live until the call returns.
        let code = unsafe {
            ozc_blend(
                skeleton.as_ptr(),
                pose_vec.as_ptr(),
                joint_vec.as_ptr(),
                weight_vec.as_ptr(),
                layers.len() as i32,
                soa_count as i32,
                out.as_mut_ptr(),
            )
        };
        check(code)
    }
}
