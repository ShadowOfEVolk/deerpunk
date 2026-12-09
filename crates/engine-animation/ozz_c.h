// C ABI wrapper over the vendored ozz-animation runtime.
//
// Contract:
// - Opaque handles are owned by the caller and freed with the matching
//   destroy function. Every handle must be destroyed exactly once.
// - The wrapper allocates only through C++ `new` / ozz's default allocator;
//   no global mutable state is kept between calls.
// - C++ exceptions never cross the boundary: every entry point catches all
//   exceptions and maps them to a negative error code.
// - Buffer layouts are documented next to each function. SoA buffers hold
//   `soa_count` elements of 10 float4 lanes (40 floats) and must be at least
//   16-byte aligned (ozz's SimdFloat4 is alignas(16) on every backend).
#ifndef OZZ_C_H_
#define OZZ_C_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Error codes returned by all entry points that can fail. Negative values are
// errors, OZC_OK (0) is success.
enum {
    OZC_OK = 0,
    OZC_ERR_INVALID_ARGUMENT = -1, // null handle/pointer or out-of-range index
    OZC_ERR_BAD_ARCHIVE = -2,      // bytes are not a recognizable ozz archive
    OZC_ERR_UNSUPPORTED_VERSION = -3,
    OZC_ERR_EMPTY_DATA = -4,       // archive loaded but has zero joints/tracks
    OZC_ERR_BAD_DATA = -5,         // archive loaded but fails integrity checks
    OZC_ERR_OUT_OF_MEMORY = -6,
    OZC_ERR_INTERNAL = -7,         // unexpected C++ failure, never a panic
};

typedef struct ozc_skeleton ozc_skeleton;
typedef struct ozc_animation ozc_animation;
typedef struct ozc_sampler ozc_sampler;

// Deserializes a Skeleton from an in-memory `.ozz` archive.
int32_t ozc_skeleton_load(const uint8_t* data, size_t size, ozc_skeleton** out);
void ozc_skeleton_destroy(ozc_skeleton* skeleton);

int32_t ozc_skeleton_num_joints(const ozc_skeleton* skeleton);
int32_t ozc_skeleton_num_soa_joints(const ozc_skeleton* skeleton);

// Writes `num_joints` int16 parent indices into `out` (-1 = no parent).
// `count` must be >= num_joints.
int32_t ozc_skeleton_joint_parents(const ozc_skeleton* skeleton, int16_t* out, int32_t count);

// Writes the rest pose in SoA layout: `soa_count` elements of 40 floats
// (translation 12, rotation 16, scale 12; each lane group is 4 joints).
// `count` must be >= num_soa_joints.
int32_t ozc_skeleton_joint_rest_poses_soa(const ozc_skeleton* skeleton, float* out, int32_t count);

// Borrowed C string, valid while `skeleton` lives; NULL when `index` is out of
// range. May return "" for unnamed joints.
const char* ozc_skeleton_joint_name(const ozc_skeleton* skeleton, int32_t index);

// Builds a Skeleton at runtime from raw joint data (same result as loading an
// `.ozz` archive built by the offline toolchain, without any file roundtrip).
// - `parents`: `joint_count` int16 parent indices in depth-first order, -1 for
//   a root. Depth-first ordering (a parent index is always smaller than its
//   child's) is required and validated; anything else is OZC_ERR_BAD_DATA.
// - `rest_soa`: SoA rest pose, `soa_count = (joint_count + 3) / 4` elements of
//   40 floats, the exact layout `ozc_skeleton_joint_rest_poses_soa` writes
//   (translation 3 float4 lanes, rotation quaternion 4 lanes, scale 3 lanes).
//   The builder deinterleaves with scalar loads, so plain f32 (4-byte)
//   alignment suffices here - only pose buffers fed to the runtime jobs must
//   be 16-byte aligned.
// - `names`: optional array of `joint_count` borrowed C strings; a NULL array
//   or NULL entries yield empty names.
// Returns OZC_OK and a handle the caller destroys with `ozc_skeleton_destroy`.
int32_t ozc_skeleton_build(const int16_t* parents, int32_t joint_count,
                           const float* rest_soa, int32_t soa_count,
                           const char* const* names, ozc_skeleton** out);

// Deserializes an Animation clip from an in-memory `.ozz` archive.
int32_t ozc_animation_load(const uint8_t* data, size_t size, ozc_animation** out);

// Builds an Animation clip at runtime from raw per-track keyframes.
// - `duration`: clip duration in seconds. ozz requires duration >= the last
//   key time; a shorter duration is clamped up - the effective value is read
//   back via `ozc_animation_duration`.
// - `track_count`: number of tracks (one per joint); 1..Skeleton::kMaxJoints.
// - `keys_data`: flat keyframe records, `keys_count` records of 12 floats
//   (48 bytes) each:
//       [0]     track index (int32 stored in the first float slot)
//       [1]     time in seconds
//       [2..5]  translation (f32 x, y, z)
//       [5..9]  rotation quaternion (f32 x, y, z, w)
//       [9..12] scale (f32 x, y, z)
//   Keys may arrive in any order; they are grouped by track first. Per track,
//   times must be strictly ascending (ozz validates per-channel ordering);
//   unsorted or duplicate times are OZC_ERR_BAD_DATA, as are non-finite times
//   or values. Tracks with no keys are valid: the builder fills them with
//   identity keys, so a bone without keys follows the identity transform, not
//   the skeleton rest pose - send the rest transform as a key to hold it.
// Returns OZC_OK and a handle the caller destroys with
// `ozc_animation_destroy`.
int32_t ozc_animation_build(float duration, int32_t track_count, const float* keys_data,
                            int32_t keys_count, ozc_animation** out);
void ozc_animation_destroy(ozc_animation* animation);

float ozc_animation_duration(const ozc_animation* animation);
int32_t ozc_animation_num_tracks(const ozc_animation* animation);
// Borrowed C string, valid while `animation` lives; "" when unnamed.
const char* ozc_animation_name(const ozc_animation* animation);

// Creates a sampler with `slot_count` clip slots (sampling contexts) sized
// for animations of `skeleton`. A slot is selected per sample call; using a
// stable slot per clip keeps ozz's frame-coherency caches warm.
ozc_sampler* ozc_sampler_create(const ozc_skeleton* skeleton, int32_t slot_count);
void ozc_sampler_destroy(ozc_sampler* sampler);

// Samples `animation` at `ratio` in [0,1] into `out`, using slot `slot`'s
// sampling context (slots behave identically; a stable slot per clip preserves
// the context cache). `animation` must have at most as many tracks as
// `skeleton` had joints, and `count` must be >= its SoA track count.
// Mutates the sampler (sampling context), so it must not be called
// concurrently.
int32_t ozc_sampler_sample(ozc_sampler* sampler, const ozc_animation* animation, int32_t slot,
                           float ratio, float* out, int32_t count);

// Computes model-space matrices from local SoA transforms.
// `local_soa` holds `soa_count` SoA elements (40 floats each, 16-byte aligned).
// `out_m44` receives `joint_count` 4x4 matrices in ozz Float4x4 layout: four
// consecutive float4 columns, i.e. column-major f32[16] - the exact layout of
// glam::Mat4, whose slices are 16-byte aligned by construction.
// `joint_count` and `soa_count` must match the skeleton.
int32_t ozc_local_to_model(const ozc_skeleton* skeleton, const float* local_soa, int32_t soa_count,
                           float* out_m44, int32_t joint_count);

// Blends `layer_count` SoA poses with the given weights into `out`.
// Weights are normalized inside ozz; layers with weight <= 0 are skipped, and
// joints whose accumulated weight falls below the blend threshold fall back to
// the skeleton rest pose. `layers_soa` is an array of `layer_count` pointers,
// each to `soa_count` SoA elements. `joint_weights` is either null (every
// layer blends at weight 1 on every joint) or an array of `layer_count`
// pointers, each to `soa_count` SimdFloat4 SoA weight lanes (4 joints per
// element; null entries mean "all joints" for that layer). `soa_count` must
// match the skeleton.
int32_t ozc_blend(const ozc_skeleton* skeleton, const float* const* layers_soa,
                  const float* const* joint_weights, const float* weights,
                  int32_t layer_count, int32_t soa_count, float* out);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // OZZ_C_H_
