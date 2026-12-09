// C++ implementation of the ozz_c.h contract. All ozz exceptions are caught at
// the entry points; no state is shared between calls beyond the caller-owned
// handles.
#include "ozz_c.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <vector>

#include "ozz/animation/offline/animation_builder.h"
#include "ozz/animation/offline/raw_animation.h"
#include "ozz/animation/offline/raw_skeleton.h"
#include "ozz/animation/offline/skeleton_builder.h"
#include "ozz/animation/runtime/animation.h"
#include "ozz/animation/runtime/blending_job.h"
#include "ozz/animation/runtime/local_to_model_job.h"
#include "ozz/animation/runtime/sampling_job.h"
#include "ozz/animation/runtime/skeleton.h"
#include "ozz/base/containers/vector.h"
#include "ozz/base/io/archive.h"
#include "ozz/base/io/stream.h"
#include "ozz/base/maths/quaternion.h"
#include "ozz/base/maths/soa_transform.h"
#include "ozz/base/maths/transform.h"
#include "ozz/base/maths/vec_float.h"

// Handle type definitions. These live at global scope to complete the opaque
// types forward-declared in ozz_c.h.
struct ozc_skeleton {
    ozz::animation::Skeleton skeleton;
};

struct ozc_animation {
    ozz::animation::Animation animation;
};

struct ozc_sampler {
    ozc_sampler(int max_tracks_, int slot_count_)
        : max_tracks(max_tracks_), slots(static_cast<size_t>(slot_count_)) {
        for (size_t i = 0; i < slots.size(); ++i) {
            slots[i] = std::make_unique<ozz::animation::SamplingJob::Context>(max_tracks);
        }
    }

    // Maximum track count the sampling contexts can handle; clips with more
    // tracks are rejected so a mismatched clip cannot overflow a context.
    int max_tracks;

    // One context per slot (created up front; slot count = addressable clip
    // index range). Contexts remember the previous frame's sampling state per
    // slot, so sampling a given clip through a stable slot keeps that cache
    // warm; alternating clips through the same slot stays correct but pays a
    // full re-decomposition each frame.
    std::vector<std::unique_ptr<ozz::animation::SamplingJob::Context>> slots;
};

namespace {

// Maps any escaping C++ failure to a negative error code. bad_alloc gets its
// own code; everything else is reported as OZC_ERR_INTERNAL.
template <typename F>
int32_t ozc_guard(F&& body) {
    try {
        return body();
    } catch (const std::bad_alloc&) {
        return OZC_ERR_OUT_OF_MEMORY;
    } catch (const std::exception&) {
        return OZC_ERR_INTERNAL;
    } catch (...) {
        return OZC_ERR_INTERNAL;
    }
}

bool rest_poses_finite(const ozz::animation::Skeleton& skeleton) {
    const ozz::span<const ozz::math::SoaTransform> rest_poses = skeleton.joint_rest_poses();
    float lanes[4];
    for (const ozz::math::SoaTransform& pose : rest_poses) {
        const ozz::math::SoaFloat3* components[] = {&pose.translation, &pose.scale};
        for (const ozz::math::SoaFloat3* component : components) {
            ozz::math::StorePtrU(component->x, lanes);
            ozz::math::StorePtrU(component->y, lanes + 4);
            ozz::math::StorePtrU(component->z, lanes + 8);
            for (float lane : lanes) {
                if (!std::isfinite(lane)) {
                    return false;
                }
            }
        }
        ozz::math::StorePtrU(pose.rotation.x, lanes);
        ozz::math::StorePtrU(pose.rotation.y, lanes + 4);
        ozz::math::StorePtrU(pose.rotation.z, lanes + 8);
        ozz::math::StorePtrU(pose.rotation.w, lanes + 12);
        for (float lane : lanes) {
            if (!std::isfinite(lane)) {
                return false;
            }
        }
    }
    return true;
}

// ozz keeps skeleton joints in depth-first order, so a parent index must be
// smaller than the child index. Garbage passing the archive tag check (e.g. a
// truncated file) usually violates this, which keeps later jobs away from
// out-of-bounds parent lookups.
bool parents_valid(const ozz::animation::Skeleton& skeleton) {
    const ozz::span<const int16_t> parents = skeleton.joint_parents();
    for (size_t i = 0; i < parents.size(); ++i) {
        const int16_t parent = parents[i];
        if (parent != ozz::animation::Skeleton::kNoParent &&
            (parent < 0 || parent >= static_cast<int16_t>(i))) {
            return false;
        }
    }
    return true;
}

} // namespace

extern "C" {

int32_t ozc_skeleton_load(const uint8_t* data, size_t size, ozc_skeleton** out) {
    if (!data || !out || size == 0) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    *out = nullptr;
    return ozc_guard([&]() -> int32_t {
        ozz::io::MemoryStream stream;
        if (stream.Write(data, size) != size) {
            return OZC_ERR_BAD_ARCHIVE;
        }
        stream.Seek(0, ozz::io::Stream::kSet);
        ozz::io::IArchive archive(&stream);
        if (!archive.TestTag<ozz::animation::Skeleton>()) {
            return OZC_ERR_BAD_ARCHIVE;
        }
        ozc_skeleton* handle = new ozc_skeleton();
        archive >> handle->skeleton;
        if (handle->skeleton.num_joints() <= 0) {
            delete handle;
            return OZC_ERR_EMPTY_DATA;
        }
        if (!parents_valid(handle->skeleton) || !rest_poses_finite(handle->skeleton)) {
            delete handle;
            return OZC_ERR_BAD_DATA;
        }
        *out = handle;
        return OZC_OK;
    });
}

void ozc_skeleton_destroy(ozc_skeleton* skeleton) {
    delete skeleton;
}

int32_t ozc_skeleton_num_joints(const ozc_skeleton* skeleton) {
    return skeleton ? skeleton->skeleton.num_joints() : OZC_ERR_INVALID_ARGUMENT;
}

int32_t ozc_skeleton_num_soa_joints(const ozc_skeleton* skeleton) {
    return skeleton ? skeleton->skeleton.num_soa_joints() : OZC_ERR_INVALID_ARGUMENT;
}

int32_t ozc_skeleton_joint_parents(const ozc_skeleton* skeleton, int16_t* out, int32_t count) {
    if (!skeleton || !out) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    const ozz::span<const int16_t> parents = skeleton->skeleton.joint_parents();
    if (count < static_cast<int32_t>(parents.size())) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    std::memcpy(out, parents.begin(), parents.size_bytes());
    return OZC_OK;
}

int32_t ozc_skeleton_joint_rest_poses_soa(const ozc_skeleton* skeleton, float* out, int32_t count) {
    if (!skeleton || !out) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    const ozz::span<const ozz::math::SoaTransform> rest_poses = skeleton->skeleton.joint_rest_poses();
    if (count < static_cast<int32_t>(rest_poses.size())) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    // SoaTransform is 10 consecutive float4 lanes (translation, rotation,
    // scale); copy lane by lane to stay independent of the SIMD backend.
    float* cursor = out;
    for (const ozz::math::SoaTransform& pose : rest_poses) {
        ozz::math::StorePtrU(pose.translation.x, cursor + 0);
        ozz::math::StorePtrU(pose.translation.y, cursor + 4);
        ozz::math::StorePtrU(pose.translation.z, cursor + 8);
        ozz::math::StorePtrU(pose.rotation.x, cursor + 12);
        ozz::math::StorePtrU(pose.rotation.y, cursor + 16);
        ozz::math::StorePtrU(pose.rotation.z, cursor + 20);
        ozz::math::StorePtrU(pose.rotation.w, cursor + 24);
        ozz::math::StorePtrU(pose.scale.x, cursor + 28);
        ozz::math::StorePtrU(pose.scale.y, cursor + 32);
        ozz::math::StorePtrU(pose.scale.z, cursor + 36);
        cursor += 10 * 4;
    }
    return OZC_OK;
}

const char* ozc_skeleton_joint_name(const ozc_skeleton* skeleton, int32_t index) {
    if (!skeleton || index < 0 || index >= skeleton->skeleton.num_joints()) {
        return nullptr;
    }
    return skeleton->skeleton.joint_names()[static_cast<size_t>(index)];
}

int32_t ozc_skeleton_build(const int16_t* parents, int32_t joint_count, const float* rest_soa,
                           int32_t soa_count, const char* const* names, ozc_skeleton** out) {
    if (!parents || !rest_soa || !out || joint_count <= 0 ||
        joint_count > ozz::animation::Skeleton::kMaxJoints ||
        soa_count != (joint_count + 3) / 4) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    *out = nullptr;
    return ozc_guard([&]() -> int32_t {
        // ozz stores joints in its own depth-first traversal order, so it
        // cannot preserve the caller's array indices for arbitrary input.
        // Any topological order (a parent index smaller than its child's —
        // enforced here) is accepted; the Rust `Skeleton` keeps the caller's
        // joint indices by remapping through `caller_to_ozz`, and every
        // caller-order payload (clip tracks, inverse binds, override bones)
        // goes through that remap engine-side.
        for (int32_t i = 0; i < joint_count; ++i) {
            const int16_t parent = parents[i];
            if (parent != ozz::animation::Skeleton::kNoParent &&
                (parent < 0 || parent >= static_cast<int16_t>(i))) {
                return OZC_ERR_BAD_DATA;
            }
        }
        const int32_t soa_lanes = soa_count * 10 * 4;
        for (int32_t i = 0; i < soa_lanes; ++i) {
            if (!std::isfinite(rest_soa[i])) {
                return OZC_ERR_BAD_DATA;
            }
        }

        // Fill the offline skeleton tree from the flat parent list. Every
        // children list is sized once, up front, so joint addresses stay
        // stable while the hierarchy is filled (no reallocation moves a joint
        // its children were already linked to).
        ozz::animation::offline::RawSkeleton raw;
        std::vector<int32_t> child_counts(static_cast<size_t>(joint_count), 0);
        std::vector<int32_t> child_slots(static_cast<size_t>(joint_count), 0);
        int32_t root_count = 0;
        for (int32_t i = 0; i < joint_count; ++i) {
            const int16_t parent = parents[i];
            if (parent == ozz::animation::Skeleton::kNoParent) {
                ++root_count;
            } else {
                ++child_counts[static_cast<size_t>(parent)];
            }
        }
        raw.roots.resize(static_cast<size_t>(root_count));

        std::vector<ozz::animation::offline::RawSkeleton::Joint*> nodes(
            static_cast<size_t>(joint_count), nullptr);
        int32_t next_root = 0;
        for (int32_t i = 0; i < joint_count; ++i) {
            const int16_t parent = parents[i];
            ozz::animation::offline::RawSkeleton::Joint& joint =
                parent == ozz::animation::Skeleton::kNoParent
                    ? raw.roots[static_cast<size_t>(next_root++)]
                    : nodes[static_cast<size_t>(parent)]
                          ->children[static_cast<size_t>(child_slots[static_cast<size_t>(parent)]++)];
            nodes[static_cast<size_t>(i)] = &joint;
            // Deinterleave the SoA rest pose: component c of joint i lives in
            // element i / 4 at lane c * 4 + i % 4 (translation 0-2, rotation
            // 3-6, scale 7-9).
            const float* element = rest_soa + static_cast<ptrdiff_t>(i / 4) * 40;
            const int32_t lane = i % 4;
            joint.transform.translation = ozz::math::Float3(
                element[0 * 4 + lane], element[1 * 4 + lane], element[2 * 4 + lane]);
            joint.transform.rotation = ozz::math::Quaternion(element[3 * 4 + lane],
                                                             element[4 * 4 + lane],
                                                             element[5 * 4 + lane],
                                                             element[6 * 4 + lane]);
            joint.transform.scale = ozz::math::Float3(element[7 * 4 + lane],
                                                      element[8 * 4 + lane],
                                                      element[9 * 4 + lane]);
            joint.name = (names && names[i]) ? names[i] : "";
            joint.children.resize(static_cast<size_t>(child_counts[static_cast<size_t>(i)]));
        }

        ozz::animation::offline::SkeletonBuilder builder;
        ozz::unique_ptr<ozz::animation::Skeleton> skeleton = builder(raw);
        if (!skeleton) {
            return OZC_ERR_BAD_DATA;  // RawSkeleton::Validate() failure.
        }
        ozc_skeleton* handle = new ozc_skeleton();
        handle->skeleton = std::move(*skeleton);
        *out = handle;
        return OZC_OK;
    });
}

int32_t ozc_animation_load(const uint8_t* data, size_t size, ozc_animation** out) {
    if (!data || !out || size == 0) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    *out = nullptr;
    return ozc_guard([&]() -> int32_t {
        ozz::io::MemoryStream stream;
        if (stream.Write(data, size) != size) {
            return OZC_ERR_BAD_ARCHIVE;
        }
        stream.Seek(0, ozz::io::Stream::kSet);
        ozz::io::IArchive archive(&stream);
        if (!archive.TestTag<ozz::animation::Animation>()) {
            return OZC_ERR_BAD_ARCHIVE;
        }
        ozc_animation* handle = new ozc_animation();
        archive >> handle->animation;
        const float duration = handle->animation.duration();
        if (!std::isfinite(duration) || duration < 0.f) {
            delete handle;
            return OZC_ERR_BAD_DATA;
        }
        if (handle->animation.num_tracks() <= 0) {
            delete handle;
            return OZC_ERR_EMPTY_DATA;
        }
        *out = handle;
        return OZC_OK;
    });
}

void ozc_animation_destroy(ozc_animation* animation) {
    delete animation;
}

int32_t ozc_animation_build(float duration, int32_t track_count, const float* keys_data,
                            int32_t keys_count, ozc_animation** out) {
    if (!out || track_count <= 0 || track_count > ozz::animation::Skeleton::kMaxJoints ||
        keys_count < 0 || (keys_count > 0 && !keys_data) || !std::isfinite(duration) ||
        duration < 0.f) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    *out = nullptr;
    return ozc_guard([&]() -> int32_t {
        ozz::animation::offline::RawAnimation raw;
        raw.tracks.resize(static_cast<size_t>(track_count));

        // Group the flat keyframe records by track. Each record is 12 floats:
        // track index (int32), time, translation xyz, rotation quaternion
        // xyzw, scale xyz. Tracks keep the caller's arrival order per channel;
        // RawAnimation::Validate rejects out-of-order or duplicate times.
        float last_key_time = 0.f;
        for (int32_t k = 0; k < keys_count; ++k) {
            const float* key = keys_data + static_cast<ptrdiff_t>(k) * 12;
            int32_t track;
            std::memcpy(&track, key, sizeof(track));
            const float time = key[1];
            if (track < 0 || track >= track_count || !std::isfinite(time)) {
                return OZC_ERR_BAD_DATA;
            }
            for (int32_t f = 2; f < 12; ++f) {
                if (!std::isfinite(key[f])) {
                    return OZC_ERR_BAD_DATA;
                }
            }
            last_key_time = std::max(last_key_time, time);
            ozz::animation::offline::RawAnimation::JointTrack& dst =
                raw.tracks[static_cast<size_t>(track)];
            dst.translations.push_back({time, {key[2], key[3], key[4]}});
            dst.rotations.push_back({time, {key[5], key[6], key[7], key[8]}});
            dst.scales.push_back({time, {key[9], key[10], key[11]}});
        }

        // ozz requires duration >= the last key time; clamp up silently - the
        // caller reads the effective value via ozc_animation_duration.
        raw.duration = std::max(duration, last_key_time);
        if (raw.duration <= 0.f) {
            // No keys (or all at t = 0) and a non-positive duration: nothing
            // playable can be built.
            return OZC_ERR_INVALID_ARGUMENT;
        }

        ozz::animation::offline::AnimationBuilder builder;
        ozz::unique_ptr<ozz::animation::Animation> animation = builder(raw);
        if (!animation) {
            // RawAnimation::Validate() failure (unsorted/duplicate times) or
            // an ozz internal limit (time points / key count) exceeded.
            return OZC_ERR_BAD_DATA;
        }
        ozc_animation* handle = new ozc_animation();
        handle->animation = std::move(*animation);
        *out = handle;
        return OZC_OK;
    });
}

float ozc_animation_duration(const ozc_animation* animation) {
    return animation ? animation->animation.duration() : 0.f;
}

int32_t ozc_animation_num_tracks(const ozc_animation* animation) {
    return animation ? animation->animation.num_tracks() : OZC_ERR_INVALID_ARGUMENT;
}

const char* ozc_animation_name(const ozc_animation* animation) {
    return animation ? animation->animation.name() : nullptr;
}

ozc_sampler* ozc_sampler_create(const ozc_skeleton* skeleton, int32_t slot_count) {
    if (!skeleton || slot_count <= 0) {
        return nullptr;
    }
    try {
        return new ozc_sampler(skeleton->skeleton.num_soa_joints() * 4, slot_count);
    } catch (const std::bad_alloc&) {
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}

void ozc_sampler_destroy(ozc_sampler* sampler) {
    delete sampler;
}

int32_t ozc_sampler_sample(ozc_sampler* sampler, const ozc_animation* animation, int32_t slot, float ratio,
                           float* out, int32_t count) {
    if (!sampler || !animation || !out || slot < 0 || slot >= static_cast<int32_t>(sampler->slots.size())) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    return ozc_guard([&]() -> int32_t {
        const int soa_joints = animation->animation.num_soa_tracks();
        if (soa_joints * 4 > sampler->max_tracks || count < soa_joints) {
            return OZC_ERR_INVALID_ARGUMENT;
        }
        ozz::animation::SamplingJob job;
        job.animation = &animation->animation;
        job.ratio = ratio;
        job.context = sampler->slots[static_cast<size_t>(slot)].get();
        job.output = ozz::span<ozz::math::SoaTransform>(reinterpret_cast<ozz::math::SoaTransform*>(out),
                                                        static_cast<size_t>(soa_joints));
        if (!job.Run()) {
            return OZC_ERR_INTERNAL;
        }
        return OZC_OK;
    });
}

int32_t ozc_local_to_model(const ozc_skeleton* skeleton, const float* local_soa, int32_t soa_count,
                           float* out_m44, int32_t joint_count) {
    if (!skeleton || !local_soa || !out_m44) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    if (soa_count != skeleton->skeleton.num_soa_joints() || joint_count != skeleton->skeleton.num_joints()) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    return ozc_guard([&]() -> int32_t {
        ozz::animation::LocalToModelJob job;
        job.skeleton = &skeleton->skeleton;
        job.input = ozz::span<const ozz::math::SoaTransform>(
            reinterpret_cast<const ozz::math::SoaTransform*>(local_soa), static_cast<size_t>(soa_count));
        // The caller buffer must be 16-byte aligned (glam::Mat4 slices are),
        // matching Float4x4's SimdFloat4 columns.
        job.output = ozz::span<ozz::math::Float4x4>(reinterpret_cast<ozz::math::Float4x4*>(out_m44),
                                                    static_cast<size_t>(joint_count));
        if (!job.Run()) {
            return OZC_ERR_INTERNAL;
        }
        return OZC_OK;
    });
}

int32_t ozc_blend(const ozc_skeleton* skeleton, const float* const* layers_soa,
                  const float* const* joint_weights, const float* weights,
                  int32_t layer_count, int32_t soa_count, float* out) {
    if (!skeleton || !layers_soa || !weights || !out || layer_count <= 0) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    if (soa_count != skeleton->skeleton.num_soa_joints()) {
        return OZC_ERR_INVALID_ARGUMENT;
    }
    return ozc_guard([&]() -> int32_t {
        // Layers go through a stack buffer for the common small counts; only
        // unusually wide blends pay for a heap scratch. Either way the pose
        // buffers themselves are caller-owned and never copied.
        ozz::animation::BlendingJob::Layer stack_layers[8];
        ozz::vector<ozz::animation::BlendingJob::Layer> heap_layers;
        ozz::animation::BlendingJob::Layer* layer_array = stack_layers;
        if (layer_count > 8) {
            heap_layers.resize(static_cast<size_t>(layer_count));
            layer_array = heap_layers.data();
        }
        for (int32_t i = 0; i < layer_count; ++i) {
            if (!layers_soa[i]) {
                return OZC_ERR_INVALID_ARGUMENT;
            }
            ozz::animation::BlendingJob::Layer& layer = layer_array[i];
            layer.transform = ozz::span<const ozz::math::SoaTransform>(
                reinterpret_cast<const ozz::math::SoaTransform*>(layers_soa[i]),
                static_cast<size_t>(soa_count));
            // Optional per-joint weights in SoA lanes (4 joints per
            // SimdFloat4); a null entry blends the layer at weight 1 on
            // every joint.
            if (joint_weights && joint_weights[i]) {
                layer.joint_weights = ozz::span<const ozz::math::SimdFloat4>(
                    reinterpret_cast<const ozz::math::SimdFloat4*>(joint_weights[i]),
                    static_cast<size_t>(soa_count));
            }
            layer.weight = weights[i];
        }

        ozz::animation::BlendingJob job;
        job.layers =
            ozz::span<ozz::animation::BlendingJob::Layer>(layer_array, static_cast<size_t>(layer_count));
        // Fall back to the rest pose for joints below the weight threshold so
        // an empty layer stack (or a fading-out clip) yields a valid pose.
        job.rest_pose = skeleton->skeleton.joint_rest_poses();
        job.output = ozz::span<ozz::math::SoaTransform>(reinterpret_cast<ozz::math::SoaTransform*>(out),
                                                        static_cast<size_t>(soa_count));
        if (!job.Run()) {
            return OZC_ERR_INTERNAL;
        }
        return OZC_OK;
    });
}

} // extern "C"
