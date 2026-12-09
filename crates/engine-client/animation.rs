//! Engine-side skeletal animation: generational resource pools (skeletons,
//! clips, inverse-bind palettes) owned by the client engine, plus the
//! per-frame playback system that samples [`AnimationPlayer`] components and
//! writes the matching bone palettes. An additive game layer —
//! [`PoseOverride`] entries — is blended onto the sampled local rotations
//! before the world transform composition; the game computes it from its own
//! inputs (e.g. an `AnimParams` parameter table), the engine only stores
//! and applies it.
//!
//! Resources are loaded through the `v1:anim` MethodDB binds (file reads
//! happen on the host; the engine sees bytes). The playback system runs once
//! per client frame from [`crate::client_engine::ClientEngine::tick_world`],
//! after the gamelib tick and ECS simulate, before the render extract picks
//! the palettes up.
//!
//! Palette convention (see `crates/engine-animation/README.md`):
//! `palette[j] = pose_model(j) × inverse_bind(j)` — column-major `Mat4`s,
//! what the skinned shader applies to mesh-local vertices before the node's
//! world transform. The identity palette is the bind pose.

use std::time::{Duration, Instant};

use deerpunk_engine_animation::{
    blend, get_joint_rotation, local_to_model, set_joint_rotation, Animation, Pose, Sampler,
    Skeleton, KEY_ELEMENT_F32,
};
use deerpunk_engine_common::components::{
    AnimLoopMode, AnimationPlayer, PoseOverride, SkinnedMesh3D, ANIM_MAX_CLIPS,
    POSE_OVERRIDE_MAX,
};
use deerpunk_engine_common::world::{QueryId, World};
use glam::{Mat4, Quat};

use crate::bone_buffer_pool::{BoneBufferHandle, BoneBufferPool};

/// Sampling slots per skeleton sampler: one per clip index a player can
/// reference, so ozz keeps its per-slot frame-coherency cache warm while a
/// crossfade samples two clips at once. Each slot's ozz context allocates
/// with the skeleton (small per-joint scratch; the range exists so a big
/// model's every clip index is addressable).
const SAMPLER_SLOTS: usize = ANIM_MAX_CLIPS;

/// Minimum interval between repeated invalid-handle warnings.
const WARN_INTERVAL: Duration = Duration::from_secs(5);

// ── Generational pool ──────────────────────────────────────────

/// Handle layout: generation in the high 16 bits, slot index in the low 16.
/// Generation starts at 1, so the all-zero handle is never valid and a freed
/// slot's stale handle fails the check after reuse.
const HANDLE_INDEX_MASK: u32 = 0xFFFF;

struct GenSlot<T> {
    generation: u16,
    value: Option<T>,
}

/// Slot pool with generation-checked handles. Freed slots are reused; a slot
/// whose generation wraps past `u16::MAX` is retired instead of reused, so a
/// stale handle can never alias a live value.
struct GenPool<T> {
    slots: Vec<GenSlot<T>>,
    free: Vec<u16>,
    alive: usize,
}

impl<T> GenPool<T> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            alive: 0,
        }
    }

    fn insert(&mut self, value: T) -> u32 {
        let generation;
        let index = if let Some(&index) = self.free.last() {
            self.free.pop();
            generation = self.slots[index as usize].generation;
            index
        } else {
            if self.slots.len() > HANDLE_INDEX_MASK as usize {
                return 0;
            }
            generation = 1;
            self.slots.push(GenSlot {
                generation,
                value: None,
            });
            (self.slots.len() - 1) as u16
        };
        self.slots[index as usize].value = Some(value);
        self.alive += 1;
        ((generation as u32) << 16) | index as u32
    }

    fn get(&self, handle: u32) -> Option<&T> {
        let slot = self.slots.get((handle & HANDLE_INDEX_MASK) as usize)?;
        (slot.generation as u32 == handle >> 16)
            .then_some(slot)?
            .value
            .as_ref()
    }

    fn get_mut(&mut self, handle: u32) -> Option<&mut T> {
        let slot = self.slots.get_mut((handle & HANDLE_INDEX_MASK) as usize)?;
        if slot.generation as u32 != handle >> 16 {
            return None;
        }
        slot.value.as_mut()
    }

    /// Removes and returns the value. Invalid or stale handles yield `None`
    /// (callers skip resources they cannot free, never panic).
    fn remove(&mut self, handle: u32) -> Option<T> {
        let index = handle & HANDLE_INDEX_MASK;
        let slot = self.slots.get_mut(index as usize)?;
        if slot.generation as u32 != handle >> 16 || slot.value.is_none() {
            return None;
        }
        let value = slot.value.take();
        slot.generation = slot.generation.wrapping_add(1);
        if slot.generation != 0 {
            // Wrapped generations retire the slot: only capacity leaks, and
            // only after 65534 frees of the same slot.
            self.free.push(index as u16);
        }
        self.alive -= 1;
        value
    }

    fn alive(&self) -> usize {
        self.alive
    }
}

// ── Resource pools ─────────────────────────────────────────────

/// One loaded clip plus, for raw-built clips, the inputs needed to build
/// per-skeleton track-reordered variants (`clip_for_skeleton`).
struct ClipEntry {
    animation: Animation,
    /// `None` for archive-loaded clips and for already-bound variants.
    build: Option<ClipBuild>,
}

/// Raw `animation_build` inputs retained for skeleton binding.
struct ClipBuild {
    duration: f32,
    track_count: usize,
    keys: Vec<f32>,
}

/// Per-skeleton runtime: the ozz skeleton plus everything the playback
/// system reuses every frame, allocated once at load (no per-frame heap
/// traffic in steady state).
struct SkeletonRuntime {
    skeleton: Skeleton,
    sampler: Sampler,
    /// Target-clip sample, fade-from sample, blend output.
    pose_target: Pose,
    pose_from: Pose,
    pose_out: Pose,
    /// Caller clip handle → skeleton-bound clip handle. Raw-built clips
    /// carry track indices in the caller's joint order; the bound variant
    /// (built lazily once per clip, see `AnimationResources::clip_for_skeleton`)
    /// has them reordered into ozz's internal joint order so sampling fills
    /// every joint from its caller track. Archive-loaded clips bind to
    /// themselves.
    bound_clips: std::collections::HashMap<u32, u32>,
    /// `local_to_model` output scratch (`num_joints` matrices).
    models: Vec<Mat4>,
    /// Final palette scratch (`pose × inverse_bind`), written to the bone
    /// buffer pool.
    palette: Vec<Mat4>,
}

/// Engine-owned animation resources: skeletons (with sampling scratch),
/// animation clips and inverse-bind palettes. Lives on the client engine;
/// handles are opaque `u32`s (`0` = none).
pub struct AnimationResources {
    skeletons: GenPool<SkeletonRuntime>,
    clips: GenPool<ClipEntry>,
    bind_poses: GenPool<Vec<Mat4>>,
}

impl Default for AnimationResources {
    fn default() -> Self {
        Self::new()
    }
}

impl AnimationResources {
    pub fn new() -> Self {
        Self {
            skeletons: GenPool::new(),
            clips: GenPool::new(),
            bind_poses: GenPool::new(),
        }
    }

    /// True while no resources are loaded — the per-frame system skips the
    /// whole pass then (zero query cost on scenes without animation).
    pub fn is_empty(&self) -> bool {
        self.skeletons.alive() == 0 && self.clips.alive() == 0 && self.bind_poses.alive() == 0
    }

    /// Deserializes a `.ozz` skeleton archive and allocates its sampling
    /// scratch. Returns `0` (with an engine log line) on a bad archive.
    pub fn skeleton_load(&mut self, bytes: &[u8]) -> u32 {
        let skeleton = match Skeleton::from_bytes(bytes) {
            Ok(skeleton) => skeleton,
            Err(e) => {
                log::error!("[anim] skeleton load failed: {e}");
                return 0;
            }
        };
        self.insert_skeleton(skeleton)
    }

    /// Builds a skeleton at runtime from raw joint data (depth-first parent
    /// indices + SoA rest pose, see `deerpunk_engine_animation::Skeleton`).
    /// Returns `0` (with a log line) on invalid data.
    pub fn skeleton_build(
        &mut self,
        parents: &[i16],
        rest_soa: &[f32],
        names: Option<&[&str]>,
    ) -> u32 {
        let skeleton = match Skeleton::build(parents, rest_soa, names) {
            Ok(skeleton) => skeleton,
            Err(e) => {
                log::error!("[anim] skeleton build failed: {e}");
                return 0;
            }
        };
        self.insert_skeleton(skeleton)
    }

    /// Allocates the per-skeleton sampling scratch and inserts the skeleton
    /// into the pool. Shared by the load and build paths.
    fn insert_skeleton(&mut self, skeleton: Skeleton) -> u32 {
        let sampler = match Sampler::new(&skeleton, SAMPLER_SLOTS) {
            Ok(sampler) => sampler,
            Err(e) => {
                log::error!(
                    "[anim] sampler for {} joints failed: {e}",
                    skeleton.num_joints()
                );
                return 0;
            }
        };
        let joints = skeleton.num_joints();
        let soa = skeleton.num_soa_joints();
        let (pose_target, pose_from, pose_out) =
            match (Pose::new(soa), Pose::new(soa), Pose::new(soa)) {
                (Ok(a), Ok(b), Ok(c)) => (a, b, c),
                (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => {
                    log::error!("[anim] pose allocation for {joints} joints failed: {e}");
                    return 0;
                }
            };
        self.skeletons.insert(SkeletonRuntime {
            skeleton,
            sampler,
            pose_target,
            pose_from,
            pose_out,
            bound_clips: std::collections::HashMap::new(),
            models: Vec::with_capacity(joints),
            palette: Vec::with_capacity(joints),
        })
    }

    /// Deserializes a `.ozz` clip archive. Returns `0` (with a log line) on
    /// a bad archive.
    pub fn animation_load(&mut self, bytes: &[u8]) -> u32 {
        match Animation::from_bytes(bytes) {
            Ok(clip) => self.clips.insert(ClipEntry {
                animation: clip,
                build: None,
            }),
            Err(e) => {
                log::error!("[anim] animation load failed: {e}");
                0
            }
        }
    }

    /// Builds a clip at runtime from raw per-track keyframes (flat 12-f32
    /// records, see `deerpunk_engine_animation::Animation::build`). The raw
    /// keys are retained so [`AnimationResources::clip_for_skeleton`] can
    /// build per-skeleton track-reordered variants. Returns `0` (with a log
    /// line) on invalid data.
    pub fn animation_build(&mut self, duration: f32, track_count: usize, keys: &[f32]) -> u32 {
        match Animation::build(duration, track_count, keys) {
            Ok(clip) => self.clips.insert(ClipEntry {
                animation: clip,
                build: Some(ClipBuild {
                    duration,
                    track_count,
                    keys: keys.to_vec(),
                }),
            }),
            Err(e) => {
                log::error!("[anim] animation build failed: {e}");
                0
            }
        }
    }

    /// Clip handle bound to `skeleton`'s joint order: raw-built clips get a
    /// lazily built variant whose track indices are reordered from the
    /// caller's joint order into ozz's internal order (sampling maps track
    /// `i` → skeleton joint `i`, so an unreordered caller-order clip skins
    /// every joint from a foreign track whenever the caller's array is not
    /// a DFS preorder). Archive-loaded clips bind to themselves. Cached per
    /// skeleton; returns `None` for stale handles.
    pub fn clip_for_skeleton(&mut self, skeleton: u32, clip: u32) -> Option<u32> {
        let caller_to_ozz: Vec<u32> = self
            .skeletons
            .get(skeleton)?
            .skeleton
            .caller_to_ozz()
            .to_vec();
        let joints = caller_to_ozz.len();
        let runtime = self.skeletons.get_mut(skeleton)?;
        if let Some(&bound) = runtime.bound_clips.get(&clip) {
            return Some(bound);
        }
        let bound = match self.clips.get(clip)? {
            ClipEntry {
                animation: _,
                build: None,
            } => clip,
            ClipEntry {
                animation: _,
                build: Some(build),
            } => {
                // Track lane of each key record: raw i32 bits (the C side
                // memcpy's it into an int32).
                let mut keys = build.keys.clone();
                for key in keys.chunks_exact_mut(KEY_ELEMENT_F32) {
                    let track = key[0].to_bits() as i32;
                    if track >= 0 && (track as usize) < joints {
                        key[0] = f32::from_bits(caller_to_ozz[track as usize]);
                    }
                }
                match Animation::build(build.duration, build.track_count, &keys) {
                    Ok(animation) => self.clips.insert(ClipEntry {
                        animation,
                        build: None,
                    }),
                    Err(e) => {
                        log::error!("[anim] clip rebind to skeleton failed: {e}");
                        return None;
                    }
                }
            }
        };
        let runtime = self.skeletons.get_mut(skeleton)?;
        runtime.bound_clips.insert(clip, bound);
        Some(bound)
    }

    /// Stores one skin's inverse-bind matrices (glTF joint-list order,
    /// column-major). Returns `0` for an empty set.
    pub fn bind_set(&mut self, inverse_binds: Vec<Mat4>) -> u32 {
        if inverse_binds.is_empty() {
            return 0;
        }
        self.bind_poses.insert(inverse_binds)
    }

    pub fn skeleton_free(&mut self, handle: u32) {
        self.skeletons.remove(handle);
    }

    pub fn animation_free(&mut self, handle: u32) {
        self.clips.remove(handle);
    }

    pub fn bind_free(&mut self, handle: u32) {
        self.bind_poses.remove(handle);
    }

    /// Index of the first clip in `handles` whose recorded name matches
    /// `name` (case-insensitive), for gamelib clip lookup by name. `-1` when
    /// nothing matches.
    pub fn clip_find(&self, handles: &[u32], name: &str) -> i32 {
        for (index, &handle) in handles.iter().enumerate() {
            if let Some(clip) = self.clips.get(handle) {
                if clip.animation.name().eq_ignore_ascii_case(name) {
                    return index as i32;
                }
            }
        }
        -1
    }

    /// `(skeletons, clips, bind_poses)` live counts — leak diagnostics.
    pub fn pool_counts(&self) -> (usize, usize, usize) {
        (
            self.skeletons.alive(),
            self.clips.alive(),
            self.bind_poses.alive(),
        )
    }
}

// ── Playback math (pure, unit-tested) ──────────────────────────

/// Advances the clip clock by one frame. Returns the new clock (already
/// wrapped per `mode`) and whether playback continues — [`AnimLoopMode::Once`]
/// stops at the clip end.
///
/// `duration` must be positive (the system rejects zero-length clips before
/// calling).
pub fn advance_clock(
    time: f32,
    dt: f32,
    speed: f32,
    duration: f32,
    mode: AnimLoopMode,
) -> (f32, bool) {
    let time = time + dt * speed;
    match mode {
        AnimLoopMode::Loop => (time.rem_euclid(duration), true),
        AnimLoopMode::Once => {
            if time >= duration {
                (duration, false)
            } else {
                (time, true)
            }
        }
        AnimLoopMode::PingPong => {
            // Store the clock wrapped to one back-and-forth period so it
            // cannot drift over hours of play; the sample ratio mirrors this.
            (time.rem_euclid(2.0 * duration), true)
        }
    }
}

/// Unit-interval sample position for a (wrapped) clock.
pub fn clip_ratio(time: f32, duration: f32, mode: AnimLoopMode) -> f32 {
    match mode {
        AnimLoopMode::Loop | AnimLoopMode::Once => time / duration,
        AnimLoopMode::PingPong => {
            let phase = time.rem_euclid(2.0 * duration);
            if phase <= duration {
                phase / duration
            } else {
                (2.0 * duration - phase) / duration
            }
        }
    }
}

/// Ramps a crossfade weight by `dt / duration`, clamped to `1`. Returns the
/// new weight and whether the fade is still running.
pub fn advance_fade(weight: f32, duration: f32, dt: f32) -> (f32, bool) {
    let weight = (weight + dt / duration).min(1.0);
    (weight, weight < 1.0)
}

/// Composes the skinning palette: `out[j] = models[j] × inverse_binds[j]`.
/// All three slices must hold one entry per joint — callers validate.
pub fn compose_palette(models: &[Mat4], inverse_binds: &[Mat4], out: &mut [Mat4]) {
    assert_eq!(
        models.len(),
        inverse_binds.len(),
        "palette compose: model and inverse-bind counts differ"
    );
    assert_eq!(
        models.len(),
        out.len(),
        "palette compose: output size differs"
    );
    for j in 0..models.len() {
        out[j] = models[j] * inverse_binds[j];
    }
}

/// [`compose_palette`] with a caller-order remap for the model matrices.
/// `caller_to_ozz[i]` is the ozz position of caller joint `i`
/// (`Skeleton::caller_to_ozz`): the sampled models are ozz-ordered, the
/// inverse binds and the output palette (what the skinned shader indexes
/// with the mesh's `JOINTS_0`) are caller-ordered.
pub fn compose_palette_remapped(
    models: &[Mat4],
    inverse_binds: &[Mat4],
    caller_to_ozz: &[u32],
    out: &mut [Mat4],
) {
    assert_eq!(
        models.len(),
        inverse_binds.len(),
        "palette compose: model and inverse-bind counts differ"
    );
    assert_eq!(
        models.len(),
        out.len(),
        "palette compose: output size differs"
    );
    assert_eq!(
        models.len(),
        caller_to_ozz.len(),
        "palette compose: remap size differs from joint count"
    );
    for i in 0..out.len() {
        out[i] = models[caller_to_ozz[i] as usize] * inverse_binds[i];
    }
}

/// Applies the additive pose layer ([`PoseOverride`], written by game
/// systems) onto a sampled local pose: for each entry,
/// `local_rotation ← slerp(identity, delta, weight) × local_rotation` — the
/// delta acts in the joint's parent frame, after the clip's local rotation
/// (the usual additive-layer convention). Entries name joints in the
/// game's caller order, the sampled pose lanes are ozz-ordered, so
/// `caller_to_ozz` bridges them. Entries with out-of-range joints, zero
/// weight or non-normalizable deltas are skipped, so a bad game write
/// degrades to "no offset", never to NaN bones.
pub fn apply_pose_overrides(
    pose: &mut Pose,
    joints: usize,
    overrides: &PoseOverride,
    caller_to_ozz: &[u32],
) {
    let count = (overrides.count as usize).min(POSE_OVERRIDE_MAX);
    if count == 0 {
        return;
    }
    assert_eq!(
        caller_to_ozz.len(),
        joints,
        "pose override: remap size differs from joint count"
    );
    let data = pose.as_mut_f32();
    for entry in &overrides.entries[..count] {
        let weight = entry.weight.clamp(0.0, 1.0);
        let bone = entry.bone as usize;
        if weight <= 0.0 || bone >= joints {
            continue;
        }
        // glam has no `Quat::try_normalize`; a non-unit delta (zero or
        // garbage) is skipped instead of poisoning the pose with NaNs.
        if entry.rotation.length_squared() < 1e-8 {
            continue;
        }
        let delta = entry.rotation.normalize();
        let Some(base) = get_joint_rotation(data, caller_to_ozz[bone] as usize) else {
            continue;
        };
        let rotated = Quat::IDENTITY.slerp(delta, weight) * Quat::from_array(base);
        set_joint_rotation(data, caller_to_ozz[bone] as usize, rotated.normalize().to_array());
    }
}

// ── The per-frame system ───────────────────────────────────────

/// System-owned bookkeeping: the prepared query and the warning throttle.
#[derive(Default)]
pub struct AnimationSystemState {
    query: Option<QueryId>,
    last_warn: Option<Instant>,
}

/// Samples every [`AnimationPlayer`] that has resources and writes its bone
/// palette. Runs after the gamelib tick so gamelib-set state is current,
/// before the render extract reads the pools.
///
/// The query is `AnimationPlayer + SkinnedMesh3D + ?PoseOverride`: an entity
/// with an additive layer gets it blended onto the sampled local rotations
/// (see [`apply_pose_overrides`]); without the component the sample is
/// untouched.
///
/// Clocks advance only while `playing`; a paused player is still evaluated
/// at its frozen clock, so a seek (or any gamelib write of `time` / `clip`)
/// shows up on the next frame and a held palette stays on its pose.
pub fn run_animation_system(
    world: &mut World,
    anim: &mut AnimationResources,
    bones: &mut BoneBufferPool,
    state: &mut AnimationSystemState,
    dt: f32,
) {
    if anim.is_empty() {
        return;
    }
    let query = *state.query.get_or_insert_with(|| {
        // Register the component names (idempotent) before the DSL query
        // resolves them; `PoseOverride` is the optional additive layer.
        let _ = world.component_init::<AnimationPlayer>();
        let _ = world.component_init::<SkinnedMesh3D>();
        let _ = world.component_init::<PoseOverride>();
        world.query_prepare("AnimationPlayer, SkinnedMesh3D, ?PoseOverride")
    });
    let Some(batches) = world.query_batches(query) else {
        return;
    };
    for batch in batches {
        if batch.count == 0 || batch.columns.len() < 2 {
            continue;
        }
        // SAFETY: both query terms are component-id terms on the entity
        // itself, so each column is `count` contiguous component values.
        // Players are mutated in place (clocks / fade state); no component
        // is added or removed during iteration.
        let players = unsafe {
            std::slice::from_raw_parts_mut(batch.columns[0] as *mut AnimationPlayer, batch.count)
        };
        let skinned = unsafe {
            std::slice::from_raw_parts(batch.columns[1] as *const SkinnedMesh3D, batch.count)
        };
        // Optional `?PoseOverride` term: the column pointer is null for
        // tables without the additive layer.
        let overrides = batch.columns.get(2).and_then(|&p| {
            (!p.is_null()).then(|| unsafe {
                std::slice::from_raw_parts(p as *const PoseOverride, batch.count)
            })
        });
        for i in 0..batch.count {
            let player = &mut players[i];
            if !player.has_resources() {
                continue;
            }
            let mode = AnimLoopMode::from_u8(player.loop_mode);
            let clip_index = player.clip as usize;
            if clip_index >= player.clip_count as usize {
                warn_throttled(state, "clip index out of range; skipping entity");
                continue;
            }
            let clip_handle = player.clips[clip_index];
            let Some(clip) = anim.clips.get(clip_handle) else {
                warn_throttled(state, "stale clip handle; skipping entity");
                continue;
            };
            let duration = clip.animation.duration();
            if duration <= 0.0 {
                continue;
            }
            let playing = player.playing != 0;
            if playing {
                let (new_time, still_playing) =
                    advance_clock(player.time, dt, player.speed, duration, mode);
                player.time = new_time;
                player.playing = still_playing as u8;
            }

            // Crossfade bookkeeping: advance the outgoing clip's clock and
            // the blend weight; a fade that completed (or lost its source)
            // clears itself, leaving the pure target clip. A pause freezes
            // the fade together with the clock.
            let fade_from_handle = if playing && player.fade_active() {
                let from_index = player.fade_from_clip as usize;
                let from_handle = if from_index < player.clip_count as usize {
                    player.clips[from_index]
                } else {
                    0
                };
                let from_duration = anim
                    .clips
                    .get(from_handle)
                    .map(|clip| clip.animation.duration())
                    .unwrap_or(0.0);
                if from_duration <= 0.0 {
                    player.fade_duration = 0.0;
                    player.fade_weight = 0.0;
                    None
                } else {
                    let (from_time, _) =
                        advance_clock(player.fade_from_time, dt, player.speed, from_duration, mode);
                    player.fade_from_time = from_time;
                    let (weight, still) =
                        advance_fade(player.fade_weight, player.fade_duration, dt);
                    player.fade_weight = weight;
                    if still {
                        Some(from_handle)
                    } else {
                        player.fade_duration = 0.0;
                        player.fade_weight = 0.0;
                        None
                    }
                }
            } else {
                None
            };

            let palette_handle = skinned[i].bone_buffer;
            let joint_count_expected = bones
                .matrices(BoneBufferHandle(palette_handle))
                .map(|slot| slot.len());
            let joints = match anim.skeletons.get(player.skeleton) {
                Some(runtime) => {
                    let joints = runtime.skeleton.num_joints();
                    if joint_count_expected != Some(joints) {
                        warn_throttled(
                            state,
                            "bone palette size differs from the skeleton joint count; skipping entity",
                        );
                        continue;
                    }
                    joints
                }
                None => {
                    warn_throttled(state, "stale skeleton handle; skipping entity");
                    continue;
                }
            };
            let binds_ok = anim
                .bind_poses
                .get(player.bind_pose)
                .is_some_and(|binds| binds.len() == joints);
            if !binds_ok {
                warn_throttled(
                    state,
                    "stale bind-pose handle or count differs from the skeleton joint count; skipping entity",
                );
                continue;
            }

            // Bind both clips to the skeleton's joint order (lazily built
            // variants with the caller-order track indices reordered into
            // ozz's internal order — see `clip_for_skeleton`).
            let bound_target = anim.clip_for_skeleton(player.skeleton, clip_handle);
            let bound_fade = fade_from_handle
                .and_then(|from_handle| anim.clip_for_skeleton(player.skeleton, from_handle));
            let Some(clip) = bound_target.and_then(|bound| anim.clips.get(bound)) else {
                warn_throttled(state, "clip rebind to skeleton failed; skipping entity");
                continue;
            };

            let Some(runtime) = anim.skeletons.get_mut(player.skeleton) else {
                warn_throttled(state, "stale skeleton handle; skipping entity");
                continue;
            };
            let Some(binds) = anim.bind_poses.get(player.bind_pose) else {
                warn_throttled(state, "stale bind-pose handle; skipping entity");
                continue;
            };

            let ratio = clip_ratio(player.time, duration, mode);
            if runtime
                .sampler
                .sample_into(player.clip as usize, &clip.animation, ratio, &mut runtime.pose_target)
                .is_err()
            {
                continue;
            }
            let out_pose = match fade_from_handle {
                None => {
                    // Additive game layer on the target sample, before world
                    // composition. No component on the entity → untouched.
                    if let Some(over) = overrides {
                        apply_pose_overrides(
                            &mut runtime.pose_target,
                            joints,
                            &over[i],
                            runtime.skeleton.caller_to_ozz(),
                        );
                    }
                    &runtime.pose_target
                }
                Some(from_handle) => {
                    let from_ratio = clip_ratio(
                        player.fade_from_time,
                        anim.clips
                            .get(from_handle)
                            .map(|clip| clip.animation.duration())
                            .unwrap_or(1.0),
                        mode,
                    );
                    let Some(from_clip) = bound_fade.and_then(|bound| anim.clips.get(bound)) else {
                        continue;
                    };
                    if runtime
                        .sampler
                        .sample_into(
                            player.fade_from_clip as usize,
                            &from_clip.animation,
                            from_ratio,
                            &mut runtime.pose_from,
                        )
                        .is_err()
                    {
                        continue;
                    }
                    let weight = player.fade_weight;
                    if blend(
                        &runtime.skeleton,
                        &[
                            (&runtime.pose_target, weight),
                            (&runtime.pose_from, 1.0 - weight),
                        ],
                        &mut runtime.pose_out,
                    )
                    .is_err()
                    {
                        continue;
                    }
                    if let Some(over) = overrides {
                        apply_pose_overrides(
                            &mut runtime.pose_out,
                            joints,
                            &over[i],
                            runtime.skeleton.caller_to_ozz(),
                        );
                    }
                    &runtime.pose_out
                }
            };
            if runtime.models.len() != joints {
                runtime.models.resize(joints, Mat4::ZERO);
            }
            if local_to_model(&runtime.skeleton, out_pose, &mut runtime.models).is_err() {
                continue;
            }
            if runtime.palette.len() != joints {
                runtime.palette.resize(joints, Mat4::ZERO);
            }
            compose_palette_remapped(
                &runtime.models,
                binds,
                runtime.skeleton.caller_to_ozz(),
                &mut runtime.palette,
            );
            bones.write(BoneBufferHandle(palette_handle), &runtime.palette);
        }
    }
}

fn warn_throttled(state: &mut AnimationSystemState, message: &str) {
    let now = Instant::now();
    let suppressed = match state.last_warn {
        Some(prev) => now.duration_since(prev) < WARN_INTERVAL,
        None => false,
    };
    if !suppressed {
        state.last_warn = Some(now);
        log::warn!("[anim] {message}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(name: &str) -> Vec<u8> {
        std::fs::read(format!(
            "{}/../engine-animation/tests/data/{}",
            env!("CARGO_MANIFEST_DIR"),
            name
        ))
        .expect("engine-animation test fixture must exist")
    }

    // ── clock modes ──

    #[test]
    fn loop_mode_wraps() {
        let (t, playing) = advance_clock(0.9, 0.2, 1.0, 1.0, AnimLoopMode::Loop);
        assert!((t - 0.1).abs() < 1e-6);
        assert!(playing);
        // Negative speed wraps below zero too.
        let (t, _) = advance_clock(0.1, 0.2, -1.0, 1.0, AnimLoopMode::Loop);
        assert!((t - 0.9).abs() < 1e-6);
    }

    #[test]
    fn once_mode_clamps_and_stops() {
        let (t, playing) = advance_clock(0.95, 0.2, 1.0, 1.0, AnimLoopMode::Once);
        assert_eq!(t, 1.0);
        assert!(!playing, "Once stops at the clip end");
        let (t, playing) = advance_clock(0.5, 0.2, 1.0, 1.0, AnimLoopMode::Once);
        assert!((t - 0.7).abs() < 1e-6);
        assert!(playing);
    }

    #[test]
    fn pingpong_mode_stays_in_period() {
        let duration = 1.0;
        // Forward past the end folds back towards 0.
        let (t, _) = advance_clock(0.9, 0.2, 1.0, duration, AnimLoopMode::PingPong);
        assert!((t - 1.1).abs() < 1e-6);
        assert!((clip_ratio(t, duration, AnimLoopMode::PingPong) - 0.9).abs() < 1e-6);
        // Way past the period wraps and folds again.
        let (t, _) = advance_clock(0.5, 2.0, 1.0, duration, AnimLoopMode::PingPong);
        assert!((t - 0.5).abs() < 1e-6);
        assert!((clip_ratio(t, duration, AnimLoopMode::PingPong) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn ratio_maps_the_unit_interval() {
        let mode = AnimLoopMode::Loop;
        assert_eq!(clip_ratio(0.0, 2.0, mode), 0.0);
        assert_eq!(clip_ratio(1.0, 2.0, mode), 0.5);
        assert_eq!(clip_ratio(2.0, 2.0, mode), 1.0);
    }

    // ── fade ramp ──

    #[test]
    fn fade_ramps_linearly_and_terminates() {
        let mut weight = 0.0f32;
        let mut active = true;
        let mut frames = 0;
        while active {
            let (w, a) = advance_fade(weight, 0.3, 0.1);
            weight = w;
            active = a;
            frames += 1;
            assert!(frames < 10, "fade must terminate");
        }
        assert_eq!(weight, 1.0, "fade ends exactly on the target clip");
        // Halfway through a 0.3 s fade after 0.15 s.
        let (w, active) = advance_fade(0.0, 0.3, 0.15);
        assert!((w - 0.5).abs() < 1e-6);
        assert!(active);
    }

    // ── palette composition ──

    #[test]
    fn palette_composes_pose_times_inverse_bind() {
        // Two hand-built joints: at the bind pose (model = inverse_bind⁻¹)
        // the palette must be identity; moving a joint translates its
        // palette entry by the same delta — the skinning contract the shader
        // relies on.
        let bind = [
            Mat4::from_translation(glam::Vec3::new(1.0, 0.0, 0.0)),
            Mat4::from_translation(glam::Vec3::new(2.0, 0.0, 0.0)),
        ];
        let inverse: Vec<Mat4> = bind.iter().map(|m| m.inverse()).collect();
        let mut palette = [Mat4::ZERO; 2];
        compose_palette(&bind, &inverse, &mut palette);
        for joint in palette {
            assert!(
                joint.abs_diff_eq(Mat4::IDENTITY, 1e-5),
                "bind pose × inverse bind must be identity: {joint}"
            );
        }
        let moved = [
            Mat4::from_translation(glam::Vec3::new(1.0, 1.0, 0.0)),
            Mat4::from_translation(glam::Vec3::new(2.0, 0.0, 1.0)),
        ];
        compose_palette(&moved, &inverse, &mut palette);
        assert!(
            palette[0]
                .w_axis
                .truncate()
                .abs_diff_eq(glam::Vec3::new(0.0, 1.0, 0.0), 1e-5),
            "palette[j] = pose[j] × inverse_bind[j], got {}",
            palette[0]
        );
        assert!(palette[1]
            .w_axis
            .truncate()
            .abs_diff_eq(glam::Vec3::new(0.0, 0.0, 1.0), 1e-5));
    }

    // ── handle validation ──

    #[test]
    fn zero_and_stale_handles_are_invalid() {
        let mut pool: GenPool<u32> = GenPool::new();
        assert_eq!(
            pool.insert(1),
            0x0001_0000,
            "first handle: generation 1, index 0"
        );
        assert_eq!(pool.get(0), None, "the all-zero handle is never valid");
        let stale = pool.insert(2);
        assert!(pool.remove(stale).is_some());
        assert_eq!(pool.get(stale), None, "removed handle is dead");
        let reused = pool.insert(3);
        assert_eq!(
            pool.get(stale),
            None,
            "a stale handle must not match the reused slot"
        );
        assert_eq!(pool.get(reused), Some(&3));
        assert_eq!(pool.alive(), 2);
    }

    #[test]
    fn freeing_twice_is_a_noop() {
        let mut pool: GenPool<u32> = GenPool::new();
        let h = pool.insert(1);
        assert!(pool.remove(h).is_some());
        assert_eq!(
            pool.remove(h),
            None,
            "double free must not corrupt the pool"
        );
        assert_eq!(pool.alive(), 0);
    }

    // ── end-to-end against the ozz fixtures ──

    #[test]
    fn fox_pipeline_samples_and_composes_a_finite_palette() {
        let mut anim = AnimationResources::new();
        let skeleton = anim.skeleton_load(&data("fox_skeleton.ozz"));
        assert_ne!(skeleton, 0);
        let walk = anim.animation_load(&data("fox_walk.ozz"));
        assert_ne!(walk, 0);
        assert_eq!(
            anim.clip_find(&[walk], "WALK"),
            0,
            "clip names match case-insensitively"
        );
        assert_eq!(anim.clip_find(&[walk], "run"), -1);

        let joints = anim.skeletons.get(skeleton).unwrap().skeleton.num_joints();
        let identity_binds = vec![Mat4::IDENTITY; joints];
        let binds = anim.bind_set(identity_binds.clone());
        assert_ne!(binds, 0);

        let mut player = AnimationPlayer::new(skeleton, binds, &[walk]);
        player.playing = 1;
        player.time = 0.35;

        let duration = anim.clips.get(walk).unwrap().animation.duration();
        let ratio = clip_ratio(player.time, duration, AnimLoopMode::Loop);
        let mut palette;
        {
            let runtime = anim.skeletons.get_mut(skeleton).unwrap();
            let clip = anim.clips.get(walk).unwrap();
            runtime
                .sampler
                .sample_into(0, &clip.animation, ratio, &mut runtime.pose_target)
                .expect("sample succeeds");
            runtime.models.resize(joints, Mat4::ZERO);
            local_to_model(&runtime.skeleton, &runtime.pose_target, &mut runtime.models)
                .expect("local_to_model succeeds");
            palette = vec![Mat4::ZERO; joints];
            compose_palette(&runtime.models, &identity_binds, &mut palette);
        }
        assert_eq!(palette.len(), joints);
        // With identity inverse binds the palette equals the raw model
        // matrices: finite, and the walk pose at 0.35 s is off the bind pose.
        assert!(
            palette.iter().all(|m| m.is_finite()),
            "palette entries must be finite"
        );
        assert!(
            palette.iter().any(|m| !m.abs_diff_eq(Mat4::IDENTITY, 1e-4)),
            "a walk pose mid-clip must differ from the bind pose"
        );
    }

    // ── the per-frame system ──

    #[test]
    fn paused_player_is_evaluated_at_its_clock() {
        let mut anim = AnimationResources::new();
        let skeleton = anim.skeleton_load(&data("fox_skeleton.ozz"));
        let walk = anim.animation_load(&data("fox_walk.ozz"));
        let joints = anim.skeletons.get(skeleton).unwrap().skeleton.num_joints();
        let binds = anim.bind_set(vec![Mat4::IDENTITY; joints]);

        let mut world = World::new();
        let player_id = world.component_init::<AnimationPlayer>();
        let skinned_id = world.component_init::<SkinnedMesh3D>();
        let mut bones = BoneBufferPool::new();
        let bone_buffer = bones.alloc(joints);
        let entity = world.spawn();
        // Left paused on a walk pose that is off the bind pose.
        let mut player = AnimationPlayer::new(skeleton, binds, &[walk]);
        player.time = 0.35;
        world.set(entity, player_id, player);
        world.set(
            entity,
            skinned_id,
            SkinnedMesh3D {
                bone_buffer: bone_buffer.0,
                ..SkinnedMesh3D::default()
            },
        );

        let mut state = AnimationSystemState::default();
        run_animation_system(&mut world, &mut anim, &mut bones, &mut state, 0.016);
        let first: Vec<Mat4> = bones
            .matrices(bone_buffer)
            .expect("allocated palette")
            .to_vec();
        assert!(
            first.iter().any(|m| !m.abs_diff_eq(Mat4::IDENTITY, 1e-4)),
            "a paused player must still write the pose at its clock"
        );

        // A paused clock does not move: the next frame writes the same palette.
        run_animation_system(&mut world, &mut anim, &mut bones, &mut state, 0.016);
        assert_eq!(bones.matrices(bone_buffer).unwrap(), &first[..]);

        // A seek written from outside (a console command, a gamelib) shows up
        // on the next frame without touching `playing`.
        let mut sought: AnimationPlayer = world.get(entity, player_id).unwrap();
        assert_eq!(sought.playing, 0, "the player stays paused");
        sought.time = 0.6;
        world.set(entity, player_id, sought);
        run_animation_system(&mut world, &mut anim, &mut bones, &mut state, 0.016);
        assert_ne!(bones.matrices(bone_buffer).unwrap(), &first[..]);

        // Playing advances the clock.
        let mut playing: AnimationPlayer = world.get(entity, player_id).unwrap();
        playing.playing = 1;
        world.set(entity, player_id, playing);
        run_animation_system(&mut world, &mut anim, &mut bones, &mut state, 0.016);
        let after: AnimationPlayer = world.get(entity, player_id).unwrap();
        assert!(
            (after.time - 0.616).abs() < 1e-5,
            "clock advanced by dt, got {}",
            after.time
        );
    }

    #[test]
    fn fade_blends_then_lands_on_the_target_clip() {
        let mut anim = AnimationResources::new();
        let skeleton = anim.skeleton_load(&data("fox_skeleton.ozz"));
        let walk = anim.animation_load(&data("fox_walk.ozz"));
        let run = anim.animation_load(&data("fox_run.ozz"));
        let joints = anim.skeletons.get(skeleton).unwrap().skeleton.num_joints();
        let binds = anim.bind_set(vec![Mat4::IDENTITY; joints]);

        let mut world = World::new();
        let player_id = world.component_init::<AnimationPlayer>();
        let skinned_id = world.component_init::<SkinnedMesh3D>();
        let mut bones = BoneBufferPool::new();
        let mut spawn = |time: f32, fading: bool| {
            let bone_buffer = bones.alloc(joints);
            let entity = world.spawn();
            let mut player = AnimationPlayer::new(skeleton, binds, &[walk, run]);
            player.clip = 1;
            player.time = time;
            player.playing = 1;
            if fading {
                // What `anim fade run 0.3` writes: outgoing walk at 0.30 s,
                // incoming run from its first frame.
                player.fade_from_clip = 0;
                player.fade_from_time = 0.30;
                player.fade_duration = 0.3;
            }
            world.set(entity, player_id, player);
            world.set(
                entity,
                skinned_id,
                SkinnedMesh3D {
                    bone_buffer: bone_buffer.0,
                    ..SkinnedMesh3D::default()
                },
            );
            (entity, bone_buffer)
        };
        let (fading, fading_palette) = spawn(0.0, true);
        let (plain, plain_palette) = spawn(0.0, false);

        let mut state = AnimationSystemState::default();
        run_animation_system(&mut world, &mut anim, &mut bones, &mut state, 0.04);
        let mid: AnimationPlayer = world.get(fading, player_id).unwrap();
        assert!((mid.fade_weight - 0.04 / 0.3).abs() < 1e-6);
        assert_eq!(mid.fade_duration, 0.3, "the fade is still running");
        assert_ne!(
            bones.matrices(fading_palette).unwrap(),
            bones.matrices(plain_palette).unwrap(),
            "mid-fade palette is a blend, not the plain target"
        );

        // 0.3 s is over: the fade clears itself and both play the same run.
        for _ in 0..7 {
            run_animation_system(&mut world, &mut anim, &mut bones, &mut state, 0.04);
        }
        let done: AnimationPlayer = world.get(fading, player_id).unwrap();
        assert_eq!(done.fade_duration, 0.0, "fade cleared after its duration");
        assert_eq!(done.playing, 1, "the target clip keeps playing");
        assert_eq!(
            bones.matrices(fading_palette).unwrap(),
            bones.matrices(plain_palette).unwrap()
        );
    }

    // ── additive pose overrides ──

    /// A fresh pose buffer is all-zero (rotation w = 0, not a unit
    /// quaternion), so the pure tests seed identity rotations explicitly.
    fn identity_pose(soa_count: usize) -> Pose {
        let mut pose = Pose::new(soa_count).expect("pose allocation");
        let data = pose.as_mut_f32();
        for joint in 0..soa_count * 4 {
            set_joint_rotation(data, joint, [0.0, 0.0, 0.0, 1.0]);
        }
        pose
    }

    #[test]
    fn pose_override_rotates_only_the_target_joint() {
        let mut pose = identity_pose(2); // 8 joint slots
        let delta = Quat::from_axis_angle(glam::Vec3::Z, 90f32.to_radians());
        let mut overrides = PoseOverride::default();
        assert!(overrides.push(1, delta, 1.0));

        apply_pose_overrides(&mut pose, 8, &overrides, &(0..8).collect::<Vec<u32>>());

        let data = pose.as_f32();
        assert_eq!(get_joint_rotation(data, 0), Some([0.0, 0.0, 0.0, 1.0]));
        let got = Quat::from_array(get_joint_rotation(data, 1).unwrap());
        assert!(
            got.abs_diff_eq(delta, 1e-5),
            "joint 1 must equal the delta, got {got:?}"
        );
        // Neighbouring lanes of the same SoA element stay untouched.
        assert_eq!(get_joint_rotation(data, 2), Some([0.0, 0.0, 0.0, 1.0]));
        assert_eq!(get_joint_rotation(data, 4), Some([0.0, 0.0, 0.0, 1.0]));
    }

    #[test]
    fn pose_override_weights_and_bad_entries_are_safe() {
        let mut pose = identity_pose(1); // 4 joint slots
        let delta = Quat::from_axis_angle(glam::Vec3::Y, 60f32.to_radians());
        let mut overrides = PoseOverride::default();
        assert!(overrides.push(0, delta, 0.0)); // zero weight → no-op
        assert!(overrides.push(1, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0), 1.0)); // garbage → skipped
        assert!(overrides.push(2, delta, 0.5)); // half-weight slerp
        assert!(overrides.push(99, delta, 1.0)); // out of range → skipped
        assert!(overrides.push(3, delta, 1.0)); // full weight

        apply_pose_overrides(&mut pose, 4, &overrides, &(0..4).collect::<Vec<u32>>());

        let data = pose.as_f32();
        assert_eq!(get_joint_rotation(data, 0), Some([0.0, 0.0, 0.0, 1.0]));
        assert_eq!(get_joint_rotation(data, 1), Some([0.0, 0.0, 0.0, 1.0]));
        let half = Quat::from_array(get_joint_rotation(data, 2).unwrap());
        assert!(
            half.abs_diff_eq(Quat::IDENTITY.slerp(delta, 0.5), 1e-5),
            "half weight = slerp from identity, got {half:?}"
        );
        assert!((half.length() - 1.0).abs() < 1e-5, "result stays unit");
        let full = Quat::from_array(get_joint_rotation(data, 3).unwrap());
        assert!(full.abs_diff_eq(delta, 1e-5));
    }

    #[test]
    fn system_without_override_samples_unchanged() {
        let mut anim = AnimationResources::new();
        let skeleton = anim.skeleton_load(&data("fox_skeleton.ozz"));
        assert_ne!(skeleton, 0);
        let walk = anim.animation_load(&data("fox_walk.ozz"));
        let joints = anim.skeletons.get(skeleton).unwrap().skeleton.num_joints();
        let binds = anim.bind_set(vec![Mat4::IDENTITY; joints]);

        let mut world = World::new();
        let player_id = world.component_init::<AnimationPlayer>();
        let skinned_id = world.component_init::<SkinnedMesh3D>();
        let mut bones = BoneBufferPool::new();
        let bone_buffer = bones.alloc(joints);
        let entity = world.spawn();
        let mut player = AnimationPlayer::new(skeleton, binds, &[walk]);
        player.time = 0.35;
        world.set(entity, player_id, player);
        world.set(
            entity,
            skinned_id,
            SkinnedMesh3D {
                bone_buffer: bone_buffer.0,
                ..SkinnedMesh3D::default()
            },
        );

        // Expected palette: the plain pipeline, exactly as before the
        // additive layer existed.
        let expected: Vec<Mat4> = {
            let runtime = anim.skeletons.get_mut(skeleton).unwrap();
            let clip = anim.clips.get(walk).unwrap();
            let ratio = clip_ratio(0.35, clip.animation.duration(), AnimLoopMode::Loop);
            runtime
                .sampler
                .sample_into(0, &clip.animation, ratio, &mut runtime.pose_target)
                .expect("sample succeeds");
            runtime.models.clear();
            runtime.models.resize(joints, Mat4::ZERO);
            local_to_model(&runtime.skeleton, &runtime.pose_target, &mut runtime.models)
                .expect("local_to_model succeeds");
            let identity_binds = vec![Mat4::IDENTITY; joints];
            let mut palette = vec![Mat4::ZERO; joints];
            compose_palette(&runtime.models, &identity_binds, &mut palette);
            palette
        };

        let mut state = AnimationSystemState::default();
        run_animation_system(&mut world, &mut anim, &mut bones, &mut state, 0.016);
        assert_eq!(
            bones.matrices(bone_buffer).unwrap(),
            &expected[..],
            "no PoseOverride on the entity must leave the sample untouched"
        );
    }

    #[test]
    fn system_applies_the_override_layer() {
        let mut anim = AnimationResources::new();
        let skeleton = anim.skeleton_load(&data("fox_skeleton.ozz"));
        let walk = anim.animation_load(&data("fox_walk.ozz"));
        let joints = anim.skeletons.get(skeleton).unwrap().skeleton.num_joints();
        let binds = anim.bind_set(vec![Mat4::IDENTITY; joints]);
        let mut overrides = PoseOverride::default();
        let delta = Quat::from_axis_angle(glam::Vec3::Z, 90f32.to_radians());
        assert!(overrides.push(0, delta, 1.0));

        let mut world = World::new();
        let player_id = world.component_init::<AnimationPlayer>();
        let skinned_id = world.component_init::<SkinnedMesh3D>();
        let pose_override_id = world.component_init::<PoseOverride>();
        let mut bones = BoneBufferPool::new();
        let mut spawn = |with_override: bool| {
            let bone_buffer = bones.alloc(joints);
            let entity = world.spawn();
            let mut player = AnimationPlayer::new(skeleton, binds, &[walk]);
            player.time = 0.35;
            world.set(entity, player_id, player);
            world.set(
                entity,
                skinned_id,
                SkinnedMesh3D {
                    bone_buffer: bone_buffer.0,
                    ..SkinnedMesh3D::default()
                },
            );
            if with_override {
                world.set(entity, pose_override_id, overrides);
            }
            bone_buffer
        };
        let plain = spawn(false);
        let over = spawn(true);

        let mut state = AnimationSystemState::default();
        run_animation_system(&mut world, &mut anim, &mut bones, &mut state, 0.016);

        let plain_palette = bones.matrices(plain).unwrap().to_vec();
        let over_palette = bones.matrices(over).unwrap();
        assert!(
            over_palette.iter().all(|m| m.is_finite()),
            "the override layer must not produce NaN bones"
        );
        assert_ne!(
            over_palette, &plain_palette[..],
            "a 90° root override must change the pose"
        );
    }

    /// The tangle regression: a skeleton built in a topological joint order
    /// that is NOT a DFS preorder (a sibling's subtree continues after the
    /// next sibling starts — every branchy MDL rig, e.g. humanoid `Bip01`
    /// tables). ozz stores joints in its own DFS order, so without the
    /// caller→ozz remap the palette (ozz order) misbinds against the mesh's
    /// `JOINTS_0` (caller order) and coherent mesh parts land on foreign
    /// bones. The system's palette must stay caller-ordered.
    #[test]
    fn system_keeps_caller_joint_order_for_non_preorder_skeletons() {
        // File order: 0 root, 1 child(0), 2 child(0), 3 child(1), 4 child(3),
        // 5 child(2) — topological, but ozz's DFS preorder is 0,1,3,4,2,5.
        let parents: Vec<i16> = vec![-1, 0, 0, 1, 3, 2];
        let rest_soa = {
            let mut soa = vec![0.0f32; 2 * 40];
            for e in 0..2 {
                for lane in 0..4 {
                    soa[e * 40 + 24 + lane] = 1.0; // rotation w
                    soa[e * 40 + 28 + lane] = 1.0; // scale x
                    soa[e * 40 + 32 + lane] = 1.0; // scale y
                    soa[e * 40 + 36 + lane] = 1.0; // scale z
                }
            }
            soa
        };
        let mut anim = AnimationResources::new();
        let skeleton = anim.skeleton_build(&parents, &rest_soa, None);
        assert_ne!(skeleton, 0);

        // The permutation the bug is about: caller 2 → ozz 4, caller 3 →
        // ozz 2, caller 4 → ozz 3.
        {
            let runtime = anim.skeletons.get(skeleton).unwrap();
            assert_eq!(
                runtime.skeleton.caller_to_ozz(),
                &[0, 1, 4, 2, 3, 5],
                "caller order must map onto ozz's DFS preorder"
            );
        }

        // One clip rotating caller joint 2 (a root's child) by ~0.3 rad; all
        // other tracks constant identity. 12 f32 per key.
        let mut keys = Vec::new();
        for track in 0..6i32 {
            let angle: f32 = if track == 2 { 0.3 } else { 0.0 };
            keys.extend_from_slice(&[
                f32::from_bits(track as u32),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                (angle * 0.5).sin(),
                (angle * 0.5).cos(),
                1.0,
                1.0,
                1.0,
            ]);
        }
        let clip = anim.animation_build(1.0, 6, &keys);
        assert_ne!(clip, 0);
        let binds = anim.bind_set(vec![Mat4::IDENTITY; 6]);
        assert_ne!(binds, 0);

        let mut world = World::new();
        let player_id = world.component_init::<AnimationPlayer>();
        let skinned_id = world.component_init::<SkinnedMesh3D>();
        let mut bones = BoneBufferPool::new();
        let bone_buffer = bones.alloc(6);
        let entity = world.spawn();
        let mut player = AnimationPlayer::new(skeleton, binds, &[clip]);
        player.playing = 1;
        player.time = 0.5;
        world.set(entity, player_id, player);
        world.set(
            entity,
            skinned_id,
            SkinnedMesh3D {
                bone_buffer: bone_buffer.0,
                ..SkinnedMesh3D::default()
            },
        );

        let mut state = AnimationSystemState::default();
        run_animation_system(&mut world, &mut anim, &mut bones, &mut state, 0.016);

        // Caller-order expectations: locals are identity everywhere except
        // caller joint 2 (rotation R), so caller models are [I, I, R, I, I, R]
        // (5 hangs under 2). Without the remap, the rotated matrix lands at
        // the wrong palette entries (e.g. ozz position 4 holds R, so an
        // unreordered clip makes ozz joint 4 = caller 2 spin — but ozz
        // joint 4 IS caller 2 only because the remap reordered the tracks).
        let rotated = Mat4::from_rotation_z(0.3);
        let identity = Mat4::IDENTITY;
        let expected = [identity, identity, rotated, identity, identity, rotated];
        let palette = bones.matrices(bone_buffer).unwrap();
        assert_eq!(palette.len(), 6);
        for (i, (m, want)) in palette.iter().zip(expected).enumerate() {
            assert!(
                m.abs_diff_eq(want, 5e-3),
                "palette[{i}] must be the caller joint's model matrix: got {m:?}, want {want:?}"
            );
        }
    }

    /// The studio shape end to end: a 40-joint chain built from raw data
    /// (the `v1:anim:skeleton_build` / `animation_build` path), 99 clips, and
    /// the active clip at sampler slot 37 — past the old 8-slot cap. The
    /// system's palette must equal the hand-composed pose ∘ inverse-bind.
    #[test]
    fn system_composes_palette_for_big_skeleton_and_slot_past_eight() {
        const JOINTS: usize = 40;
        const CLIPS: usize = 99;
        const ACTIVE: u8 = 37;
        const ROOT_ANGLE: f32 = 0.37;

        let mut parents = vec![-1i16];
        parents.extend((1..JOINTS as i16).map(|i| i - 1));
        // Identity locals for every joint, SoA layout (10 elements × 40 f32):
        // translation 0, rotation (0,0,0,1), scale 1.
        let mut rest_soa = vec![0.0f32; (JOINTS + 3) / 4 * 40];
        for soa in 0..(JOINTS + 3) / 4 {
            let base = soa * 40;
            for lane in 0..4 {
                rest_soa[base + 12 + 3 * 4 + lane] = 1.0; // rotation w
                rest_soa[base + 28 + 2 * 4 + lane] = 1.0; // scale z
            }
        }
        let mut anim = AnimationResources::new();
        let skeleton = anim.skeleton_build(&parents, &rest_soa, None);
        assert_ne!(skeleton, 0, "raw skeleton build succeeds");
        assert_eq!(
            anim.skeletons.get(skeleton).unwrap().skeleton.num_joints(),
            JOINTS
        );

        // Every clip: track 0 constantly rotated by `k × 0.01` rad around Z,
        // every other track a constant identity local. 12 f32 per key.
        let mut clip_handles = [0u32; CLIPS];
        for (k, handle) in clip_handles.iter_mut().enumerate() {
            let mut keys = Vec::with_capacity(JOINTS * 12);
            for track in 0..JOINTS as i32 {
                let angle = if track == 0 { k as f32 * 0.01 } else { 0.0 };
                keys.extend_from_slice(&[
                    f32::from_bits(track as u32), // track, read back as i32
                    0.0, // time
                    0.0,
                    0.0,
                    0.0, // translation
                    0.0,
                    0.0,
                    (angle * 0.5).sin(),
                    (angle * 0.5).cos(), // rotation z-only
                    1.0,
                    1.0,
                    1.0, // scale
                ]);
            }
            *handle = anim.animation_build(1.0, JOINTS, &keys);
            assert_ne!(*handle, 0, "clip {k} builds");
        }

        let binds = anim.bind_set(vec![Mat4::IDENTITY; JOINTS]);
        assert_ne!(binds, 0);
        let mut world = World::new();
        let player_id = world.component_init::<AnimationPlayer>();
        let skinned_id = world.component_init::<SkinnedMesh3D>();
        let mut bones = BoneBufferPool::new();
        let bone_buffer = bones.alloc(JOINTS);
        let entity = world.spawn();
        let mut player = AnimationPlayer::new(skeleton, binds, &clip_handles);
        player.clip = ACTIVE;
        player.clip_count = CLIPS as u8;
        player.playing = 1;
        player.time = 0.5;
        world.set(entity, player_id, player);
        world.set(
            entity,
            skinned_id,
            SkinnedMesh3D {
                bone_buffer: bone_buffer.0,
                ..SkinnedMesh3D::default()
            },
        );

        let mut state = AnimationSystemState::default();
        run_animation_system(&mut world, &mut anim, &mut bones, &mut state, 0.016);

        // Constant keys: the pose is time-independent. Every joint hangs off
        // an identity chain below the root, so every model matrix equals the
        // root rotation; identity binds keep it through the compose.
        let expected = Mat4::from_rotation_z(ACTIVE as f32 * 0.01);
        let palette = bones.matrices(bone_buffer).unwrap();
        assert_eq!(palette.len(), JOINTS);
        for (j, m) in palette.iter().enumerate() {
            assert!(
                m.abs_diff_eq(expected, 5e-3), // per-component: ozz precision compounding over the 40-deep chain
                "joint {j}: got {m:?}, want the root rotation"
            );
        }
    }

    #[test]
    fn pool_counts_track_lifecycle() {
        let mut anim = AnimationResources::new();
        assert!(anim.is_empty());
        let skeleton = anim.skeleton_load(&data("fox_skeleton.ozz"));
        let walk = anim.animation_load(&data("fox_walk.ozz"));
        let run = anim.animation_load(&data("fox_run.ozz"));
        assert_eq!(anim.pool_counts(), (1, 2, 0));
        anim.animation_free(walk);
        anim.animation_free(run);
        anim.skeleton_free(skeleton);
        assert_eq!(anim.pool_counts(), (0, 0, 0));
        assert!(anim.is_empty());
    }
}
