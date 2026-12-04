# deerpunk-engine-animation

Skeletal animation runtime for deerpunk: the vendored
[ozz-animation](https://github.com/guillaumeblanc/ozz-animation) C++ runtime
(`third_party/ozz-animation`, MIT) compiled by `build.rs` through the `cc`
crate, behind a small C ABI wrapper (`ozz_c.h` / `ozz_c.cpp`), exposed as a
safe Rust API.

Pipeline: the offline ozz tools (`examples/showcase/tools/ozz_import.sh`,
dev machine only) convert glTF/GLB into `.ozz` archives - one skeleton, one
file per clip. This crate loads those archives from memory, samples clips,
blends poses and computes model-space matrices. Access from game libraries
(MethodDB / component wiring) is a later stage.

## Rust API

- `Skeleton::from_bytes` / `Animation::from_bytes` - deserialize `.ozz`
  archives (bytes are validated: bad tag/version or corrupt payloads return
  `AnimationError`, never panic).
- `Skeleton` accessors: `num_joints`, `num_soa_joints`, `joint_parents`,
  `joint_names`, `rest_pose`.
- `Animation` accessors: `duration` (seconds), `num_tracks`, `name`.
- `Sampler::new(&skeleton, slots)` - one ozz sampling context per slot;
  `sample_into(slot, &animation, ratio, &mut pose)` fills a pose (a stable
  slot per clip keeps ozz's frame-coherency cache warm). `&mut self` on
  sampling: contexts are mutable scratch, so a `Sampler` is not sampled
  concurrently.
- `blend(&skeleton, &[(pose, weight), ...], &mut out)` - ozz normalizes
  weights; joints below the blend threshold fall back to the rest pose.
- `local_to_model(&skeleton, &pose, &mut [glam::Mat4])`.

All resource types are `Send + Sync`; every unsafe pointer operation lives in
`src/ffi.rs` - the handle `Drop` impls each hold a single destroy call.

## Buffer layouts

- **Local poses (`Pose`)** - SoA: one element per 4 joints, 40 f32 each:
  translation (3 lanes), rotation quaternion (4 lanes), scale (3 lanes), each
  lane holding the same component of 4 joints. Buffers are 16-byte aligned
  (ozz `SimdFloat4` is `alignas(16)` on every backend) - `Pose` guarantees
  this; keep raw SoA pointers out of plain `Vec<f32>`.
- **Model matrices** - ozz `Float4x4` stores four consecutive float4
  *columns*, the same column-major memory layout as `glam::Mat4`
  (`Mat4::to_cols_array`). `local_to_model` writes `Mat4`s as-is.

## Mapping onto the renderer's bone buffers

The engine's skinned path (`BoneBufferApi::write(handle, &matrices, count)` in
`engine-api`, backed by `array<mat4x4<f32>, 128>` in WGSL) expects
**column-major f32 matrices, 16 floats per bone** - exactly what
`glam::Mat4::to_cols_array()` produces and exactly what this crate's model
matrices are in memory. The skinning shader (`mesh_skinned.wgsl` in the game
project) computes `bones.matrices[j] * vec4(local_pos, 1.0)` per joint
influence and blends by weight.

One gap to close when wiring this up (stage 3): ozz pose matrices map
*joint-local to model space* (`local_to_model` output), while the skinning
palette needs *mesh-local to model space*. The palette entry per joint must be
`pose_matrix * inverse_bind_matrix`, where `inverse_bind_matrix[j]` is the
joint's inverse bind matrix from the glTF skin. That product can be done on
the CPU right before `BoneBufferApi::write` (2 `Mat4` multiplies per joint
per frame), or `mesh_skinned` can grow a second bind-pose buffer later.

## Not included yet

- IK jobs (`IKTwoBoneJob`, `IKAimJob`) - compiled in, not wrapped.
- Float/f2/f3/f4 tracks and trigger events (`track_*`).
- Root motion extraction (offline feature).
- Joint-name lookup is `Vec<&str>` per call; add a name-to-index map when
  gameplay code needs it.
