//! Tests for the ozz FFI runtime: fixture loading, sampling, blending, rest
//! pose sanity, error handling and a numeric cross-check against the C++
//! runtime (see `tests/data/fox_run_r037_model.txt`).

use deerpunk_engine_animation::{
    blend, local_to_model, Animation, AnimationError, BlendLayer, Pose, Sampler, Skeleton,
};
use glam::Mat4;

fn data(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/data/{}",
        env!("CARGO_MANIFEST_DIR"),
        name
    ))
    .expect("test fixture must exist")
}

fn fox_skeleton() -> Skeleton {
    Skeleton::from_bytes(&data("fox_skeleton.ozz")).expect("fox skeleton fixture must load")
}

fn fox_run() -> Animation {
    Animation::from_bytes(&data("fox_run.ozz")).expect("fox run clip fixture must load")
}

fn fox_walk() -> Animation {
    Animation::from_bytes(&data("fox_walk.ozz")).expect("fox walk clip fixture must load")
}

fn assert_all_finite(pose: &Pose) {
    assert!(
        pose.as_f32().iter().all(|v| v.is_finite()),
        "pose lanes must be finite"
    );
}

#[test]
fn fixtures_load_with_expected_shape() {
    let skeleton = fox_skeleton();
    assert_eq!(skeleton.num_joints(), 24);
    assert_eq!(skeleton.num_soa_joints(), 6);
    let parents = skeleton.joint_parents();
    assert_eq!(parents.len(), 24);
    assert_eq!(parents[0], -1, "root has no parent");
    for (i, parent) in parents.iter().enumerate() {
        assert!(
            *parent == -1 || *parent < i as i16,
            "depth-first parent order"
        );
    }
    let names = skeleton.joint_names();
    assert_eq!(names.len(), 24);
    assert!(names.iter().any(|n| !n.is_empty()), "fox joints are named");

    let rest = skeleton.rest_pose().expect("rest pose allocates");
    assert_eq!(rest.soa_count(), 6);
    assert_all_finite(&rest);

    let run = fox_run();
    assert_eq!(run.name(), "Run");
    assert!(
        (run.duration() - 1.158).abs() < 1e-3,
        "run duration, got {}",
        run.duration()
    );
    assert_eq!(run.num_tracks(), 24);

    let walk = fox_walk();
    assert_eq!(walk.name(), "Walk");
    assert!(
        (walk.duration() - 0.708).abs() < 1e-3,
        "walk duration, got {}",
        walk.duration()
    );
}

#[test]
fn sampling_bounds_and_determinism() {
    let skeleton = fox_skeleton();
    let run = fox_run();
    let mut sampler = Sampler::new(&skeleton, 2).expect("sampler allocates");
    assert_eq!(sampler.slot_count(), 2);

    for ratio in [0.0f32, 0.5, 1.0] {
        let pose = sampler.sample(0, &run, ratio).expect("sampling succeeds");
        assert_all_finite(&pose);
    }

    // Repeated sampling of the same ratio is bit-identical (the sampling path
    // has no hidden randomness or accumulation).
    let first = sampler.sample(0, &run, 0.37).expect("sampling succeeds");
    let second = sampler.sample(1, &run, 0.37).expect("sampling succeeds");
    assert_eq!(first.as_f32(), second.as_f32());
}

#[test]
fn rest_pose_yields_identity_model_matrices() {
    // The synthetic identity skeleton has an identity rest transform on every
    // joint, so model matrices at rest must be identity.
    let skeleton = Skeleton::from_bytes(&data("identity_skeleton.ozz")).expect("fixture loads");
    assert_eq!(skeleton.num_joints(), 7);
    let rest = skeleton.rest_pose().expect("rest pose allocates");

    let mut models = vec![Mat4::ZERO; skeleton.num_joints()];
    local_to_model(&skeleton, &rest, &mut models).expect("local to model succeeds");
    for (joint, model) in models.iter().enumerate() {
        let diff = model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
        assert!(
            diff,
            "joint {joint} rest model matrix must be identity: {model}"
        );
    }
}

#[test]
fn fox_run_matches_cpp_reference() {
    // The fixture was dumped by a throwaway C++ program linked against the same
    // vendored ozz sources; 96 f64 lines = 24 joints x 4 column-major columns.
    let reference = std::fs::read_to_string(format!(
        "{}/tests/data/fox_run_r037_model.txt",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("reference fixture must exist");
    // 24 joints x 4 lines (one per column) x 4 values = 384 floats.
    let expected: Vec<f64> = reference
        .lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
        .flat_map(|line| line.split_whitespace())
        .map(|value| value.parse().expect("reference value must parse"))
        .collect();
    assert_eq!(expected.len(), 24 * 16);

    let skeleton = fox_skeleton();
    let run = fox_run();
    let mut sampler = Sampler::new(&skeleton, 1).expect("sampler allocates");
    let pose = sampler.sample(0, &run, 0.37).expect("sampling succeeds");
    let mut models = vec![Mat4::ZERO; skeleton.num_joints()];
    local_to_model(&skeleton, &pose, &mut models).expect("local to model succeeds");

    for (joint, model) in models.iter().enumerate() {
        let cols = model.to_cols_array();
        for (col, value) in cols.iter().enumerate() {
            let reference = expected[joint * 16 + col];
            assert!(
                (*value as f64 - reference).abs() < 1e-6,
                "joint {joint} column {col}: rust {value} vs cpp {reference}"
            );
        }
    }
}

#[test]
fn blend_weights_select_and_mix_clips() {
    let skeleton = fox_skeleton();
    let run = fox_run();
    let walk = fox_walk();
    let mut sampler = Sampler::new(&skeleton, 2).expect("sampler allocates");

    // Two different postures: run at t=0, walk at t=0.5.
    let run_pose = sampler.sample(0, &run, 0.0).expect("sampling succeeds");
    let walk_pose = sampler.sample(1, &walk, 0.5).expect("sampling succeeds");
    let mut out = Pose::new(skeleton.num_soa_joints()).expect("pose allocates");

    // Weight (0, 1): the walk layer wins outright. ozz renormalizes rotations
    // with an estimated reciprocal even for a single layer, so lanes match the
    // pure clip to ~1 ulp rather than bit-exactly.
    blend(
        &skeleton,
        &[
            BlendLayer::new(&run_pose, 0.0),
            BlendLayer::new(&walk_pose, 1.0),
        ],
        &mut out,
    )
    .expect("blend succeeds");
    assert_all_finite(&out);
    let first = skeleton.num_soa_joints() * 40;
    for (blended, pure) in out.as_f32()[..first]
        .iter()
        .zip(walk_pose.as_f32()[..first].iter())
    {
        assert!(
            (blended - pure).abs() < 1e-6,
            "blend (0, 1) must reproduce the walk clip: {blended} vs {pure}"
        );
    }

    // Weight (1, 0): the run layer wins outright.
    blend(
        &skeleton,
        &[
            BlendLayer::new(&run_pose, 1.0),
            BlendLayer::new(&walk_pose, 0.0),
        ],
        &mut out,
    )
    .expect("blend succeeds");
    for (blended, pure) in out.as_f32()[..first]
        .iter()
        .zip(run_pose.as_f32()[..first].iter())
    {
        assert!(
            (blended - pure).abs() < 1e-6,
            "blend (1, 0) must reproduce the run clip: {blended} vs {pure}"
        );
    }

    // Weight (0.5, 0.5): translation lanes lie strictly between the two inputs.
    blend(
        &skeleton,
        &[
            BlendLayer::new(&run_pose, 0.5),
            BlendLayer::new(&walk_pose, 0.5),
        ],
        &mut out,
    )
    .expect("blend succeeds");
    assert_all_finite(&out);
    for joint in 0..skeleton.num_joints() {
        for component in 0..3 {
            // Translation: component `component` of joint `joint` lives in lane
            // `component * 4 + joint % 4` of SoA element `joint / 4`.
            let element = joint / 4;
            let lane = component * 4 + joint % 4;
            let index = element * 40 + lane;
            let a = run_pose.as_f32()[index];
            let b = walk_pose.as_f32()[index];
            let blended = out.as_f32()[index];
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            assert!(
                blended >= lo - 1e-6 && blended <= hi + 1e-6,
                "joint {joint} translation {component}: {blended} not between {a} and {b}"
            );
        }
    }
}

/// Partial blending: a masked layer influences only its masked joints.
/// Unmasked joints must reproduce the unmasked layer set exactly (the mask
/// lane contributes weight 0 there), masked joints the per-joint weighted
/// average — and the mask must hit the right SoA lanes (joint `j` ↔ linear
/// index `j`, i.e. lane `j % 4` of SoA element `j / 4`).
#[test]
fn blend_joint_weights_mask_layers_per_joint() {
    let skeleton = fox_skeleton();
    let run = fox_run();
    let walk = fox_walk();
    let mut sampler = Sampler::new(&skeleton, 3).expect("sampler allocates");
    let run_pose = sampler.sample(0, &run, 0.37).expect("sampling succeeds");
    let walk_pose = sampler.sample(1, &walk, 0.5).expect("sampling succeeds");
    let mut out = Pose::new(skeleton.num_soa_joints()).expect("pose allocates");

    // References: the pure run layer, and the plain 50/50 average.
    let mut pure_run = Pose::new(skeleton.num_soa_joints()).expect("pose allocates");
    blend(&skeleton, &[BlendLayer::new(&run_pose, 1.0)], &mut pure_run).expect("blend succeeds");
    let mut half = Pose::new(skeleton.num_soa_joints()).expect("pose allocates");
    blend(
        &skeleton,
        &[
            BlendLayer::new(&run_pose, 0.5),
            BlendLayer::new(&walk_pose, 0.5),
        ],
        &mut half,
    )
    .expect("blend succeeds");

    // Walk masked to joints 3, 7 and 20 — spanning SoA elements 0, 1 and 5.
    let masked_joints = [3usize, 7, 20];
    let mut walk_mask = vec![0.0f32; skeleton.num_soa_joints() * 4];
    for &j in &masked_joints {
        walk_mask[j] = 1.0;
    }
    blend(
        &skeleton,
        &[
            BlendLayer::new(&run_pose, 1.0),
            BlendLayer {
                pose: &walk_pose,
                weight: 1.0,
                joints: Some(&walk_mask),
            },
        ],
        &mut out,
    )
    .expect("blend succeeds");
    assert_all_finite(&out);

    for joint in 0..skeleton.num_joints() {
        // Compare translations (rotation lanes go through reciprocal-estimate
        // normalization, so an exact lane diff is too strict; a masked or
        // unmasked joint moves translations measurably either way).
        for component in 0..3 {
            let index = (joint / 4) * 40 + component * 4 + joint % 4;
            let got = out.as_f32()[index];
            let (reference, what) = if masked_joints.contains(&joint) {
                (half.as_f32()[index], "the 50/50 average")
            } else {
                (pure_run.as_f32()[index], "the pure run pose")
            };
            assert!(
                (got - reference).abs() < 1e-4,
                "joint {joint} translation {component}: got {got}, want {what} ({reference})"
            );
        }
    }
}

#[test]
fn garbage_input_errors_without_panicking() {
    let skeleton = Skeleton::from_bytes(b"this is not an ozz archive at all");
    assert_eq!(skeleton.unwrap_err(), AnimationError::BadArchive);

    let empty = Skeleton::from_bytes(b"");
    assert_eq!(empty.unwrap_err(), AnimationError::InvalidArgument);

    let animation = Animation::from_bytes(b"\x00\x01\x02\x03 truncated bytes");
    assert_eq!(animation.unwrap_err(), AnimationError::BadArchive);

    // A real archive with a corrupted parent index (first parent low byte,
    // where ozz stores the int16 -1 root marker) fails integrity validation
    // instead of handing out a skeleton that could walk out of bounds.
    let mut corrupted = data("fox_skeleton.ozz");
    // Layout of this fixture: tag(13) + version(4) + num_joints(4) +
    // chars_count(4) + names + parents(24 * 2) + rest poses(6 * 160).
    let parents_offset = corrupted.len() - 24 * 2 - 6 * 160;
    corrupted[parents_offset] = 0x7f;
    let corrupted = Skeleton::from_bytes(&corrupted);
    assert_eq!(corrupted.unwrap_err(), AnimationError::BadData);
}

#[test]
fn sampler_rejects_mismatched_inputs() {
    let skeleton = fox_skeleton();
    let run = fox_run();
    let mut sampler = Sampler::new(&skeleton, 1).expect("sampler allocates");

    let mut small = Pose::new(1).expect("pose allocates");
    assert_eq!(
        sampler.sample_into(0, &run, 0.5, &mut small),
        Err(AnimationError::InvalidArgument),
        "output buffer smaller than the clip's SoA tracks"
    );

    let mut pose = Pose::new(skeleton.num_soa_joints()).expect("pose allocates");
    assert_eq!(
        sampler.sample_into(5, &run, 0.5, &mut pose),
        Err(AnimationError::InvalidArgument),
        "slot out of range"
    );
}

#[test]
fn zero_sized_pose_is_rejected() {
    assert!(matches!(Pose::new(0), Err(AnimationError::InvalidArgument)));
}
