//! Константы координатной системы (Z-up: X=right, Y=forward, Z=up).

/// Ось X — вправо.
pub const RIGHT: [f32; 3] = [1.0, 0.0, 0.0];
/// Ось Y — вперёд.
pub const FORWARD: [f32; 3] = [0.0, 1.0, 0.0];
/// Ось Z — вверх.
pub const UP: [f32; 3] = [0.0, 0.0, 1.0];

/// Scalar-interface view-projection for the sample client camera
/// (`pos` + `yaw`/`pitch`, 60° fov, 0.1/1024 depth). Converts the
/// accumulated mlook angles to a rotation once and shares the quaternion
/// view builder. `yaw` is clockwise-positive (mlook convention), hence the
/// mirrored world rotation.
pub fn build_view_proj(pos_x: f32, pos_y: f32, pos_z: f32, yaw: f32, pitch: f32) -> [[f32; 4]; 4] {
    let aspect = crate::frame::frame_width() as f32 / crate::frame::frame_height() as f32;
    let rotation = glam::Quat::from_rotation_z(-yaw) * glam::Quat::from_rotation_x(pitch);
    let view = view_matrix_z_up_rh(glam::Vec3::new(pos_x, pos_y, pos_z), rotation);
    let projection = perspective_rh_wgpu(60.0_f32.to_radians(), aspect, 0.1, 1024.0);
    (projection * view).to_cols_array_2d()
}

/// Умножение4x4 матриц (column-major): C = A * B.
pub fn mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = a[0][row] * b[col][0]
                + a[1][row] * b[col][1]
                + a[2][row] * b[col][2]
                + a[3][row] * b[col][3];
        }
    }
    out
}

/// Умножение матрицы4x4 на вектор (column-major).
pub fn mat4_mul_vec4(m: &[[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for row in 0..4 {
        out[row] = m[0][row] * v[0] + m[1][row] * v[1] + m[2][row] * v[2] + m[3][row] * v[3];
    }
    out
}

/// Умножение матрицы4x4 на вектор (column-major).
/// Алгоритм — cofactor (glm::inverse), column-major `m[col][row]`.
pub fn mat4_inverse(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let coef00 = m[2][2] * m[3][3] - m[3][2] * m[2][3];
    let coef02 = m[1][2] * m[3][3] - m[3][2] * m[1][3];
    let coef03 = m[1][2] * m[2][3] - m[2][2] * m[1][3];
    let coef04 = m[2][1] * m[3][3] - m[3][1] * m[2][3];
    let coef06 = m[1][1] * m[3][3] - m[3][1] * m[1][3];
    let coef07 = m[1][1] * m[2][3] - m[2][1] * m[1][3];
    let coef08 = m[2][1] * m[3][2] - m[3][1] * m[2][2];
    let coef10 = m[1][1] * m[3][2] - m[3][1] * m[1][2];
    let coef11 = m[1][1] * m[2][2] - m[2][1] * m[1][2];
    let coef12 = m[2][0] * m[3][3] - m[3][0] * m[2][3];
    let coef14 = m[1][0] * m[3][3] - m[3][0] * m[1][3];
    let coef15 = m[1][0] * m[2][3] - m[2][0] * m[1][3];
    let coef16 = m[2][0] * m[3][2] - m[3][0] * m[2][2];
    let coef18 = m[1][0] * m[3][2] - m[3][0] * m[1][2];
    let coef19 = m[1][0] * m[2][2] - m[2][0] * m[1][2];
    let coef20 = m[2][0] * m[3][1] - m[3][0] * m[2][1];
    let coef22 = m[1][0] * m[3][1] - m[3][0] * m[1][1];
    let coef23 = m[1][0] * m[2][1] - m[2][0] * m[1][1];

    let fac0 = [coef00, coef00, coef02, coef03];
    let fac1 = [coef04, coef04, coef06, coef07];
    let fac2 = [coef08, coef08, coef10, coef11];
    let fac3 = [coef12, coef12, coef14, coef15];
    let fac4 = [coef16, coef16, coef18, coef19];
    let fac5 = [coef20, coef20, coef22, coef23];

    let vec0 = [m[1][0], m[0][0], m[0][0], m[0][0]];
    let vec1 = [m[1][1], m[0][1], m[0][1], m[0][1]];
    let vec2 = [m[1][2], m[0][2], m[0][2], m[0][2]];
    let vec3 = [m[1][3], m[0][3], m[0][3], m[0][3]];

    let inv0 = [
        vec1[0] * fac0[0] - vec2[0] * fac1[0] + vec3[0] * fac2[0],
        vec1[1] * fac0[1] - vec2[1] * fac1[1] + vec3[1] * fac2[1],
        vec1[2] * fac0[2] - vec2[2] * fac1[2] + vec3[2] * fac2[2],
        vec1[3] * fac0[3] - vec2[3] * fac1[3] + vec3[3] * fac2[3],
    ];
    let inv1 = [
        vec0[0] * fac0[0] - vec2[0] * fac3[0] + vec3[0] * fac4[0],
        vec0[1] * fac0[1] - vec2[1] * fac3[1] + vec3[1] * fac4[1],
        vec0[2] * fac0[2] - vec2[2] * fac3[2] + vec3[2] * fac4[2],
        vec0[3] * fac0[3] - vec2[3] * fac3[3] + vec3[3] * fac4[3],
    ];
    let inv2 = [
        vec0[0] * fac1[0] - vec1[0] * fac3[0] + vec3[0] * fac5[0],
        vec0[1] * fac1[1] - vec1[1] * fac3[1] + vec3[1] * fac5[1],
        vec0[2] * fac1[2] - vec1[2] * fac3[2] + vec3[2] * fac5[2],
        vec0[3] * fac1[3] - vec1[3] * fac3[3] + vec3[3] * fac5[3],
    ];
    let inv3 = [
        vec0[0] * fac2[0] - vec1[0] * fac4[0] + vec2[0] * fac5[0],
        vec0[1] * fac2[1] - vec1[1] * fac4[1] + vec2[1] * fac5[1],
        vec0[2] * fac2[2] - vec1[2] * fac4[2] + vec2[2] * fac5[2],
        vec0[3] * fac2[3] - vec1[3] * fac4[3] + vec2[3] * fac5[3],
    ];

    let sign_a = [1.0, -1.0, 1.0, -1.0];
    let sign_b = [-1.0, 1.0, -1.0, 1.0];

    // Inverse columns: col0 = sign_a*inv0, col1 = sign_b*inv1, ...
    let mut inverse = [[0.0f32; 4]; 4];
    for i in 0..4 {
        inverse[0][i] = sign_a[i] * inv0[i];
        inverse[1][i] = sign_b[i] * inv1[i];
        inverse[2][i] = sign_a[i] * inv2[i];
        inverse[3][i] = sign_b[i] * inv3[i];
    }

    // Row0 = (Inverse[0][0], Inverse[1][0], Inverse[2][0], Inverse[3][0])
    let det = m[0][0] * inverse[0][0]
        + m[0][1] * inverse[1][0]
        + m[0][2] * inverse[2][0]
        + m[0][3] * inverse[3][0];
    if det == 0.0 {
        return m;
    }
    let one_over_det = 1.0 / det;
    for col in 0..4 {
        for row in 0..4 {
            inverse[col][row] *= one_over_det;
        }
    }
    inverse
}

/// Rebase `inv(view*proj)` so unprojected points are camera-relative (stable at large world XY).
///
/// Prefer [`inv_view_proj_sky_at_origin`] for fullscreen sky rays: multiplying by `T(-eye)` after
/// `inv(VP)` amplifies f32 error when `eye` is far from the origin, which shows up as sky-only shake.
pub fn inv_view_proj_camera_relative(
    inv_view_proj: [[f32; 4]; 4],
    camera_world: [f32; 3],
) -> [[f32; 4]; 4] {
    let t: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [-camera_world[0], -camera_world[1], -camera_world[2], 1.0],
    ];
    mat4_mul(&t, &inv_view_proj)
}

/// Inverse view-projection for sky / cloud fullscreen passes: same rotation as the camera, eye at origin.
pub fn inv_view_proj_sky_at_origin(view: glam::Mat4, projection: glam::Mat4) -> [[f32; 4]; 4] {
    let mut view_at_origin = view;
    view_at_origin.w_axis = glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
    (projection * view_at_origin).inverse().to_cols_array_2d()
}

/// Right-handed perspective with wgpu/D3D/Vulkan clip Z in `[0, 1]`.
pub fn perspective_rh_wgpu(fov_y: f32, aspect: f32, near: f32, far: f32) -> glam::Mat4 {
    glam::Mat4::perspective_rh(fov_y, aspect, near, far)
}

/// Mesh/sprite clip matrix: camera rotation at origin × projection.
/// Vertex shaders subtract [`CameraDefinition::position`] from world position before multiply.
pub fn view_proj_world_mesh_clip(projection: glam::Mat4, rotation: glam::Quat) -> glam::Mat4 {
    projection * view_matrix_z_up_rh(glam::Vec3::ZERO, rotation)
}

/// Z-up view matrix from the camera's full rotation quaternion (local +X
/// right, +Y forward, +Z up). The RH view looks down −Z, so the view rows
/// are (right, up, −forward) and the translation is `view_rot · (−eye)`.
/// Built straight from the rotation basis: a `look_to` with a world-up hint
/// would re-derive the frame from the forward vector alone, collapsing yaw
/// above ~87.4° pitch (where the hint degenerates) and dropping roll
/// everywhere.
pub fn view_matrix_z_up_rh(eye: glam::Vec3, rotation: glam::Quat) -> glam::Mat4 {
    let right = rotation * glam::Vec3::X;
    let up = rotation * glam::Vec3::Z;
    let back = -(rotation * glam::Vec3::Y);
    glam::Mat4::from_cols_array_2d(&[
        [right.x, up.x, back.x, 0.0],
        [right.y, up.y, back.y, 0.0],
        [right.z, up.z, back.z, 0.0],
        [-right.dot(eye), -up.dot(eye), -back.dot(eye), 1.0],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_recovers_identity() {
        let m = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let inv = mat4_inverse(m);
        let prod = mat4_mul(&m, &inv);
        for col in 0..4 {
            for row in 0..4 {
                let expected = if col == row { 1.0 } else { 0.0 };
                assert!(
                    (prod[col][row] - expected).abs() < 1e-5,
                    "prod[{col}][{row}] = {}",
                    prod[col][row]
                );
            }
        }
    }

    #[test]
    fn inverse_of_scale() {
        let m = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let inv = mat4_inverse(m);
        let prod = mat4_mul(&m, &inv);
        for col in 0..4 {
            for row in 0..4 {
                let expected = if col == row { 1.0 } else { 0.0 };
                assert!(
                    (prod[col][row] - expected).abs() < 1e-5,
                    "prod[{col}][{row}] = {}",
                    prod[col][row]
                );
            }
        }
    }

    /// Ground points in front of the camera must project to clip-space w > 0.
    #[test]
    fn view_proj_ground_in_front() {
        let vp = build_view_proj(64.0, 64.0, 20.0, 0.0, 0.0);
        // Point 10 m ahead on the ground (yaw=0 → +Y is forward)
        let p = [64.0, 74.0, 0.0, 1.0];
        let clip = mat4_mul_vec4(&vp, p);
        let w = clip[3];
        assert!(w > 0.0, "w must be positive, got {w}");
        let ndc_z = clip[2] / w;
        assert!(
            (0.0..=1.0).contains(&ndc_z),
            "ground ndc_z must be in [0,1], got {ndc_z}"
        );
    }

    #[test]
    fn mesh_clip_matches_world_view_proj() {
        let eye = glam::Vec3::new(100.0, 200.0, 50.0);
        let rot = glam::Quat::from_rotation_z(-0.4);
        let view = super::view_matrix_z_up_rh(eye, rot);
        let proj = super::perspective_rh_wgpu(75.0_f32.to_radians(), 16.0 / 9.0, 0.05, 2048.0);
        let local = glam::Vec3::new(8.0, 4.0, 2.0);
        let model = glam::Mat4::from_translation(glam::Vec3::new(512.0, 128.0, 0.0));
        let world = model * glam::Vec4::from((local, 1.0));
        let clip_world = proj * view * world;
        let clip_rel = super::view_proj_world_mesh_clip(proj, rot)
            * glam::Vec4::from(((world.truncate() - eye), 1.0));
        assert!(
            (clip_world - clip_rel).length() < 1e-3,
            "camera-relative clip mismatch"
        );
    }

    #[test]
    fn z_up_view_steep_pitch_projects_valid_depth() {
        let eye = glam::Vec3::new(100.0, 200.0, 80.0);
        let rot = glam::Quat::from_rotation_x(-1.55);
        let view = super::view_matrix_z_up_rh(eye, rot);
        let proj = super::perspective_rh_wgpu(75.0_f32.to_radians(), 16.0 / 9.0, 0.05, 2048.0);
        let vp = proj * view;
        let ground = glam::Vec4::new(100.0, 200.0, 0.0, 1.0);
        let clip = vp * ground;
        assert!(clip.w > 0.0, "w must be positive");
        let ndc_z = clip.z / clip.w;
        assert!(
            (0.0..=1.0).contains(&ndc_z),
            "steep pitch ndc_z in [0,1], got {ndc_z}"
        );
    }

    /// Mlook pose: yaw about world Z (clockwise-positive), then pitch about
    /// the yawed local X.
    fn mlook_rotation(yaw_deg: f32, pitch_rad: f32) -> glam::Quat {
        glam::Quat::from_rotation_z(-yaw_deg.to_radians()) * glam::Quat::from_rotation_x(pitch_rad)
    }

    /// Looking almost straight up, a world point east of the eye must orbit
    /// the screen centre as yaw sweeps 0→90→180→270°: the old up-hint view
    /// froze the image against yaw above ~87.4° pitch (asin 0.999), where
    /// its world-up guard swapped the whole frame.
    #[test]
    fn z_up_view_tracks_yaw_at_top_pole() {
        let eye = glam::Vec3::new(100.0, -50.0, 30.0);
        let target = eye + glam::Vec3::X * 10.0;
        let pitch = 89.9_f32.to_radians();
        let expected_dirs = [
            glam::Vec2::new(1.0, 0.0),
            glam::Vec2::new(0.0, -1.0),
            glam::Vec2::new(-1.0, 0.0),
            glam::Vec2::new(0.0, 1.0),
        ];
        for (yaw_deg, want) in [0.0_f32, 90.0, 180.0, 270.0].into_iter().zip(expected_dirs) {
            let view = view_matrix_z_up_rh(eye, mlook_rotation(yaw_deg, pitch));
            let p = view.transform_point3(target);
            let radius = glam::Vec2::new(p.x, p.y).length();
            assert!(
                (radius - 10.0).abs() < 1e-3,
                "yaw {yaw_deg}: point must stay 10 units from centre, got {radius}"
            );
            let dir = glam::Vec2::new(p.x, p.y) / radius;
            assert!(
                dir.dot(want) > 0.999,
                "yaw {yaw_deg}: east point drifted to {:?}, want screen dir {want:?}",
                dir
            );
        }
    }

    /// Same at the bottom pole.
    #[test]
    fn z_up_view_tracks_yaw_at_bottom_pole() {
        let eye = glam::Vec3::new(5.0, 5.0, 400.0);
        let target = eye + glam::Vec3::X * 10.0;
        let pitch = -89.9_f32.to_radians();
        let mut seen = Vec::new();
        for yaw_deg in [0.0_f32, 90.0, 180.0, 270.0] {
            let view = view_matrix_z_up_rh(eye, mlook_rotation(yaw_deg, pitch));
            seen.push(view.transform_point3(target));
        }
        for (a, b) in seen.windows(2).map(|w| (w[0], w[1])) {
            let da = glam::Vec2::new(a.x, a.y).normalize_or_zero();
            let db = glam::Vec2::new(b.x, b.y).normalize_or_zero();
            assert!(
                da.dot(db) < 0.7,
                "90° of yaw must visibly rotate the image at the bottom pole"
            );
        }
    }

    /// Roll about forward must reach the view: the old up-hint view rebuilt
    /// the frame from the forward vector alone, so camera roll never showed.
    #[test]
    fn z_up_view_carries_roll() {
        let eye = glam::Vec3::ZERO;
        let lamp = glam::Vec3::Z * 5.0;
        let view_at = |roll_deg: f32| {
            view_matrix_z_up_rh(
                eye,
                glam::Quat::from_axis_angle(glam::Vec3::Y, roll_deg.to_radians()),
            )
            .transform_point3(lamp)
        };
        let p0 = view_at(0.0);
        let p45 = view_at(45.0);
        assert!(
            (p0.x.abs() < 1e-4) && (p0.y - 5.0).abs() < 1e-4,
            "unrolled up-point must sit straight up in view, got {p0:?}"
        );
        assert!(
            ((p45.x * p45.x + p45.y * p45.y).sqrt() - 5.0).abs() < 1e-3
                && p45.x < -1.0
                && p45.y > 1.0,
            "45° roll must swing the up-point left, got {p45:?}"
        );
    }

    /// Contract for an arbitrary pose (yaw + pitch + roll): the view maps the
    /// camera basis to the view axes and the eye to the origin.
    #[test]
    fn z_up_view_maps_camera_basis_to_view_axes() {
        let eye = glam::Vec3::new(10.0, -3.0, 2.0);
        let rot = glam::Quat::from_rotation_z(-1.1)
            * glam::Quat::from_rotation_x(-0.6)
            * glam::Quat::from_axis_angle(glam::Vec3::Y, 0.3);
        let view = view_matrix_z_up_rh(eye, rot);
        let fwd = view.transform_point3(eye + rot * glam::Vec3::Y);
        assert!(
            (fwd - glam::Vec3::new(0.0, 0.0, -1.0)).length() < 1e-4,
            "camera forward must map to view -Z, got {fwd:?}"
        );
        let up = view.transform_point3(eye + rot * glam::Vec3::Z);
        assert!(
            (up - glam::Vec3::new(0.0, 1.0, 0.0)).length() < 1e-4,
            "camera up must map to view +Y, got {up:?}"
        );
        assert!(
            view.transform_point3(eye).length() < 1e-4,
            "eye must map to the view origin"
        );
    }
}
