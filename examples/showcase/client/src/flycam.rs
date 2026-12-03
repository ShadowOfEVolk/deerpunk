//! Fly camera math (pure; no engine calls — glue lives in `lib.rs`).
//!
//! Engine convention (`deerpunk_engine_common::coord::view_matrix_z_up_rh`):
//! world Z-up, camera local +Y is forward, identity rotation faces +Y.

/// Base fly speed (m/s). Shift ×4 — the Bistro street is ~100 m long.
pub const BASE_SPEED: f32 = 12.0;
pub const FAST_MULT: f32 = 4.0;
/// Mouse sensitivity (rad per device unit), same as ohmyblock's mlook.
pub const SENSITIVITY: f32 = 0.003;
pub const PITCH_LIMIT: f32 = std::f32::consts::FRAC_PI_2 - 0.01;

/// Per-frame move intent (keys already resolved to signed axes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveAxes {
    /// +1 forward / −1 back.
    pub forward: f32,
    /// +1 right / −1 left.
    pub right: f32,
    /// +1 up / −1 down (Q/E + wheel).
    pub up: f32,
    pub fast: bool,
}

impl Default for MoveAxes {
    fn default() -> Self {
        Self {
            forward: 0.0,
            right: 0.0,
            up: 0.0,
            fast: false,
        }
    }
}

/// Free camera state: position + yaw/pitch look angles.
#[derive(Clone, Copy, Debug)]
pub struct FlyCam {
    pub position: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
}

impl FlyCam {
    pub fn new(position: [f32; 3], yaw: f32, pitch: f32) -> Self {
        Self {
            position,
            yaw,
            pitch,
        }
    }

    /// Parse the console form `x y z yaw_deg pitch_deg`. `None` on a wrong
    /// argument count or a field that is not a finite number.
    pub fn from_args(args: &[String]) -> Option<Self> {
        let [x, y, z, yaw, pitch] = args else {
            return None;
        };
        let parse = |s: &str| s.parse::<f32>().ok().filter(|v| v.is_finite());
        Some(Self::new(
            [parse(x)?, parse(y)?, parse(z)?],
            parse(yaw)?.to_radians(),
            parse(pitch)?.to_radians().clamp(-PITCH_LIMIT, PITCH_LIMIT),
        ))
    }

    /// Mouse-look: positive `dx` turns right, positive `dy` (mouse down) looks down.
    pub fn look(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * SENSITIVITY;
        self.pitch = (self.pitch - dy * SENSITIVITY).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    /// Forward unit vector (world space): `Rz(−yaw) · Rx(pitch) · +Y`.
    pub fn forward(&self) -> [f32; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        [cp * sy, cp * cy, sp]
    }

    /// Screen-right unit vector (world space, horizontal).
    pub fn right(&self) -> [f32; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        [cy, -sy, 0.0]
    }

    /// Integrate movement for `dt` seconds. Zero axes = no move (no drift).
    pub fn advance(&mut self, axes: &MoveAxes, dt: f32) {
        let f = self.forward();
        let r = self.right();
        let dir = [
            f[0] * axes.forward + r[0] * axes.right,
            f[1] * axes.forward + r[1] * axes.right,
            f[2] * axes.forward + axes.up,
        ];
        let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
        if len_sq <= 0.0 {
            return;
        }
        let len = len_sq.sqrt();
        let speed = if axes.fast {
            BASE_SPEED * FAST_MULT
        } else {
            BASE_SPEED
        };
        let step = speed * dt / len;
        self.position[0] += dir[0] * step;
        self.position[1] += dir[1] * step;
        self.position[2] += dir[2] * step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn len(v: [f32; 3]) -> f32 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    }

    #[test]
    fn yaw_quarter_faces_plus_x() {
        let cam = FlyCam::new([0.0; 3], std::f32::consts::FRAC_PI_2, 0.0);
        let f = cam.forward();
        assert!((f[0] - 1.0).abs() < 1e-5, "forward={f:?}");
        assert!(f[1].abs() < 1e-5 && f[2].abs() < 1e-5);
    }

    #[test]
    fn identity_faces_plus_y_and_forward_is_unit() {
        let cam = FlyCam::new([0.0; 3], 0.0, 0.0);
        let f = cam.forward();
        assert!((f[1] - 1.0).abs() < 1e-6);
        assert!((len(f) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn pitch_clamps_and_positive_pitch_is_up() {
        let mut cam = FlyCam::new([0.0; 3], 0.0, 0.0);
        cam.look(0.0, -1000.0); // mouse flung up
        assert!((cam.pitch - PITCH_LIMIT).abs() < 1e-4);
        let f = cam.forward();
        assert!(f[2] > 0.99, "looking up along +Z: {f:?}");
        cam.look(0.0, 2000.0); // and back down past the limit
        assert!((cam.pitch + PITCH_LIMIT).abs() < 1e-4);
    }

    #[test]
    fn mouse_down_looks_down() {
        let mut cam = FlyCam::new([0.0; 3], 0.0, 0.0);
        cam.look(0.0, 100.0);
        assert!(cam.pitch < 0.0);
    }

    #[test]
    fn right_vector_is_perpendicular_horizontal() {
        let cam = FlyCam::new([0.0; 3], 0.7, -0.2);
        let (f, r) = (cam.forward(), cam.right());
        let dot = f[0] * r[0] + f[1] * r[1] + f[2] * r[2];
        assert!(dot.abs() < 1e-5);
        assert!((len(r) - 1.0).abs() < 1e-6);
        assert!(r[2].abs() < 1e-6, "right stays horizontal");
    }

    #[test]
    fn advance_moves_along_forward() {
        let yaw = std::f32::consts::FRAC_PI_2; // facing +X
        let mut cam = FlyCam::new([0.0; 3], yaw, 0.0);
        cam.advance(
            &MoveAxes {
                forward: 1.0,
                ..MoveAxes::default()
            },
            0.5,
        );
        assert!((cam.position[0] - BASE_SPEED * 0.5).abs() < 1e-4);
        assert!(cam.position[1].abs() < 1e-4 && cam.position[2].abs() < 1e-4);
    }

    #[test]
    fn fast_multiplier_scales_distance() {
        let yaw = 0.0;
        let mut cam = FlyCam::new([0.0; 3], yaw, 0.0);
        cam.advance(
            &MoveAxes {
                forward: 1.0,
                fast: true,
                ..MoveAxes::default()
            },
            1.0,
        );
        assert!((cam.position[1] - BASE_SPEED * FAST_MULT).abs() < 1e-3);
    }

    #[test]
    fn zero_axes_do_not_move() {
        let mut cam = FlyCam::new([3.0, 4.0, 5.0], 1.0, 0.3);
        cam.advance(&MoveAxes::default(), 1.0);
        assert_eq!(cam.position, [3.0, 4.0, 5.0]);
    }

    #[test]
    fn up_axis_moves_along_world_z() {
        let mut cam = FlyCam::new([0.0; 3], 1.0, 0.0);
        cam.advance(
            &MoveAxes {
                up: 1.0,
                ..MoveAxes::default()
            },
            1.0,
        );
        assert!((cam.position[2] - BASE_SPEED).abs() < 1e-4);
        assert!(cam.position[0].abs() < 1e-4 && cam.position[1].abs() < 1e-4);
    }
    #[test]
    fn args_parse_degrees_and_reject_bad_input() {
        let args = |s: &[&str]| s.iter().map(|a| a.to_string()).collect::<Vec<_>>();
        let cam = FlyCam::from_args(&args(&["1", "-2.5", "3", "90", "0"])).unwrap();
        assert_eq!(cam.position, [1.0, -2.5, 3.0]);
        assert!((cam.yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        assert!(FlyCam::from_args(&args(&["1", "2", "3", "90"])).is_none());
        assert!(FlyCam::from_args(&args(&["1", "2", "x", "90", "0"])).is_none());
    }
}
