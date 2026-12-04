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
/// Mouse-look easing time constant (s): per constant the view covers 63 % of
/// the remaining mouse delta; a flick settles in about three.
pub const LOOK_SMOOTHING: f32 = 0.08;
/// Movement easing time constant (s): start-up and stop each take about three
/// constants; releasing the keys glides roughly that long.
pub const MOVE_SMOOTHING: f32 = 0.15;
/// Cvars holding the two time constants (seconds; 0 = raw input).
pub const CVAR_LOOK_SMOOTHING: &str = "flycam_look_smoothing";
pub const CVAR_MOVE_SMOOTHING: &str = "flycam_move_smoothing";
/// Below this speed (m/s) a camera with no input stops dead.
const STOP_SPEED: f32 = 0.02;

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

/// Easing time constants in seconds: how fast the view follows the mouse and
/// how fast velocity follows the keys. Both zero = raw input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Smoothing {
    pub look: f32,
    pub movement: f32,
}

impl Smoothing {
    /// Raw mouse, instant start and stop.
    #[cfg(test)]
    pub const OFF: Self = Self {
        look: 0.0,
        movement: 0.0,
    };

    /// From cvar values; a negative or non-finite value reads as off.
    pub fn from_values(look: f32, movement: f32) -> Self {
        let clean = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
        Self {
            look: clean(look),
            movement: clean(movement),
        }
    }
}

/// Fraction of the way to a target covered in `dt` seconds by a first-order
/// ease with time constant `tau`: frame-rate independent, `1.0` when off.
fn ease(tau: f32, dt: f32) -> f32 {
    if tau <= 0.0 {
        return 1.0;
    }
    1.0 - (-dt.max(0.0) / tau).exp()
}

/// Free camera state: position + yaw/pitch look angles, eased toward the
/// input (see [`Smoothing`]).
#[derive(Clone, Copy, Debug)]
pub struct FlyCam {
    pub position: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    /// Where the mouse has turned so far; `yaw` / `pitch` ease toward it.
    target_yaw: f32,
    target_pitch: f32,
    /// World-space velocity (m/s), eased toward what the keys ask for.
    velocity: [f32; 3],
}

impl FlyCam {
    /// A camera at rest at the given pose: no queued mouse delta, no velocity.
    pub fn new(position: [f32; 3], yaw: f32, pitch: f32) -> Self {
        Self {
            position,
            yaw,
            pitch,
            target_yaw: yaw,
            target_pitch: pitch,
            velocity: [0.0; 3],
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

    /// Queue mouse-look: positive `dx` turns right, positive `dy` (mouse down)
    /// looks down. The view follows in [`Self::advance`].
    pub fn look(&mut self, dx: f32, dy: f32) {
        self.target_yaw += dx * SENSITIVITY;
        self.target_pitch = (self.target_pitch - dy * SENSITIVITY).clamp(-PITCH_LIMIT, PITCH_LIMIT);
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

    /// Follow the queued mouse delta and integrate movement for `dt` seconds:
    /// the view eases toward the mouse, velocity eases toward the keys. No
    /// keys: the camera glides to a stop, then holds still.
    pub fn advance(&mut self, axes: &MoveAxes, smoothing: Smoothing, dt: f32) {
        let look = ease(smoothing.look, dt);
        self.yaw += (self.target_yaw - self.yaw) * look;
        self.pitch += (self.target_pitch - self.pitch) * look;

        let speed = if axes.fast {
            BASE_SPEED * FAST_MULT
        } else {
            BASE_SPEED
        };
        let target = self.target_velocity(axes, speed);
        let movement = ease(smoothing.movement, dt);
        for (v, t) in self.velocity.iter_mut().zip(target) {
            *v += (t - *v) * movement;
        }
        let v = self.velocity;
        let speed_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        // The tail of the ease would only crawl: a camera with no input comes
        // to a full stop instead of drifting for good.
        if target == [0.0; 3] && speed_sq < STOP_SPEED * STOP_SPEED {
            self.velocity = [0.0; 3];
            return;
        }
        if self.velocity == [0.0; 3] {
            return;
        }
        for i in 0..3 {
            self.position[i] += self.velocity[i] * dt;
        }
    }

    /// Velocity the keys ask for: along the current view, normalized so a
    /// diagonal is not faster; zero when nothing is held.
    fn target_velocity(&self, axes: &MoveAxes, speed: f32) -> [f32; 3] {
        let f = self.forward();
        let r = self.right();
        let dir = [
            f[0] * axes.forward + r[0] * axes.right,
            f[1] * axes.forward + r[1] * axes.right,
            f[2] * axes.forward + axes.up,
        ];
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if len <= 0.0 {
            return [0.0; 3];
        }
        [
            dir[0] * speed / len,
            dir[1] * speed / len,
            dir[2] * speed / len,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn len(v: [f32; 3]) -> f32 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    }

    /// Apply the queued mouse delta at once (no easing, no time).
    fn settle(cam: &mut FlyCam) {
        cam.advance(&MoveAxes::default(), Smoothing::OFF, 0.0);
    }

    fn forward_axis() -> MoveAxes {
        MoveAxes {
            forward: 1.0,
            ..MoveAxes::default()
        }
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
        settle(&mut cam);
        assert!((cam.pitch - PITCH_LIMIT).abs() < 1e-4);
        let f = cam.forward();
        assert!(f[2] > 0.99, "looking up along +Z: {f:?}");
        cam.look(0.0, 2000.0); // and back down past the limit
        settle(&mut cam);
        assert!((cam.pitch + PITCH_LIMIT).abs() < 1e-4);
    }

    #[test]
    fn mouse_down_looks_down() {
        let mut cam = FlyCam::new([0.0; 3], 0.0, 0.0);
        cam.look(0.0, 100.0);
        settle(&mut cam);
        assert!(cam.pitch < 0.0);
    }

    #[test]
    fn look_eases_toward_the_mouse_and_settles_exactly() {
        let smoothing = Smoothing {
            look: 0.1,
            movement: 0.0,
        };
        let target = 100.0 * SENSITIVITY;
        let mut cam = FlyCam::new([0.0; 3], 0.0, 0.0);
        cam.look(100.0, 0.0);
        cam.advance(&MoveAxes::default(), smoothing, 0.02);
        let first = cam.yaw;
        assert!(
            first > 0.0 && first < target,
            "one frame must not jump to the target: {first}"
        );
        for _ in 0..200 {
            cam.advance(&MoveAxes::default(), smoothing, 0.02);
        }
        assert!((cam.yaw - target).abs() < 1e-5, "yaw={}", cam.yaw);

        // Easing off: the whole delta lands in the first frame.
        let mut raw = FlyCam::new([0.0; 3], 0.0, 0.0);
        raw.look(100.0, 0.0);
        raw.advance(&MoveAxes::default(), Smoothing::OFF, 0.02);
        assert!((raw.yaw - target).abs() < 1e-6);
    }

    #[test]
    fn look_easing_does_not_depend_on_frame_rate() {
        let tau = 0.1;
        let smoothing = Smoothing {
            look: tau,
            movement: 0.0,
        };
        // One time constant of easing, sliced differently.
        let run = |steps: u32| {
            let mut cam = FlyCam::new([0.0; 3], 0.0, 0.0);
            cam.look(100.0, 50.0);
            for _ in 0..steps {
                cam.advance(&MoveAxes::default(), smoothing, tau / steps as f32);
            }
            cam.yaw
        };
        let (coarse, fine) = (run(4), run(400));
        assert!(
            (coarse - fine).abs() < 2e-3,
            "4 steps {coarse} vs 400 steps {fine}"
        );
        // A time constant leaves 1/e of the delta.
        let expected = 100.0 * SENSITIVITY * (1.0 - (-1.0f32).exp());
        assert!(
            (fine - expected).abs() < 2e-3,
            "fine={fine} expected={expected}"
        );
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
        cam.advance(&forward_axis(), Smoothing::OFF, 0.5);
        assert!((cam.position[0] - BASE_SPEED * 0.5).abs() < 1e-4);
        assert!(cam.position[1].abs() < 1e-4 && cam.position[2].abs() < 1e-4);
    }

    #[test]
    fn fast_multiplier_scales_distance() {
        let mut cam = FlyCam::new([0.0; 3], 0.0, 0.0);
        cam.advance(
            &MoveAxes {
                fast: true,
                ..forward_axis()
            },
            Smoothing::OFF,
            1.0,
        );
        assert!((cam.position[1] - BASE_SPEED * FAST_MULT).abs() < 1e-3);
    }

    #[test]
    fn zero_axes_do_not_move() {
        let mut cam = FlyCam::new([3.0, 4.0, 5.0], 1.0, 0.3);
        cam.advance(&MoveAxes::default(), Smoothing::OFF, 1.0);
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
            Smoothing::OFF,
            1.0,
        );
        assert!((cam.position[2] - BASE_SPEED).abs() < 1e-4);
        assert!(cam.position[0].abs() < 1e-4 && cam.position[1].abs() < 1e-4);
    }

    #[test]
    fn movement_eases_in_and_glides_to_a_stop() {
        let smoothing = Smoothing {
            look: 0.0,
            movement: 0.15,
        };
        let mut cam = FlyCam::new([0.0; 3], 0.0, 0.0);
        for _ in 0..60 {
            cam.advance(&forward_axis(), smoothing, 1.0 / 60.0);
        }
        // The run-up costs distance compared with an instant start …
        let accelerating = cam.position[1];
        assert!(
            accelerating < BASE_SPEED && accelerating > BASE_SPEED * 0.5,
            "accelerating={accelerating}"
        );
        for _ in 0..60 {
            cam.advance(&MoveAxes::default(), smoothing, 1.0 / 60.0);
        }
        // … releasing the keys glides on, and then the camera holds still.
        let stopped = cam.position[1];
        assert!(stopped > accelerating, "stopped={stopped}");
        for _ in 0..60 {
            cam.advance(&MoveAxes::default(), smoothing, 1.0 / 60.0);
        }
        assert_eq!(cam.position[1], stopped, "no drift after the glide");
    }

    #[test]
    fn new_pose_starts_at_rest() {
        let smoothing = Smoothing {
            look: 0.1,
            movement: 0.15,
        };
        let mut cam = FlyCam::new([1.0, 2.0, 3.0], 0.4, -0.2);
        for _ in 0..120 {
            cam.advance(&MoveAxes::default(), smoothing, 1.0 / 60.0);
        }
        assert_eq!(cam.position, [1.0, 2.0, 3.0]);
        assert_eq!((cam.yaw, cam.pitch), (0.4, -0.2));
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
