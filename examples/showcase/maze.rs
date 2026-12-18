//! Shared maze physics for the showcase client/server cdylibs.
//! World: centered at origin, 24 wide (X) by 16 tall (Y), Z up, +Y forward.
//! Positions are [x, y, z] with z always 0.

use deerpunk_engine_common::network::{UserCmd, AXIS_FORWARD, AXIS_SIDE};

/// One command's move step — the single source of truth both the client
/// replay and the server run, so identical cmds produce identical poses.
pub fn advance_cmd(pos: [f32; 3], cmd: &UserCmd) -> [f32; 3] {
    advance(
        pos,
        cmd.axes[AXIS_FORWARD],
        cmd.axes[AXIS_SIDE],
        cmd.duration_secs(),
    )
}

/// Playfield half-extents: total 24 x 16.
pub const WIDTH: f32 = 24.0;
pub const HEIGHT: f32 = 16.0;

/// Player capsule radius for wall collisions.
pub const RADIUS: f32 = 0.35;

/// Player start position.
pub const START: [f32; 3] = [0.0, -6.0, 0.0];

/// Player speed in units/second.
pub const SPEED: f32 = 5.0;

/// Static walls as (xmin, ymin, xmax, ymax), border included.
pub const WALLS: &[[f32; 4]] = &[
    // Border
    [
        -WIDTH / 2.0,
        -HEIGHT / 2.0,
        WIDTH / 2.0,
        -HEIGHT / 2.0 + 0.6,
    ],
    [-WIDTH / 2.0, HEIGHT / 2.0 - 0.6, WIDTH / 2.0, HEIGHT / 2.0],
    [
        -WIDTH / 2.0,
        -HEIGHT / 2.0 + 0.6,
        -WIDTH / 2.0 + 0.6,
        HEIGHT / 2.0 - 0.6,
    ],
    [
        WIDTH / 2.0 - 0.6,
        -HEIGHT / 2.0 + 0.6,
        WIDTH / 2.0,
        HEIGHT / 2.0 - 0.6,
    ],
    // Central chamber
    [-3.0, -1.0, 3.0, -0.4],
    [-3.0, 4.0, 3.0, 4.6],
    [-3.0, -1.0, -2.4, 4.6],
    [2.4, -1.0, 3.0, 4.6],
    // Left corridors
    [-8.6, -4.4, -8.0, 1.4],
    [-8.6, 3.0, -2.4, 3.6],
    [-11.4, 1.4, -8.0, 2.0],
    [-4.6, -4.4, -4.0, -1.0],
    // Right corridors
    [8.0, -1.4, 8.6, 4.4],
    [2.4, -3.6, 8.0, -3.0],
    [4.0, -3.0, 4.6, 1.4],
    [8.6, -6.4, 11.4, -5.8],
    // Bottom baffles
    [-6.4, -7.4, -5.8, -4.4],
    [-1.4, -7.4, -0.8, -4.0],
    [5.8, -7.4, 6.4, -3.6],
];

/// Move `pos` by `forward`/`side` intent over `dt` at `SPEED`, sliding
/// along walls. Input direction is normalized but its length (analog
/// magnitude, capped at 1) is preserved. Invalid input (NaN/inf, dt
/// not finite or <= 0) is a no-op.
pub fn advance(pos: [f32; 3], forward: f32, side: f32, dt: f32) -> [f32; 3] {
    if !dt.is_finite()
        || dt <= 0.0
        || !pos.iter().all(|v| v.is_finite())
        || !forward.is_finite()
        || !side.is_finite()
    {
        return pos;
    }

    let len = (forward * forward + side * side).sqrt();
    let (f, s) = if len > 0.0 {
        let scale = len.min(1.0) / len;
        (forward * scale, side * scale)
    } else {
        (0.0, 0.0)
    };

    // +Y forward, +X right.
    let dx = s * SPEED * dt;
    let dy = f * SPEED * dt;

    // Sweep: substep so a huge dt cannot tunnel through a wall.
    let dist = (dx * dx + dy * dy).sqrt();
    let steps = (dist / (RADIUS * 0.5)).ceil().max(1.0) as i32;
    let (sx, sy) = (dx / steps as f32, dy / steps as f32);
    let (mut x, mut y) = (pos[0], pos[1]);
    for _ in 0..steps {
        x += sx;
        y += sy;
        for _ in 0..2 {
            for w in WALLS {
                let (cx, cy) = (x.clamp(w[0], w[2]), y.clamp(w[1], w[3]));
                let (ddx, ddy) = (x - cx, y - cy);
                let d2 = ddx * ddx + ddy * ddy;
                if d2 >= RADIUS * RADIUS {
                    continue;
                }
                if d2 > 1e-12 {
                    let d = d2.sqrt();
                    x = cx + ddx / d * RADIUS;
                    y = cy + ddy / d * RADIUS;
                } else {
                    // Center inside the rect: eject along the smallest penetration.
                    let pens = [
                        (0, x - w[0] + RADIUS),
                        (1, w[2] - x + RADIUS),
                        (2, y - w[1] + RADIUS),
                        (3, w[3] - y + RADIUS),
                    ];
                    let (axis, _) = *pens.iter().min_by_key(|(_, p)| p.to_bits()).unwrap();
                    match axis {
                        0 => x = w[0] - RADIUS,
                        1 => x = w[2] + RADIUS,
                        2 => y = w[1] - RADIUS,
                        _ => y = w[3] + RADIUS,
                    }
                }
            }
        }
    }
    [x, y, 0.0]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn diagonal_is_normalized() {
        let p = advance(START, 1.0, 1.0, 0.2);
        let d = ((p[0] - START[0]).powi(2) + (p[1] - START[1]).powi(2)).sqrt();
        assert!(near(d, 1.0), "moved {d}");
    }

    #[test]
    fn analog_length_is_preserved() {
        // Half-deflection moves at half speed.
        let p = advance(START, 0.5, 0.0, 0.2);
        assert!(near(p[1] - START[1], 0.5), "moved {}", p[1] - START[1]);
    }

    #[test]
    fn forward_is_plus_y() {
        let p = advance(START, 1.0, 0.0, 0.2);
        assert!(near(p[1] - START[1], 1.0));
        assert!(near(p[0], START[0]));
    }

    #[test]
    fn invalid_input_is_noop() {
        for (f, s, dt) in [
            (1.0, 0.0, 0.0),
            (1.0, 0.0, -1.0),
            (1.0, 0.0, f32::INFINITY),
            (1.0, 0.0, f32::NAN),
            (f32::NAN, 0.0, 1.0),
            (0.0, f32::INFINITY, 1.0),
        ] {
            let p = advance(START, f, s, dt);
            assert!(p.iter().zip(START).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        let bad_pos = [f32::NAN, 0.0, 0.0];
        let p = advance(bad_pos, 1.0, 0.0, 1.0);
        assert!(p
            .iter()
            .zip(bad_pos)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn z_stays_zero() {
        let p = advance(START, 1.0, 1.0, 0.5);
        assert_eq!(p[2], 0.0);
    }

    #[test]
    fn wall_stops_motion() {
        // Walk straight into the left border wall (xmin -11.4): lands at its face.
        let mut p = START;
        p[0] = -11.0;
        let p2 = advance(p, 0.0, -1.0, 1.0);
        assert!(near(p2[0], -11.4 + RADIUS), "x {}", p2[0]);
        assert!(near(p2[1], p[1]));
    }

    #[test]
    fn sliding_along_wall_keeps_other_axis() {
        // Press down-left into the bottom border: y pinned, x slides.
        let mut p = START;
        p[1] = -7.2;
        let p2 = advance(p, -1.0, 1.0, 0.4);
        assert!(p2[1] >= -7.4 + RADIUS - 1e-3, "y {}", p2[1]);
        assert!(p2[0] > p[0], "x should slide, got {}", p2[0]);
    }

    #[test]
    fn long_step_never_tunnels() {
        // Huge dt toward the left border still lands at its face.
        let mut p = START;
        p[0] = -11.0;
        let p2 = advance(p, 0.0, -1.0, 100.0);
        assert!(p2[0] >= -11.4 - RADIUS - 1e-3, "x {}", p2[0]);
    }

    #[test]
    fn start_position_is_collision_free() {
        let p = advance(START, 0.0, 0.0, 1.0);
        assert!(near(p[0], START[0]) && near(p[1], START[1]));
    }

    #[test]
    fn open_field_moves_freely() {
        let p = advance(START, 0.0, 1.0, 0.4);
        assert!(near(p[0] - START[0], 2.0));
    }
}
