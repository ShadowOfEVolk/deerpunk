//! Client debug infobox (`cl_showfps` / `cl_showpos` / `net_show`) — Nuklear overlay.

use crate::compass;
use deerpunk_engine_common::components::TransformComponent;
use deerpunk_engine_common::physics::CharacterController;
use deerpunk_engine_common::world::World;
use deerpunk_engine_server::client_net::ConnectionWarning;
use glam::{EulerRot, Quat, Vec3};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const SAMPLE: Duration = Duration::from_millis(250);
const WINDOW: Duration = Duration::from_secs(10);

struct FpsSample {
    end: Instant,
    elapsed: Duration,
    frames: u32,
}

/// One counter per client. Rate samples, not individual frame reciprocals,
/// keep the extrema comparable to the current reading.
#[derive(Default)]
pub struct FpsCounter {
    start: Option<Instant>,
    frames: u32,
    samples: VecDeque<FpsSample>,
    line: String,
}

impl FpsCounter {
    /// `None` while hidden: do not count the gap when the overlay returns.
    pub fn lines(&mut self, frame_start: Option<Instant>) -> &[String] {
        use std::fmt::Write;

        let Some(now) = frame_start else {
            self.start = None;
            self.frames = 0;
            self.samples.clear();
            self.line.clear();
            return &[];
        };
        let Some(start) = self.start else {
            self.start = Some(now);
            return &[];
        };
        self.frames += 1;
        let elapsed = now - start;
        if elapsed >= SAMPLE {
            self.samples.push_back(FpsSample {
                end: now,
                elapsed,
                frames: self.frames,
            });
            self.start = Some(now);
            self.frames = 0;
            while self.samples.front().is_some_and(|s| now - s.end >= WINDOW) {
                self.samples.pop_front();
            }

            let (mut frames, mut time) = (0, Duration::ZERO);
            let (mut min, mut max, mut cur) = (f64::INFINITY, 0.0_f64, 0.0);
            for sample in &self.samples {
                frames += sample.frames;
                time += sample.elapsed;
                cur = f64::from(sample.frames) / sample.elapsed.as_secs_f64();
                min = min.min(cur);
                max = max.max(cur);
            }
            let avg = f64::from(frames) / time.as_secs_f64();
            self.line.clear();
            let _ = write!(
                self.line,
                "FPS cur {cur:3.0} | {}s max {max:3.0}  avg {avg:3.0}  min {min:3.0}",
                WINDOW.as_secs()
            );
        }
        if self.line.is_empty() {
            &[]
        } else {
            std::slice::from_ref(&self.line)
        }
    }
}

/// Extra lines from host (`net_show`).
#[derive(Clone, Debug, Default)]
pub struct NetHudInfo {
    pub lines: Vec<String>,
}

/// Draw top-left HUD. Call only inside the host UI frame.
///
/// `view_yaw` / `view_pitch` — client view stamp (radians).
/// `view_pose` — world-space pose of the active view camera (eye position
/// + world rotation); the basis-derived `viewang` / `viewpos` lines come
/// from it, so they always match what the renderer's camera sees
/// (possessed view camera as well as freecam).
/// `compass_frame` — dial frame from [`crate::compass::prepare`]; `Some`
/// adds the compass dial as a final image row (and keeps the overlay alive
/// when there are no text lines).
/// `systems` — server ECS-systems section lines (`sv_showsystems`).
/// `lightgrid` — client light grid stats (`r_lightgridspeeds`).
pub fn tick(
    fps_lines: &[String],
    show_pos: i32,
    world: &World,
    local_entity: Option<u64>,
    view_yaw: f32,
    view_pitch: f32,
    view_pose: Option<(Vec3, Quat)>,
    net: Option<&NetHudInfo>,
    render: Option<&[String]>,
    phys: Option<&[String]>,
    systems: Option<&[String]>,
    lightgrid: Option<&[String]>,
    compass_frame: Option<usize>,
) {
    let net_lines = net.map(|n| n.lines.as_slice()).unwrap_or(&[]);
    let render_lines = render.unwrap_or(&[]);
    let phys_lines = phys.unwrap_or(&[]);
    let systems_lines = systems.unwrap_or(&[]);
    let lightgrid_lines = lightgrid.unwrap_or(&[]);
    if fps_lines.is_empty()
        && show_pos <= 0
        && net_lines.is_empty()
        && render_lines.is_empty()
        && phys_lines.is_empty()
        && systems_lines.is_empty()
        && lightgrid_lines.is_empty()
        && compass_frame.is_none()
    {
        return;
    }

    let mut pos_lines: Vec<String> = Vec::new();

    if show_pos > 0 {
        let (pos, body_yaw) = local_pose(world, local_entity);
        let to_deg = 180.0 / std::f32::consts::PI;
        let ang_y = body_yaw * to_deg;
        let view_p = view_pitch * to_deg;
        let view_y = view_yaw * to_deg;

        if let Some(p) = pos {
            pos_lines.push(format!("pos:  {:.2} {:.2} {:.2}", p[0], p[1], p[2]));
        } else {
            pos_lines.push("pos:  —".into());
        }
        pos_lines.push(format!("ang:  {:.2} {:.2} {:.2}", 0.0, ang_y, 0.0));
        pos_lines.push(format!("view: {view_p:.2} {view_y:.2} {:.2}", 0.0));
        // Active view camera (what the renderer sees): world eye position and
        // the view basis angles in engine convention (deg). glam returns the
        // tuple in variant order, so `EulerRot::ZXY` gives (z, x, y) = the
        // view composition Rz(-yaw)·Rx(pitch)·Ry(roll) exactly.
        if let Some((eye, rot)) = view_pose {
            let (wz, pitch, roll) = rot.to_euler(EulerRot::ZXY);
            pos_lines.push(format!(
                "viewang: {:.2} {:.2} {:.2}",
                pitch * to_deg,
                -wz * to_deg,
                roll * to_deg
            ));
            pos_lines.push(format!("viewpos: {:.2} {:.2} {:.2}", eye.x, eye.y, eye.z));
        } else {
            pos_lines.push("viewang: —".into());
            pos_lines.push("viewpos: —".into());
        }

        if show_pos >= 2 {
            if let Some((v, grounded)) = local_move_state(world, local_entity) {
                let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if show_pos >= 3 {
                    pos_lines.push(format!(
                        "vel:  {:.2} {:.2} {:.2} ({speed:.2})",
                        v[0], v[1], v[2]
                    ));
                } else {
                    pos_lines.push(format!("vel:  {speed:.2}"));
                }
                pos_lines.push(format!("onground: {}", if grounded { 1 } else { 0 }));
            } else {
                pos_lines.push("vel:  —".into());
            }
        }
    }

    // Sections top to bottom; a separator follows a section when any later
    // section is non-empty.
    let sections: [&[String]; 7] = [
        fps_lines,
        &pos_lines,
        net_lines,
        render_lines,
        phys_lines,
        systems_lines,
        lightgrid_lines,
    ];
    let filled = sections.map(|s| !s.is_empty());
    let lines: usize = sections.iter().map(|s| s.len()).sum();
    let mut seps = 0;
    for i in 0..sections.len() {
        if filled[i] && filled[i + 1..].iter().any(|&f| f) {
            seps += 1;
        }
    }
    // The compass dial rides below the text lines as its own image row.
    let dial_h = compass_frame.map(|_| compass::DIAL_ROW).unwrap_or(0.0);
    if compass_frame.is_some() && lines > 0 {
        seps += 1;
    }
    let h = lines as f32 * 14.0 + seps as f32 * 7.0 + 8.0 + dial_h;
    // Full width once text joins the dial; snug around the square dial when
    // it is the only content (the image row keeps its own width either way).
    let w = if lines > 0 {
        420.0
    } else {
        compass::DIAL_ROW + 16.0
    };
    if !begin_overlay("##infobox", 8.0, 8.0, w, h) {
        return;
    }
    for (i, section) in sections.iter().enumerate() {
        for line in *section {
            text(line);
        }
        if filled[i] && filled[i + 1..].iter().any(|&f| f) {
            separator();
        }
    }
    if let Some(frame) = compass_frame {
        if lines > 0 {
            separator();
        }
        compass::draw(frame);
    }
    end_window();
}

fn local_pose(world: &World, local_entity: Option<u64>) -> (Option<[f32; 3]>, f32) {
    let Some(ent) = local_entity else {
        return (None, 0.0);
    };
    let tid = world.component_init::<TransformComponent>();
    let Some(t) = world.get::<TransformComponent>(ent, tid) else {
        return (None, 0.0);
    };
    let yaw = -2.0 * t.rotation.z.atan2(t.rotation.w);
    (Some(t.position.to_array()), yaw)
}

fn local_move_state(world: &World, local_entity: Option<u64>) -> Option<([f32; 3], bool)> {
    let ent = local_entity?;
    let cc_id = world.component_init::<CharacterController>();
    world
        .get::<CharacterController>(ent, cc_id)
        .map(|cc| (cc.velocity, cc.grounded != 0))
}

fn begin_overlay(name: &str, x: f32, y: f32, w: f32, h: f32) -> bool {
    deerpunk_engine_renderer::host_ui::begin_overlay(name, x, y, w, h)
}

/// Top-right connection alert, independent of the debug cvars (`net_show`,
/// `cl_showfps`, …). Call inside the host UI frame.
///
/// `perf` — low server tickrate stats; shown alongside the
/// connection warning, suppressed while the server is lost.
/// `avoid` — fastpanel screen rect; the alert drops below it when both
/// anchor top-right.
pub fn connection_alert(
    warning: Option<ConnectionWarning>,
    perf: Option<&str>,
    avoid: Option<[f32; 4]>,
) {
    use deerpunk_engine_renderer::host_ui;
    const AMBER: [f32; 3] = [1.0, 0.804, 0.314];
    let lost = matches!(warning, Some(ConnectionWarning::Lost));
    let rows = if lost {
        1
    } else {
        2 * (usize::from(warning.is_some()) + usize::from(perf.is_some()))
    };
    if rows == 0 {
        return;
    }
    let font = host_ui::console_font_height();
    let scale = font / 13.0;
    let [sw, sh] = host_ui::screen();
    let margin = 8.0 * scale;
    let stats_width = if lost {
        0.0
    } else {
        perf.map_or(0, str::len) as f32 * font * 0.62
    };
    let w = ((188.0 * scale).max(stats_width) + 16.0).min(sw - margin * 2.0);
    let h = (font + 2.0) * rows as f32 + 12.0;
    let x = sw - w - margin;
    let mut y = margin;
    if let Some([ax, ay, aw, ah]) = avoid {
        if x < ax + aw && x + w > ax && y < ay + ah {
            y = (ay + ah + margin).min(sh - h - margin).max(margin);
        }
    }
    if !begin_overlay("##netalert", x, y, w, h) {
        return;
    }
    if lost {
        host_ui::alert_label("Connection to server lost", [1.0, 0.325, 0.278]);
    } else {
        if let Some(ConnectionWarning::Poor {
            rtt_ms,
            loss_percent,
        }) = warning
        {
            host_ui::alert_label("Poor connection", AMBER);
            host_ui::alert_label(&format!("{rtt_ms:.0} ms  {loss_percent:.0}% loss"), AMBER);
        }
        if let Some(stats) = perf {
            host_ui::alert_label("Low server tickrate", AMBER);
            host_ui::alert_label(stats, AMBER);
        }
    }
    end_window();
}

fn end_window() {
    deerpunk_engine_renderer::host_ui::end_window();
}

fn text(s: &str) {
    deerpunk_engine_renderer::host_ui::label(s);
}
fn text_colored(s: &str, rgba: [f32; 4]) {
    deerpunk_engine_renderer::host_ui::label_colored(s, rgba);
}

fn separator() {
    deerpunk_engine_renderer::host_ui::separator();
}
