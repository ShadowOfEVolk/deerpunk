//! Debug compass (`cl_showcompass`) — a kitschy QuArK-style dial embedded in
//! the client debug infobox overlay (`cl_showfps` / `cl_showpos`).
//!
//! The dial strip is 24 pre-rotated 96×96 frames in 15° steps (QuArK
//! compass dials). Frame `f` shows the heading needle at azimuth `f·15°`
//! measured counter-clockwise from screen-east; frame 0 points east, which
//! was verified by decoding the asset (needle centroid lies exactly on the
//! image row centre, to the right — azimuth 0°). The frame is therefore
//! picked so the needle matches the view azimuth (CCW from east) of the
//! active world-layer camera — the same rotation the renderer uses
//! (view forward = camera rotation · +Y, see
//! [`deerpunk_engine_common::coord::view_matrix_z_up_rh`]), so no constant
//! offset is needed: `frame = azimuth / 15°`.

deerpunk_engine_common::cvar_def!(
    "cl_showcompass",
    "0",
    "Show the QuArK-style debug compass overlay (0=off, 1=on).",
    RENDERINFO
);

use deerpunk_engine_common::cvar_def::RENDERINFO;
use deerpunk_engine_renderer::host_ui as ui;
use deerpunk_engine_renderer::Renderer;
use glam::{Quat, Vec3};
use std::sync::LazyLock;

/// Embedded compass strip: 24 frames of 96×96 pixels.
const COMPASS_BMP: &[u8] = include_bytes!("assets/compass.bmp");

/// Dial tile size in pixels.
const FRAME_SIZE: i32 = 96;
/// Dial rotation step between frames, in degrees.
const FRAME_STEP_DEG: f32 = 15.0;
/// Link-time image tex id in the host UI renderer (0/1 is the baked atlas).
const IMAGE_TEX_ID: i32 = 2;
/// Infobox row height reserved for the dial (a square 96×96 frame).
pub(crate) const DIAL_ROW: f32 = FRAME_SIZE as f32;

/// Decoded strip, RGBA8, one row of frames. Decoded lazily on first draw or
/// test; `None` (warned once) on a decode failure so a broken asset only
/// costs the compass, not the frame.
static STRIP: LazyLock<Option<Strip>> = LazyLock::new(|| {
    let img = match image::load_from_memory(COMPASS_BMP) {
        Ok(img) => img.to_rgba8(),
        Err(e) => {
            log::warn!("[compass] strip decode failed: {e}");
            return None;
        }
    };
    Some(Strip {
        width: img.width(),
        height: img.height(),
        rgba: img.into_raw(),
    })
});

struct Strip {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
}

/// Dial frame index for a heading in degrees, counter-clockwise from
/// screen-east. Headings outside `[0, 360)` wrap.
pub fn frame_for_heading(heading_deg: f32) -> usize {
    let heading = heading_deg.rem_euclid(360.0).round() as usize;
    (heading % 360) / FRAME_STEP_DEG as usize
}

/// Upload the dial strip as the host UI link-time image and pick the frame
/// matching the view azimuth of `rotation` (view forward = rotation · +Y, see
/// [`deerpunk_engine_common::coord::view_matrix_z_up_rh`]). Call inside the
/// host UI frame before the infobox draw; returns the frame index to pass to
/// [`draw`], `None` when the strip failed to decode.
pub fn prepare(rotation: Quat, renderer: &mut Renderer) -> Option<usize> {
    let strip = STRIP.as_ref()?;
    let forward = rotation * Vec3::Y;
    let heading_deg = forward.y.atan2(forward.x).to_degrees();
    let frame = frame_for_heading(heading_deg);

    // No-op once uploaded; re-uploads automatically after a resize recreates
    // the host UI (and its textures).
    renderer.host_ui_set_image(&strip.rgba, strip.width, strip.height);

    Some(frame)
}

/// Draw dial `frame` into the currently open host UI window as one
/// [`DIAL_ROW`]-high row. Crate-internal companion of [`prepare`]; the
/// infobox owns the window, this only adds the image row.
pub(crate) fn draw(frame: usize) {
    let Some(strip) = STRIP.as_ref() else {
        return;
    };
    ui::image(
        IMAGE_TEX_ID,
        strip.width as i32,
        strip.height as i32,
        [frame as i32 * FRAME_SIZE, 0, FRAME_SIZE, FRAME_SIZE],
        DIAL_ROW,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The embedded strip decodes to 24 distinct 96x96 frames.
    #[test]
    fn strip_decodes_into_24_frames() {
        let strip = STRIP.as_ref().expect("embedded compass.bmp must decode");
        assert_eq!(strip.width, 24 * FRAME_SIZE as u32);
        assert_eq!(strip.height, FRAME_SIZE as u32);
        assert_eq!(strip.rgba.len(), (strip.width * strip.height * 4) as usize);
        let frame_bytes = (FRAME_SIZE * FRAME_SIZE * 4) as usize;
        let frame0 = &strip.rgba[..frame_bytes];
        let frame1 = &strip.rgba[frame_bytes..2 * frame_bytes];
        assert_ne!(frame0, frame1, "frames must be distinct dial rotations");
    }

    /// Needle azimuth per frame: 15 degrees per frame index, CCW from east.
    #[test]
    fn frame_math() {
        assert_eq!(frame_for_heading(0.0), 0);
        assert_eq!(frame_for_heading(45.0), 3);
        assert_eq!(frame_for_heading(90.0), 6);
        assert_eq!(frame_for_heading(359.0), 23);
        assert_eq!(frame_for_heading(-15.0), 23);
        assert_eq!(frame_for_heading(375.0), 1);
    }
}
