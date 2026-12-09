//! Skeletal animation playback state. Engine component on a `SkinnedMesh3D`
//! entity; the client animation system samples the referenced clips each
//! frame and writes the entity's bone palette.

/// Clips one player can reference (fixed POD array size). Sized to the
/// `u8` range of [`AnimationPlayer::clip`]/`clip_count`: studio models carry
/// up to ~100 sequences, and a player with a small cap silently drops the
/// tail of a big model.
pub const ANIM_MAX_CLIPS: usize = 255;

/// Blend layers above the base layer (layer 0 is the base: the player's own
/// `clip`/`time`/`speed`/`loop_mode`/fade fields). Three upper layers cover
/// the usual locomotion + aim + look mix; adding more grows the component
/// for every skinned entity.
pub const ANIM_UPPER_LAYERS: usize = 3;

/// Clip clock behaviour at the end of a clip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum AnimLoopMode {
    /// Wrap around and keep playing.
    #[default]
    Loop = 0,
    /// Clamp at the last frame and stop playing.
    Once = 1,
    /// Reverse direction at both ends and keep playing.
    PingPong = 2,
}

impl AnimLoopMode {
    /// From the stored byte; unknown values fall back to [`AnimLoopMode::Loop`]
    /// (external input must not produce invalid state).
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Once,
            2 => Self::PingPong,
            _ => Self::Loop,
        }
    }
}

/// One blend layer above the base layer. POD ([`AnimationPlayer::upper`]).
///
/// A layer samples its own clip on its own clock and blends over the base
/// through its per-joint influence mask: joints whose mask bit is set show
/// `lerp(base, layer, weight / (1 + weight))` (the blend normalizes weights
/// per joint), all other joints keep the base pose exactly. `weight = 0` is
/// the layer's off switch — an unset layer costs nothing.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimLayer {
    /// Clip index into [`AnimationPlayer::clips`]; `>= clip_count` = inactive.
    pub clip: u8,
    /// [`AnimLoopMode`] as a byte — the layer's own clock behaviour (an aim
    /// pose is typically [`AnimLoopMode::Once`], a gait cycle
    /// [`AnimLoopMode::Loop`]).
    pub loop_mode: u8,
    /// Layer clock (seconds, in clip space after loop wrapping), advanced by
    /// the engine while the player is playing; readable for foot-contact
    /// style cues. The game may also write it to seek the layer.
    pub time: f32,
    /// Influence weight; `0` = layer off.
    pub weight: f32,
    /// Playback rate multiplier — the generic gaitsequence input: a game
    /// driving locomotion by distance sets `rate = speed / stride_length`.
    pub rate: f32,
    /// Per-joint influence, bit `j` = caller joint `j` driven by this layer —
    /// the same joint order the game uses for `PoseOverride` bones and the
    /// mesh's `JOINTS_0`. 256 bits cover the skeleton joint cap; bits beyond
    /// the skeleton's joint count are ignored. All-ones = the whole body
    /// (the default).
    pub joints: [u64; 4],
}

impl Default for AnimLayer {
    /// Off, full-body influence: a layer the game only sets `clip` and
    /// `weight` on drives every joint.
    fn default() -> Self {
        Self {
            clip: 0,
            loop_mode: AnimLoopMode::Loop as u8,
            time: 0.0,
            weight: 0.0,
            rate: 1.0,
            joints: [u64::MAX; 4],
        }
    }
}

impl AnimLayer {
    /// Whether the layer blends at all: weight set and clip index valid.
    /// The engine additionally skips a layer whose clip handle is stale or
    /// empty, degrading to the base pose.
    pub fn is_active(&self, clip_count: u8) -> bool {
        self.weight > 0.0 && (self.clip as usize) < clip_count as usize
    }

    /// Sets one joint's influence bit. Out-of-range joints (the masks cover
    /// 256 joints) are ignored.
    pub fn set_joint(&mut self, joint: usize, influence: bool) {
        if let Some(word) = self.joints.get_mut(joint / 64) {
            let bit = 1u64 << (joint % 64);
            if influence {
                *word |= bit;
            } else {
                *word &= !bit;
            }
        }
    }
}

/// Playback state for one skinned mesh. POD: game libraries set it through
/// `v1:client_world:set`, the engine animation system advances it.
///
/// Playback is layered: layer 0 is the base (the `clip` / `time` / `speed` /
/// `loop_mode` / fade fields below), [`AnimationPlayer::upper`] holds up to
/// [`ANIM_UPPER_LAYERS`] extra layers that blend on top of it — the generic
/// mechanism behind a "run + aim" or "walk + look" mix. The system evaluates
/// the base exactly as it always has; a layer contributes only while
/// [`AnimLayer::weight`] is set and its clip index is valid.
///
/// Resource handles (`skeleton` / `bind_pose` / `clips`) come from the
/// `v1:anim` MethodDB binds. Defaults describe an inactive player — no
/// resources, not playing — which the system skips entirely, leaving the
/// bone palette (the bind pose) untouched.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimationPlayer {
    /// Skeleton resource (`v1:anim:skeleton_load`); `0` = none.
    pub skeleton: u32,
    /// Inverse-bind palette (`v1:anim:bind_set`), one matrix per joint in
    /// palette order; `0` = none.
    pub bind_pose: u32,
    /// Clip handles in `v1:anim:animation_load` order; `[0..clip_count]` valid.
    pub clips: [u32; ANIM_MAX_CLIPS],
    /// Active clip index into `clips`.
    pub clip: u8,
    /// Valid entries in `clips` (clamped to `ANIM_MAX_CLIPS`).
    pub clip_count: u8,
    /// Clip the current crossfade blends away from (used while fading).
    pub fade_from_clip: u8,
    /// [`AnimLoopMode`] as a byte.
    pub loop_mode: u8,
    /// `1` = advancing; `0` = hold (the system writes nothing).
    pub playing: u8,
    /// Playback clock (seconds, in clip space after loop wrapping).
    pub time: f32,
    /// Playback rate multiplier (`1` = authored speed, `0` = frozen pose).
    pub speed: f32,
    /// Clock of the fade-from clip while a crossfade runs (seconds).
    pub fade_from_time: f32,
    /// Blend weight of the target clip, ramped `0 → 1` over the fade.
    pub fade_weight: f32,
    /// Crossfade length in seconds; `0` = no fade running.
    pub fade_duration: f32,
    /// Blend layers above the base. All default to off; the base layer alone
    /// reproduces the single-clip behaviour exactly.
    pub upper: [AnimLayer; ANIM_UPPER_LAYERS],
}

impl Default for AnimationPlayer {
    fn default() -> Self {
        Self {
            skeleton: 0,
            bind_pose: 0,
            clips: [0; ANIM_MAX_CLIPS],
            clip: 0,
            clip_count: 0,
            fade_from_clip: 0,
            loop_mode: AnimLoopMode::Loop as u8,
            playing: 0,
            time: 0.0,
            speed: 1.0,
            fade_from_time: 0.0,
            fade_weight: 0.0,
            fade_duration: 0.0,
            upper: [AnimLayer::default(); ANIM_UPPER_LAYERS],
        }
    }
}

impl AnimationPlayer {
    /// Player with the given resources, paused on clip `0` at time `0`.
    /// `clip_handles` beyond [`ANIM_MAX_CLIPS`] are dropped (a warning is the
    /// loader's job).
    pub fn new(skeleton: u32, bind_pose: u32, clip_handles: &[u32]) -> Self {
        let mut player = Self {
            skeleton,
            bind_pose,
            ..Self::default()
        };
        player.clip_count = clip_handles.len().min(ANIM_MAX_CLIPS).min(u8::MAX as usize) as u8;
        player.clips[..player.clip_count as usize]
            .copy_from_slice(&clip_handles[..player.clip_count as usize]);
        player
    }

    /// Whether the system can advance this player at all (resources set and
    /// at least one clip). `playing` decides per frame.
    pub fn has_resources(&self) -> bool {
        self.skeleton != 0 && self.clip_count > 0
    }

    /// A crossfade is running while its duration is set; the system clears
    /// `fade_duration` (and `fade_weight`) when the ramp completes.
    pub fn fade_active(&self) -> bool {
        self.fade_duration > 0.0
    }

    /// Handle of the active clip, or `0` when the index is out of range.
    pub fn clip_handle(&self) -> u32 {
        if (self.clip as usize) < self.clip_count as usize {
            self.clips[self.clip as usize]
        } else {
            0
        }
    }

    /// Handle of the fade-from clip, or `0` when out of range.
    pub fn fade_from_clip_handle(&self) -> u32 {
        if (self.fade_from_clip as usize) < self.clip_count as usize {
            self.clips[self.fade_from_clip as usize]
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_inactive() {
        let p = AnimationPlayer::default();
        assert!(!p.has_resources());
        assert_eq!(p.playing, 0);
        assert_eq!(p.speed, 1.0);
        assert_eq!(p.loop_mode, AnimLoopMode::Loop as u8);
        assert!(!p.fade_active());
        assert_eq!(p.clip_handle(), 0);
    }

    #[test]
    fn new_takes_first_clips_and_pauses() {
        let p = AnimationPlayer::new(7, 9, &[1, 2, 3]);
        assert!(p.has_resources());
        assert_eq!(p.playing, 0, "loader attaches paused");
        assert_eq!(p.clip_count, 3);
        assert_eq!(p.clips[..3], [1, 2, 3]);
        assert_eq!(p.clip_handle(), 1);
    }

    #[test]
    fn new_clips_at_capacity() {
        let many: Vec<u32> = (0..(ANIM_MAX_CLIPS as u32 + 3)).collect();
        let p = AnimationPlayer::new(1, 1, &many);
        assert_eq!(p.clip_count as usize, ANIM_MAX_CLIPS);
    }

    #[test]
    fn clip_handles_bounds_check() {
        let p = AnimationPlayer::new(1, 1, &[5, 6]);
        let mut wild = p;
        wild.clip = 5;
        assert_eq!(wild.clip_handle(), 0);
        wild.fade_from_clip = 1;
        assert_eq!(wild.fade_from_clip_handle(), 6);
    }

    #[test]
    fn loop_mode_from_u8_falls_back_to_loop() {
        assert_eq!(AnimLoopMode::from_u8(0), AnimLoopMode::Loop);
        assert_eq!(AnimLoopMode::from_u8(1), AnimLoopMode::Once);
        assert_eq!(AnimLoopMode::from_u8(2), AnimLoopMode::PingPong);
        assert_eq!(AnimLoopMode::from_u8(200), AnimLoopMode::Loop);
    }

    #[test]
    fn layer_default_is_off_and_full_body() {
        let layer = AnimLayer::default();
        assert_eq!(layer.weight, 0.0, "an unset layer must cost nothing");
        assert_eq!(layer.rate, 1.0, "authored speed by default");
        assert_eq!(layer.loop_mode, AnimLoopMode::Loop as u8);
        assert_eq!(layer.joints, [u64::MAX; 4], "influence covers every joint");
        assert!(!layer.is_active(3), "weight 0 = off");
        let mut on = layer;
        on.weight = 1.0;
        assert!(on.is_active(3));
        on.clip = 3;
        assert!(!on.is_active(3), "clip index must be below clip_count");
    }

    #[test]
    fn layer_mask_bits_map_one_bit_per_joint() {
        let mut layer = AnimLayer::default();
        layer.set_joint(0, false);
        layer.set_joint(65, false);
        assert_eq!(layer.joints[0], u64::MAX & !1);
        assert_eq!(
            layer.joints[1],
            u64::MAX & !(1 << 1),
            "neighbours untouched"
        );
        layer.set_joint(65, true);
        assert_eq!(layer.joints[1], u64::MAX, "re-setting restores the bit");
        // Beyond the 256-joint mask: a no-op, never a panic.
        layer.set_joint(300, false);
        layer.set_joint(256, true);
        assert_eq!(
            layer.joints,
            [u64::MAX & !1, u64::MAX, u64::MAX, u64::MAX],
            "only joint 0 stays cleared"
        );
    }

    /// The struct crosses the host ⇄ gamelib FFI as raw memory: `upper` must
    /// be the last field so the pre-layer prefix layout is unchanged, and the
    /// documented layer size (48 B: 2×u8 + pad, 3×f32, 32 B mask) must not
    /// drift silently.
    #[test]
    fn layout_is_prefix_stable_and_layer_size_matches_docs() {
        assert_eq!(std::mem::size_of::<AnimLayer>(), 48);
        let base_end =
            std::mem::offset_of!(AnimationPlayer, fade_duration) + std::mem::size_of::<f32>();
        assert_eq!(
            std::mem::offset_of!(AnimationPlayer, upper),
            base_end,
            "upper must directly follow the base fields"
        );
        assert_eq!(
            std::mem::size_of::<AnimationPlayer>(),
            base_end + ANIM_UPPER_LAYERS * std::mem::size_of::<AnimLayer>()
        );
        assert_eq!(AnimationPlayer::default().upper.len(), ANIM_UPPER_LAYERS);
    }
}
