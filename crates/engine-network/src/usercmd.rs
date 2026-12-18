//! Client → server UserCmd (fixed 64-byte blob).
//!
//! Layout (little-endian). Schema negotiation on connect is reserved for later;
//! v1 client/server share this layout via the common crate.
//!
//! ```text
//! u16  version = 1
//! u16  flags / reserved
//! f32  yaw
//! f32  pitch
//! u64  buttons
//! f32  axes[4]   // 0=forward, 1=side, 2=up, 3=reserved
//! u32  sequence  // client cmd number (offset 36, GoldSrc-style ack)
//! f32  claimed_x,y,z  // offset 40 when `USERCMD_FLAG_CLAIMED_FEET`
//! f32  eye_height     // offset 52 when `USERCMD_FLAG_EYE_HEIGHT` (reserved pad)
//! u32  duration_us    // offset 56 when timed; 0 = legacy zero-duration cmd
//! u8   pad[4]         // offset 60..64 trailing
//! ```

pub const USERCMD_VERSION: u16 = 1;
pub const USERCMD_SIZE: usize = 64;
/// Ring size for outbound cmd history (`sequence & (N-1)`).
pub const USERCMD_RING_SIZE: usize = 64;
pub const USERCMD_RING_MASK: usize = USERCMD_RING_SIZE - 1;

/// Max commands in one `CLC::UserCmd` batch payload.
pub const USERCMD_MAX_BATCH: usize = 16;
/// Inclusive upper bound for a timed cmd (`duration_us`; 0 means legacy).
pub const USERCMD_MAX_DURATION_US: u32 = 100_000;

pub const AXIS_FORWARD: usize = 0;
pub const AXIS_SIDE: usize = 1;
pub const AXIS_UP: usize = 2;
pub const AXIS_RESERVED: usize = 3;
pub const AXIS_COUNT: usize = 4;

pub const BUTTON_ATTACK: u64 = 1 << 0;
pub const BUTTON_JUMP: u64 = 1 << 1;
pub const BUTTON_DUCK: u64 = 1 << 2;
pub const BUTTON_FORWARD: u64 = 1 << 3;
pub const BUTTON_BACK: u64 = 1 << 4;
pub const BUTTON_MOVELEFT: u64 = 1 << 5;
pub const BUTTON_MOVERIGHT: u64 = 1 << 6;
pub const BUTTON_USE: u64 = 1 << 7;
pub const BUTTON_SPEED: u64 = 1 << 8;
/// Secondary attack (typically mouse2): place block in voxel games.
pub const BUTTON_ATTACK2: u64 = 1 << 9;
/// Tertiary attack (typically mouse3): pick block / tool action.
pub const BUTTON_ATTACK3: u64 = 1 << 10;
pub const BUTTON_DROP: u64 = 1 << 11;

/// Client sends feet with the cmd — client-authoritative movement.
pub const USERCMD_FLAG_CLAIMED_FEET: u16 = 1 << 0;
/// Client reports being on ground (rides with the claimed feet).
pub const USERCMD_FLAG_GROUNDED: u16 = 1 << 1;
/// Client shipped its predicted eye height (offset 52, reserved pad bytes).
pub const USERCMD_FLAG_EYE_HEIGHT: u16 = 1 << 2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UserCmd {
    pub version: u16,
    pub flags: u16,
    pub yaw: f32,
    pub pitch: f32,
    pub buttons: u64,
    pub axes: [f32; AXIS_COUNT],
    /// Monotonic per client; server echoes ack via [`super::move_ack::UserCmdAckRpc`].
    pub sequence: u32,
    pub claimed_feet: [f32; 3],
    /// Decoded from [`USERCMD_FLAG_GROUNDED`].
    pub grounded: bool,
    /// Client-predicted eye height above the feet; read via [`UserCmd::eye_height`].
    /// `0.0` when [`USERCMD_FLAG_EYE_HEIGHT`] is absent.
    pub eye_height: f32,
    /// Simulated duration in microseconds. `0` = legacy zero-duration cmd.
    pub duration_us: u32,
}

impl UserCmd {
    /// Max commands in one `CLC::UserCmd` batch payload.
    pub const MAX_BATCH: usize = USERCMD_MAX_BATCH;
    /// Inclusive upper bound for a timed cmd (`duration_us`; 0 means legacy).
    pub const MAX_DURATION_US: u32 = USERCMD_MAX_DURATION_US;
}

impl Default for UserCmd {
    fn default() -> Self {
        Self {
            version: USERCMD_VERSION,
            flags: 0,
            yaw: 0.0,
            pitch: 0.0,
            buttons: 0,
            axes: [0.0; AXIS_COUNT],
            sequence: 0,
            claimed_feet: [0.0; 3],
            grounded: false,
            eye_height: 0.0,
            duration_us: 0,
        }
    }
}

impl UserCmd {
    pub fn set_claimed_feet(&mut self, feet: [f32; 3]) {
        self.flags |= USERCMD_FLAG_CLAIMED_FEET;
        self.claimed_feet = feet;
    }

    pub fn clear_claimed_feet(&mut self) {
        self.flags &= !USERCMD_FLAG_CLAIMED_FEET;
    }

    pub fn claimed_feet(&self) -> Option<[f32; 3]> {
        if self.flags & USERCMD_FLAG_CLAIMED_FEET != 0 {
            Some(self.claimed_feet)
        } else {
            None
        }
    }

    /// Client-shipped predicted eye height above the feet, when present.
    ///
    /// The wire is untrusted, so non-finite values are reported as absent
    /// (the caller falls back to its own standing eye height).
    pub fn eye_height(&self) -> Option<f32> {
        if self.flags & USERCMD_FLAG_EYE_HEIGHT != 0 && self.eye_height.is_finite() {
            Some(self.eye_height)
        } else {
            None
        }
    }

    pub fn set_eye_height(&mut self, eye_height: f32) {
        self.flags |= USERCMD_FLAG_EYE_HEIGHT;
        self.eye_height = eye_height;
    }

    /// Simulated duration in seconds: timed cmds map `duration_us`, legacy
    /// zero-duration cmds report `0.0`.
    pub fn duration_secs(&self) -> f32 {
        self.duration_us as f32 / 1_000_000.0
    }

    /// True when this cmd carries a positive simulated duration.
    pub fn is_timed(&self) -> bool {
        self.duration_us != 0
    }

    pub fn set_grounded(&mut self, grounded: bool) {
        if grounded {
            self.flags |= USERCMD_FLAG_GROUNDED;
        } else {
            self.flags &= !USERCMD_FLAG_GROUNDED;
        }
    }

    pub fn encode(&self) -> [u8; USERCMD_SIZE] {
        let mut out = [0u8; USERCMD_SIZE];
        out[0..2].copy_from_slice(&self.version.to_le_bytes());
        out[2..4].copy_from_slice(&self.flags.to_le_bytes());
        out[4..8].copy_from_slice(&self.yaw.to_le_bytes());
        out[8..12].copy_from_slice(&self.pitch.to_le_bytes());
        out[12..20].copy_from_slice(&self.buttons.to_le_bytes());
        for i in 0..AXIS_COUNT {
            let o = 20 + i * 4;
            out[o..o + 4].copy_from_slice(&self.axes[i].to_le_bytes());
        }
        out[36..40].copy_from_slice(&self.sequence.to_le_bytes());
        if self.flags & USERCMD_FLAG_CLAIMED_FEET != 0 {
            for i in 0..3 {
                let o = 40 + i * 4;
                out[o..o + 4].copy_from_slice(&self.claimed_feet[i].to_le_bytes());
            }
        }
        if self.flags & USERCMD_FLAG_EYE_HEIGHT != 0 {
            out[52..56].copy_from_slice(&self.eye_height.to_le_bytes());
        }
        out[56..60].copy_from_slice(&self.duration_us.to_le_bytes());
        out
    }

    /// Strict decode of one 64-byte blob. The wire is untrusted: version must
    /// match, yaw/pitch/axes/claimed feet/eye height must be finite, and the
    /// three movement axes must be within `[-1, 1]`.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < USERCMD_SIZE {
            return None;
        }
        let version = u16::from_le_bytes(bytes[0..2].try_into().ok()?);
        if version != USERCMD_VERSION {
            return None;
        }
        let flags = u16::from_le_bytes(bytes[2..4].try_into().ok()?);
        let yaw = f32::from_le_bytes(bytes[4..8].try_into().ok()?);
        let pitch = f32::from_le_bytes(bytes[8..12].try_into().ok()?);
        if !yaw.is_finite() || !pitch.is_finite() {
            return None;
        }
        let buttons = u64::from_le_bytes(bytes[12..20].try_into().ok()?);
        let mut axes = [0.0f32; AXIS_COUNT];
        for (i, axis) in axes.iter_mut().enumerate() {
            let o = 20 + i * 4;
            *axis = f32::from_le_bytes(bytes[o..o + 4].try_into().ok()?);
            if !axis.is_finite() || *axis < -1.0 || *axis > 1.0 {
                return None;
            }
        }
        let sequence = u32::from_le_bytes(bytes[36..40].try_into().ok()?);
        let mut claimed_feet = [0.0f32; 3];
        if flags & USERCMD_FLAG_CLAIMED_FEET != 0 {
            for (i, axis) in claimed_feet.iter_mut().enumerate() {
                let o = 40 + i * 4;
                *axis = f32::from_le_bytes(bytes[o..o + 4].try_into().ok()?);
                if !axis.is_finite() {
                    return None;
                }
            }
        }
        let eye_height = if flags & USERCMD_FLAG_EYE_HEIGHT != 0 {
            let h = f32::from_le_bytes(bytes[52..56].try_into().ok()?);
            if !h.is_finite() {
                return None;
            }
            h
        } else {
            0.0
        };
        let duration_us = u32::from_le_bytes(bytes[56..60].try_into().ok()?);
        if duration_us > USERCMD_MAX_DURATION_US {
            return None;
        }
        Some(Self {
            grounded: flags & USERCMD_FLAG_GROUNDED != 0,
            version,
            flags,
            yaw,
            pitch,
            buttons,
            axes,
            sequence,
            claimed_feet,
            eye_height,
            duration_us,
        })
    }

    /// Encode consecutive blobs for one `CLC::UserCmd` payload (in send order).
    pub fn encode_batch(cmds: &[UserCmd]) -> Vec<u8> {
        let mut out = Vec::with_capacity(cmds.len() * USERCMD_SIZE);
        for cmd in cmds {
            out.extend_from_slice(&cmd.encode());
        }
        out
    }

    /// Decode a `CLC::UserCmd` payload of consecutive 64-byte blobs as a batch.
    ///
    /// Legacy payloads (one zero-duration blob) keep working; any multi-cmd
    /// batch must be all timed with contiguous strictly increasing positive
    /// sequences. The whole packet is validated up front: any malformed blob
    /// rejects the entire payload (`None`). The iterator borrows the payload —
    /// no heap allocation.
    pub fn decode_batch(payload: &[u8]) -> Option<UserCmdBatch<'_>> {
        if payload.is_empty() || !payload.len().is_multiple_of(USERCMD_SIZE) {
            return None;
        }
        let count = payload.len() / USERCMD_SIZE;
        if count > USERCMD_MAX_BATCH {
            return None;
        }
        let timed = count > 1 || duration_us_at(&payload[..USERCMD_SIZE]) != 0;
        if timed {
            // Validate everything before handing out an iterator.
            let mut expected = u32::from_le_bytes(payload[36..40].try_into().ok()?).max(1);
            for chunk in payload.chunks(USERCMD_SIZE) {
                let cmd = UserCmd::decode(chunk)?;
                if !cmd.is_timed() || cmd.sequence != expected {
                    return None;
                }
                expected = expected.wrapping_add(1);
            }
        }
        Some(UserCmdBatch { payload, next: 0 })
    }

    /// CLC packet: `CLC::UserCmd` byte + batch payload (legacy single blob).
    pub fn encode_clc_packet(&self) -> [u8; 1 + USERCMD_SIZE] {
        let mut pkt = [0u8; 1 + USERCMD_SIZE];
        pkt[0] = super::protocol::CLC::UserCmd as u8;
        pkt[1..].copy_from_slice(&self.encode());
        pkt
    }

    pub fn decode_clc_packet(packet: &[u8]) -> Option<Self> {
        if packet.is_empty() {
            return None;
        }
        if packet[0] != super::protocol::CLC::UserCmd as u8 {
            return None;
        }
        Self::decode(&packet[1..])
    }
}

/// Zero-copy read of `duration_us` (offset 56) from one 64-byte blob.
fn duration_us_at(blob: &[u8]) -> u32 {
    u32::from_le_bytes(blob[56..60].try_into().unwrap_or([0; 4]))
}

/// Validated iterator over a `CLC::UserCmd` batch payload (no heap).
///
/// `UserCmd::decode_batch` checked every blob and the sequence run before
/// this exists, so per-item decode failures are impossible in practice.
pub struct UserCmdBatch<'a> {
    payload: &'a [u8],
    next: usize,
}

impl Iterator for UserCmdBatch<'_> {
    type Item = UserCmd;

    fn next(&mut self) -> Option<UserCmd> {
        let start = self.next * USERCMD_SIZE;
        if start >= self.payload.len() {
            return None;
        }
        self.next += 1;
        UserCmd::decode(&self.payload[start..start + USERCMD_SIZE])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let mut cmd = UserCmd {
            yaw: 1.25,
            pitch: -0.5,
            buttons: BUTTON_USE | BUTTON_SPEED,
            ..UserCmd::default()
        };
        cmd.axes[AXIS_FORWARD] = 1.0;
        cmd.axes[AXIS_SIDE] = -0.5;
        let bytes = cmd.encode();
        assert_eq!(bytes.len(), USERCMD_SIZE);
        let back = UserCmd::decode(&bytes).unwrap();
        assert_eq!(back, cmd);
        let pkt = cmd.encode_clc_packet();
        assert_eq!(UserCmd::decode_clc_packet(&pkt), Some(cmd));
    }

    #[test]
    fn legacy_command_has_no_eye_height() {
        let cmd = UserCmd::default();
        assert_eq!(cmd.eye_height(), None);
        // Reserved bytes stay zero when the flag is absent.
        assert_eq!(cmd.encode()[52..56], [0; 4]);
        let back = UserCmd::decode(&cmd.encode()).unwrap();
        assert_eq!(back.eye_height(), None);
        assert_eq!(back, cmd);
    }

    #[test]
    fn eye_height_roundtrips() {
        let mut cmd = UserCmd::default();
        cmd.set_eye_height(42.5);
        let back = UserCmd::decode(&cmd.encode()).unwrap();
        assert_eq!(back.eye_height(), Some(42.5));
        assert_eq!(back, cmd);
    }

    #[test]
    fn duration_roundtrips_and_bounds() {
        let cmd = UserCmd {
            duration_us: USERCMD_MAX_DURATION_US,
            ..UserCmd::default()
        };
        assert_eq!(cmd.duration_secs(), 0.1);
        assert!(cmd.is_timed());
        let back = UserCmd::decode(&cmd.encode()).unwrap();
        assert_eq!(back, cmd);

        let mut bytes = UserCmd::default().encode();
        bytes[56..60].copy_from_slice(&(USERCMD_MAX_DURATION_US + 1).to_le_bytes());
        assert_eq!(UserCmd::decode(&bytes), None);
    }

    #[test]
    fn batch_roundtrip_and_order() {
        let payload: Vec<u8> = (1u32..=4)
            .map(|i| {
                UserCmd {
                    sequence: i,
                    duration_us: 8_000,
                    yaw: i as f32,
                    ..UserCmd::default()
                }
                .encode()
            })
            .fold(Vec::new(), |mut acc, blob| {
                acc.extend_from_slice(&blob);
                acc
            });
        let cmds: Vec<UserCmd> = UserCmd::decode_batch(&payload).unwrap().collect();
        assert_eq!(cmds.len(), 4);
        assert!(cmds.iter().all(|c| c.is_timed()));
        assert_eq!(cmds[3].sequence, 4);
        assert_eq!(cmds[3].yaw, 4.0);
    }

    #[test]
    fn legacy_single_payload_decodes_as_batch() {
        let pkt = UserCmd::default().encode_clc_packet();
        let cmds: Vec<UserCmd> = UserCmd::decode_batch(&pkt[1..]).unwrap().collect();
        assert_eq!(cmds.len(), 1);
        assert!(!cmds[0].is_timed());
    }

    #[test]
    fn malformed_batch_rejects_entire_packet() {
        // Bad length.
        assert!(UserCmd::decode_batch(&[0u8; USERCMD_SIZE - 1]).is_none());
        // Over MAX_BATCH.
        let blob = UserCmd::default().encode();
        let big = blob.repeat(USERCMD_MAX_BATCH + 1);
        assert!(UserCmd::decode_batch(&big).is_none());
        // Timed batch with non-contiguous sequences.
        let c1 = UserCmd {
            sequence: 5,
            duration_us: 8_000,
            ..UserCmd::default()
        };
        let payload: Vec<u8> = [c1.encode(), c1.encode()].concat();
        assert!(UserCmd::decode_batch(&payload).is_none());
        // Timed batch starting at sequence 0 is invalid.
        let c0 = UserCmd {
            duration_us: 8_000,
            ..UserCmd::default()
        };
        assert!(UserCmd::decode_batch(&c0.encode()).is_none());
        // Non-finite axis rejected.
        let mut bytes = c0.encode();
        bytes[20..24].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(UserCmd::decode(&bytes), None);
        // Out-of-range movement axis rejected.
        let mut bytes = c0.encode();
        bytes[20..24].copy_from_slice(&2.0f32.to_le_bytes());
        assert_eq!(UserCmd::decode(&bytes), None);
    }

    #[test]
    fn mixed_legacy_and_timed_batch_is_rejected() {
        let timed = UserCmd {
            sequence: 1,
            duration_us: 4_000,
            ..UserCmd::default()
        };
        let payload: Vec<u8> = [UserCmd::default().encode(), timed.encode()].concat();
        assert!(UserCmd::decode_batch(&payload).is_none());
    }

    #[test]
    fn multi_legacy_batch_is_rejected() {
        // Legacy packets are single-blob only; batched cmds must be timed.
        let blob = UserCmd::default().encode();
        assert!(UserCmd::decode_batch(&blob.repeat(3)).is_none());
    }

    #[test]
    fn batch_encode_decode_roundtrip() {
        let cmds: Vec<UserCmd> = (7u32..=9)
            .map(|i| {
                let mut c = UserCmd {
                    sequence: i,
                    duration_us: 16_000,
                    ..UserCmd::default()
                };
                c.set_claimed_feet([1.0, 2.0, 3.0 + i as f32]);
                c
            })
            .collect();
        let back: Vec<UserCmd> = UserCmd::decode_batch(&UserCmd::encode_batch(&cmds))
            .unwrap()
            .collect();
        assert_eq!(back, cmds);
    }

    #[test]
    fn nonfinite_values_are_rejected() {
        // A malformed wire value must never reach a view transform.
        let mut cmd = UserCmd::default();
        cmd.set_eye_height(f32::NAN);
        assert!(UserCmd::decode(&cmd.encode()).is_none());

        // Also when a hostile sender sets the flag with a bad payload directly.
        let mut bytes = UserCmd::default().encode();
        bytes[2..4].copy_from_slice(&USERCMD_FLAG_EYE_HEIGHT.to_le_bytes());
        bytes[52..56].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(UserCmd::decode(&bytes).is_none());

        // Non-finite yaw/pitch/claimed feet are rejected too.
        let mut bytes = UserCmd::default().encode();
        bytes[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(UserCmd::decode(&bytes).is_none());
        let mut bytes = UserCmd::default().encode();
        bytes[2..4].copy_from_slice(&USERCMD_FLAG_CLAIMED_FEET.to_le_bytes());
        bytes[40..44].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(UserCmd::decode(&bytes).is_none());
    }
}
