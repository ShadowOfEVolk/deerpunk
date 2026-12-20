//! Wire command discriminants (first byte of SVC / CLC packets).

/// Server → client.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SVC {
    /// No-op / padding.
    Nop = 0,
    /// Invalid / unknown (never emitted).
    Bad = 1,
    /// Start / one-shot sound ([`super::sound_event::SoundPlayRpc`], server `sound_id`).
    SoundPlay = 2,
    /// Spawn prefab on client (`SpawnPrefabRpc`).
    /// `net_id == 0` → static/scene entity (no NetworkEntity); else NetworkEntity.
    SpawnPrefab = 3,
    /// Hot-field delta for a NetworkEntity (`NetDeltaRpc`).
    NetDelta = 4,
    /// Destroy NetworkEntity on client (`NetDestroyRpc`).
    NetDestroy = 5,
    /// User message (`UserMessageRpc`): `u8 msg_id` + payload.
    UserMessage = 6,
    /// Authoritative prefab JSON (`PrefabDefRpc`) — sent on connect before spawns.
    PrefabDef = 7,
    /// End of join **init** phase; client may enter **play** (UserCmd, full sim UI).
    InitDone = 8,
    /// Stop a playing/looping sound by server [`super::sound_event::SoundStopRpc::sound_id`].
    SoundStop = 9,
    /// Stream entity into client interest (`StreamInRpc`).
    StreamIn = 10,
    /// Stream entity out of client interest (`StreamOutRpc`).
    StreamOut = 11,
    /// Batched hot-field updates (`StreamUpdateBatchRpc`).
    StreamUpdate = 12,
    /// Last processed client `UserCmd::sequence` (`UserCmdAckRpc`).
    UserCmdAck = 13,
    /// One-shot particle burst (`ParticlesEmitRpc`, host `particles_emit`).
    ParticlesEmit = 14,
    /// Unreliable voice relay packet (`super::voice`): server → client.
    /// Body: `[u8 sender_slot][u8 route][u32 LE sequence][opus ≤ MAX_OPUS_BYTES]`.
    Voice = 15,
    /// One chunk of a reliable bounded blob (`super::blob`): server → client.
    /// Body: `[u64 LE id][u32 LE chunk_index][u32 LE chunk_total]
    /// [u32 LE total_len][bytes ≤ MAX_CHUNK_BYTES]`.
    BlobChunk = 16,
    /// Server performance telemetry (`super::server_perf::ServerPerfRpc`).
    /// Body: `[f32 LE tps][f32 LE target][f32 LE tick_ms]`.
    ServerPerf = 17,
    /// Reliable join dictionary: u16 count, then (u64 path hash, u8 wire kind).
    FieldTable = 18,
}

impl SVC {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Nop),
            1 => Some(Self::Bad),
            2 => Some(Self::SoundPlay),
            3 => Some(Self::SpawnPrefab),
            4 => Some(Self::NetDelta),
            5 => Some(Self::NetDestroy),
            6 => Some(Self::UserMessage),
            7 => Some(Self::PrefabDef),
            8 => Some(Self::InitDone),
            9 => Some(Self::SoundStop),
            10 => Some(Self::StreamIn),
            11 => Some(Self::StreamOut),
            12 => Some(Self::StreamUpdate),
            13 => Some(Self::UserCmdAck),
            14 => Some(Self::ParticlesEmit),
            15 => Some(Self::Voice),
            16 => Some(Self::BlobChunk),
            17 => Some(Self::ServerPerf),
            18 => Some(Self::FieldTable),
            _ => None,
        }
    }
}

/// Client → server.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CLC {
    /// No-op / padding.
    Nop = 0,
    /// Invalid / unknown (never emitted).
    Bad = 1,
    /// UserCmd blob (see [`super::usercmd::UserCmd`]).
    /// Format: `[u8; 64]` payload.
    UserCmd = 2,
    /// UTF-8 command line for the server gamelib (see [`super::client_command`]).
    ClientCommand = 3,
    /// Unreliable voice frame (see [`super::voice`]): client → server.
    /// Body: `[u32 LE sequence][opus ≤ MAX_OPUS_BYTES]` (no route — routing
    /// and the route byte are server-gamelib decisions).
    Voice = 4,
    /// One chunk of a reliable bounded blob (`super::blob`): client → server.
    /// Same body layout as `SVC::BlobChunk`.
    BlobChunk = 5,
}

impl CLC {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Nop),
            1 => Some(Self::Bad),
            2 => Some(Self::UserCmd),
            3 => Some(Self::ClientCommand),
            4 => Some(Self::Voice),
            5 => Some(Self::BlobChunk),
            _ => None,
        }
    }
}
