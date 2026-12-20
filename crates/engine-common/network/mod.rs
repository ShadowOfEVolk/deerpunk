//! Replication (ECS) + wire re-exports from [`deerpunk_engine_network`].

pub use deerpunk_engine_network::{
    self, decode_clc_voice_body, decode_client_command_payload, decode_map_name, decode_set_view,
    decode_svc_voice_body, encode_clc_voice_packet, encode_client_command_clc, encode_map_name,
    encode_set_view, encode_svc_voice_packet, ClientSessionPhase, ComponentType, EntityState,
    FrameNumber, HostCommand, NetLoopback, ServerPerfRpc, SlotPlayGate, SoundPlayRpc, SoundStopRpc,
    UserCmd, UserCmdAckRpc, UserMessageRpc, AXIS_COUNT, AXIS_FORWARD, AXIS_RESERVED, AXIS_SIDE,
    AXIS_UP, BUTTON_ATTACK, BUTTON_ATTACK2, BUTTON_ATTACK3, BUTTON_BACK, BUTTON_DROP, BUTTON_DUCK,
    BUTTON_FORWARD, BUTTON_JUMP, BUTTON_MOVELEFT, BUTTON_MOVERIGHT, BUTTON_SPEED, BUTTON_USE,
    MAX_CLIENT_COMMAND_LEN, MAX_VOICE_OPUS_BYTES, SND_FLAG_2D, SND_FLAG_LOOP, SND_FLAG_NET_ENTITY,
    UM_DEST_BROADCAST, USERCMD_RING_MASK, USERCMD_RING_SIZE, USERCMD_SIZE, USERCMD_VERSION,
    VOICE_FRAME_SAMPLES, VOICE_SAMPLE_RATE,
};

pub mod field_apply;
pub mod field_path;
mod field_table;
pub mod net_field;
pub mod packet_log;
pub mod prefab_net_registry;
pub mod prefab_rep;
pub mod stream_components;
pub mod stream_rep;

pub use field_path::{FieldPathId, FieldValue, NetFieldId};
pub use field_table::{ReceiveTable, SendTable};
pub use net_field::{NetFieldDescriptor, NetFieldKind, NetFieldRegistry};
pub use packet_log::{
    clc_label, describe_svc_payload, format_clc_line, format_svc_line, should_log_clc,
    should_log_in, should_log_out, should_log_svc, svc_label,
};
pub use prefab_net_registry::{PrefabNetId, PrefabNetRegistry};
pub use prefab_rep::mark_replication_dirty;
pub use prefab_rep::{NetDeltaRpc, NetDestroyRpc, PrefabDefRpc, SpawnPrefabRpc};
pub use stream_components::build_stream_in_components;
pub use stream_rep::{
    encode_update_batch_packet, StreamEntityUpdate, StreamInRpc, StreamOutRpc, StreamUpdateBatchRpc,
};
// Flat re-exports (existing call sites use `common::network::protocol`, etc.)
pub use deerpunk_engine_network::blob;
pub use deerpunk_engine_network::lan;
pub use deerpunk_engine_network::loopback;
pub use deerpunk_engine_network::protocol;
pub use deerpunk_engine_network::replication;
pub use deerpunk_engine_network::server_perf;
pub use deerpunk_engine_network::session;
pub use deerpunk_engine_network::sound_event;
pub use deerpunk_engine_network::user_message;
pub use deerpunk_engine_network::usercmd;
pub use deerpunk_engine_network::voice;
