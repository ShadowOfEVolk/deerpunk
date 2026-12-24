//! MethodDB-generated API (`namespace` + `bind`) on host subsystems.

use deerpunk_engine_common::cvar_def::ARCHIVE;

deerpunk_engine_common::cvar_def!(
    "cl_cmdrate",
    "30",
    "Max movement packets per second (0 = every frame). Each packet can carry up to 16 timed UserCmds.",
    ARCHIVE
);

use deerpunk_engine_macro as methoddb;

use std::ffi::c_void;

use deerpunk_engine_common::network::protocol::{CLC, SVC};
use deerpunk_engine_common::network::sound_event::{SoundPlayRpc, SoundStopRpc};
use deerpunk_engine_common::network::{UserCmd, UserCmdAckRpc, USERCMD_SIZE};

use crate::engine_api::physics::CapsuleCastHitOut;
use crate::gamelib_abi::ScheduleSystemFn;
use crate::gamelib_abi::WorldProgressSystemFn;
use crate::move_state;
use crate::physics_trace::PhysicsTraceResult;
use crate::user_messages::UmHookFn;
use deerpunk_engine_api::components::ComponentRegisterDesc;
use deerpunk_engine_api::resources::ResourceLoaderDesc;
use deerpunk_engine_common::components::mesh3d::Mesh3D;
use deerpunk_engine_common::components::multi_mesh_3d::MultiMesh3D;
use deerpunk_engine_common::network::HostCommand;
use deerpunk_engine_common::physics::ColliderPart;
#[cfg(feature = "client")]
use deerpunk_engine_ffi::audio_provider::AudioProvider;
use deerpunk_engine_renderer::COLOR_TEX_FORMAT;

#[methoddb::namespace(name = "v1:net", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "client_cmd")]
    pub fn api_net_client_cmd(&self, line: &str) -> i32 {
        let line = line.trim();
        if line.is_empty() {
            return -1;
        }
        let mut parts = line.split_whitespace();
        let Some(cmd) = parts.next() else {
            return -1;
        };
        match cmd {
            "disconnect" => {
                self.loopback.post_host_command(HostCommand::StopServer);
                0
            }
            _ => {
                log::warn!("[net] unknown client_cmd: {line}");
                -1
            }
        }
    }

    #[methoddb::bind(name = "in_game")]
    pub fn api_net_in_game(&self) -> i32 {
        if self.client_in_play() {
            1
        } else {
            0
        }
    }

    #[methoddb::bind(name = "msg_register")]
    pub fn api_net_msg_register(&mut self, name: &str, size: i16) -> i32 {
        match self.um.register(name, size) {
            Ok(id) => id as i32,
            Err(e) => {
                log::warn!("[um] register: {e}");
                -1
            }
        }
    }

    #[methoddb::bind(name = "msg_send")]
    pub fn api_net_msg_send(&mut self, dest: i32, name: &str, data: &[u8]) -> i32 {
        let slot = if dest <= 0 {
            None
        } else {
            Some((dest - 1) as u32)
        };
        match self.um_send(name, data, slot) {
            Ok(()) => 0,
            Err(e) => {
                log::warn!("[um] send: {e}");
                -1
            }
        }
    }

    #[methoddb::bind(name = "msg_hook")]
    pub fn api_net_msg_hook(&mut self, name: &str, callback: UmHookFn) -> i32 {
        match self.um.hook(name, callback) {
            Ok(()) => 0,
            Err(e) => {
                log::warn!("[um] hook: {e}");
                -1
            }
        }
    }

    /// Client-role blob send: `slot` must be 0 (the server). Queues a
    /// reliable bounded blob (`CLC::BlobChunk`, paced after usercmd/voice).
    /// `1` = queued, `0` = rejected (not in play, oversized, id 0 or already
    /// in flight, full queue), negative = invalid args.
    /// Client-role blob send; absent from the method table in dedicated builds.
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "blob_send")]
    pub fn api_net_blob_send(&mut self, slot: u32, id: u64, data: &[u8]) -> i32 {
        if id == 0 || data.is_empty() {
            return -1;
        }
        if slot != 0 || data.len() > deerpunk_engine_common::network::blob::MAX_BLOB_BYTES {
            return -1;
        }
        if !self.client_in_play() {
            return 0;
        }
        if self.blob_sender.enqueue(CLC::BlobChunk as u8, id, data) {
            1
        } else {
            0
        }
    }

    /// Client-role blob take: pops one completed blob from the server
    /// (sender slot is always 0). `0` = none; `>0` = full blob length (slot
    /// and id always written; data copied AND popped only when
    /// `out_buf_len >= len`, otherwise nothing is popped and the caller
    /// retries with a bigger buffer); negative = invalid args.
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "blob_take")]
    pub fn api_net_blob_take(
        &mut self,
        out_slot: *mut u32,
        out_id: *mut u64,
        out_buf: *mut u8,
        out_buf_len: usize,
    ) -> i32 {
        if out_slot.is_null() || out_id.is_null() || out_buf.is_null() {
            return -1;
        }
        let Some((slot, id, blob)) = self.blob_ready.items_front() else {
            return 0;
        };
        // SAFETY: null-checked above; callers own the out buffers.
        unsafe {
            *out_slot = slot;
            *out_id = id;
        }
        let len = blob.len();
        if len > out_buf_len {
            return len as i32;
        }
        // SAFETY: copy within the caller-provided buffer, bounds checked above.
        unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), out_buf, len) };
        self.blob_ready.pop();
        len as i32
    }

    #[cfg(feature = "client")]
    #[methoddb::bind(name = "send_usercmd")]
    pub fn api_net_send_usercmd(&mut self, data: &[u8]) -> i32 {
        if data.len() < USERCMD_SIZE {
            return -1;
        }
        let Some(cmd) = UserCmd::decode(data) else {
            return -1;
        };
        // Timed cmds are always accumulated first (never dropped by the
        // cadence gate); legacy zero-duration cmds keep their old path.
        // Refuse mixing with the connection's wire mode (server rejects
        // mixed batches); unset mode accepts either.
        match self
            .client_engine
            .as_ref()
            .map(|c| c.usercmd_channel.mode())
        {
            Some(Some(mode)) if mode != cmd.is_timed() => return -1,
            _ => {}
        }
        if cmd.is_timed() {
            if !self.client_in_play() {
                return 0;
            }
            // Sequenced into the ring before the throttle; ring full → -1.
            if self
                .client_engine
                .as_mut()
                .unwrap()
                .usercmd_channel
                .queue_timed(cmd)
                .is_none()
            {
                return -1;
            }
            // Stored regardless of the cadence gate; 1 = throttled.
            return if self.flush_usercmd_packet() { 0 } else { 1 };
        }
        let rate = self.cvar.get_f32_or("cl_cmdrate", 30.0);
        if rate > 0.0 {
            let min_dt = 1.0 / rate;
            let client = self.client_engine.as_mut().unwrap();
            let now = client.time();
            if now - client.last_usercmd_send_secs < min_dt {
                return 1;
            }
            client.last_usercmd_send_secs = now;
        }
        let sent_at = self.client_engine.as_ref().unwrap().time();
        let cmd = self
            .client_engine
            .as_mut()
            .unwrap()
            .usercmd_channel
            .note_sent(cmd, sent_at);
        let packet = cmd.encode_clc_packet().to_vec();
        let via = if self.client_net_active() {
            "c2s udp"
        } else {
            "c2s local"
        };
        crate::net_packet_log::log_clc_out(&self.cvar, via, &packet);
        if self.client_net_active() {
            if !self.client_in_play() {
                return 0;
            }
            self.client_engine
                .as_mut()
                .unwrap()
                .network
                .send_c2s(packet);
        } else {
            if !self.client_in_play() || !self.listen_server_enabled() {
                return 0;
            }
            self.loopback.send_client_packet(packet);
        }
        0
    }

    /// Send pending timed cmds (rotating contiguous windows, bounded by
    /// `UserCmd::MAX_BATCH`) on the `cl_cmdrate` cadence. Also called from the
    /// host frame so pending work flushes even with no further
    /// `send_usercmd` calls. Returns `true` when a packet went out.
    #[cfg(feature = "client")]
    pub(crate) fn flush_usercmd_packet(&mut self) -> bool {
        let Some(client) = self.client_engine.as_ref() else {
            return false;
        };
        let now = client.time();
        // Strictly-newer guard: no duplicate flush within one frame, even at
        // `cl_cmdrate 0`.
        if now <= client.last_usercmd_send_secs {
            return false;
        }
        // Idle skip before touching cvars.
        if client.usercmd_channel.pending_sequences().next().is_none() {
            return false;
        }
        let rate = self.cvar.get_f32_or("cl_cmdrate", 30.0);
        if rate > 0.0 && now - client.last_usercmd_send_secs < 1.0 / rate {
            return false;
        }
        let mut packet = [0u8; 1 + USERCMD_SIZE * UserCmd::MAX_BATCH];
        let len = {
            let client = self.client_engine.as_mut().unwrap();
            client.usercmd_channel.flush_packet(now, &mut packet)
        };
        if len == 0 {
            return false;
        }
        self.client_engine.as_mut().unwrap().last_usercmd_send_secs = now;
        self.send_clc_packet(packet[..len].to_vec());
        true
    }

    #[methoddb::bind(name = "send_client_command")]
    pub fn api_net_send_client_command(&mut self, line: &str) -> i32 {
        #[cfg(not(feature = "client"))]
        {
            let _ = line;
            return -1;
        }
        #[cfg(feature = "client")]
        {
            let Some(packet) = deerpunk_engine_common::network::encode_client_command_clc(line)
            else {
                return -1;
            };
            self.send_clc_packet(packet);
            0
        }
    }

    /// Server world lives on the sim thread (facade bind); main host never
    /// had local player net ids.
    #[methoddb::bind(name = "player_net_id")]
    pub fn api_net_player_net_id(&self, _slot: u32) -> u32 {
        0
    }
}

#[methoddb::namespace(name = "v1:players", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "local_entity")]
    pub fn api_players_local_entity(&self) -> u64 {
        // Dedicated build: no local client entity exists.
        #[cfg(feature = "client")]
        return self.local_client_entity().unwrap_or(0);
        #[cfg(not(feature = "client"))]
        return 0;
    }

    #[methoddb::bind(name = "set_simorg")]
    pub fn api_players_set_simorg(&mut self, x: f32, y: f32, z: f32) -> i32 {
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_mut() {
            client.set_simorg(glam::Vec3::new(x, y, z));
            return 0;
        }
        -1
    }

    #[methoddb::bind(name = "clear_simorg")]
    pub fn api_players_clear_simorg(&mut self) -> i32 {
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_mut() {
            client.clear_simorg();
            return 0;
        }
        -1
    }

    #[methoddb::bind(name = "usercmd_ack")]
    pub fn api_players_usercmd_ack(&self) -> u32 {
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_ref() {
            return client.usercmd_channel.incoming_acknowledged;
        }
        0
    }

    #[methoddb::bind(name = "usercmd_outgoing")]
    pub fn api_players_usercmd_outgoing(&self) -> u32 {
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_ref() {
            return client.usercmd_channel.outgoing_sequence;
        }
        0
    }

    /// Copy a previously sent cmd by absolute `sequence` into `out` (64 bytes).
    #[methoddb::bind(name = "usercmd_sent_time")]
    pub fn api_players_usercmd_sent_time(&self, sequence: u32) -> f32 {
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_ref() {
            return client.usercmd_channel.sent_time(sequence).unwrap_or(-1.0);
        }
        -1.0
    }

    /// Authoritative server feet (`server_feet` when skipping repl transform, else pawn transform).
    #[methoddb::bind(name = "server_feet")]
    pub fn api_players_server_feet(&self, out: *mut f32) -> i32 {
        if out.is_null() {
            return -1;
        }
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_ref() {
            use deerpunk_engine_common::components::TransformComponent;
            // Paired ack position from the last timed cmd wins: it is the
            // authoritative feet the server actually simulated.
            if let Some(p) = client.usercmd_channel.ack_position {
                unsafe {
                    *out.add(0) = p[0];
                    *out.add(1) = p[1];
                    *out.add(2) = p[2];
                }
                return 0;
            }
            if client.local_sim.server_valid {
                unsafe {
                    *out.add(0) = client.local_sim.server_feet.x;
                    *out.add(1) = client.local_sim.server_feet.y;
                    *out.add(2) = client.local_sim.server_feet.z;
                }
                return 0;
            }
            if let Some(ent) = self.local_client_entity() {
                let tid = client.world.component_init::<TransformComponent>();
                if let Some(t) = client.world.get::<TransformComponent>(ent, tid) {
                    unsafe {
                        *out.add(0) = t.position.x;
                        *out.add(1) = t.position.y;
                        *out.add(2) = t.position.z;
                    }
                    return 0;
                }
            }
        }
        -1
    }

    #[methoddb::bind(name = "prediction_correction")]
    pub fn api_players_prediction_correction(
        &mut self,
        pred_x: f32,
        pred_y: f32,
        pred_z: f32,
        auth_x: f32,
        auth_y: f32,
        auth_z: f32,
    ) -> i32 {
        let smooth = self.cvar.get_f32_or("cl_smoothtime", 0.1);
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_mut() {
            client.push_prediction_correction(
                glam::Vec3::new(pred_x, pred_y, pred_z),
                glam::Vec3::new(auth_x, auth_y, auth_z),
                smooth,
            );
            return 0;
        }
        -1
    }

    #[methoddb::bind(name = "usercmd_lookup")]
    pub fn api_players_usercmd_lookup(&self, sequence: u32, out: *mut u8, out_len: usize) -> i32 {
        if out.is_null() || out_len < USERCMD_SIZE {
            return -1;
        }
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_ref() {
            let Some(cmd) = client.usercmd_channel.get(sequence) else {
                return -1;
            };
            let bytes = cmd.encode();
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, USERCMD_SIZE);
            }
            return 0;
        }
        -1
    }
}

#[methoddb::namespace(name = "v1:move", on_host, scope = ["client"])]
impl crate::Host {
    #[methoddb::bind(name = "snapshot")]
    pub fn api_move_snapshot(
        &self,
        axes_ptr: *mut f32,
        axis_count: usize,
        buttons_ptr: *mut u64,
    ) -> i32 {
        if axes_ptr.is_null() || buttons_ptr.is_null() || axis_count == 0 {
            return -1;
        }
        let (axes, buttons) = move_state::snapshot();
        let n = axis_count.min(axes.len());
        unsafe {
            std::ptr::copy_nonoverlapping(axes.as_ptr(), axes_ptr, n);
            *buttons_ptr = buttons;
        }
        0
    }
}

#[cfg(feature = "client")]
#[methoddb::namespace(name = "v1:client", on_host, scope = ["client"])]
impl crate::Host {
    #[methoddb::bind(name = "set_view_net_id")]
    pub fn api_client_set_view_net_id(&mut self, net_id: u16) -> i32 {
        self.client_set_view_net_id(net_id);
        0
    }

    /// `out[0..3]` eye, `out[3..6]` normalized look (Z-up).
    #[methoddb::bind(name = "scene_time")]
    pub fn api_client_scene_time(&self) -> f32 {
        self.client_engine.as_ref().map(|c| c.time()).unwrap_or(0.0)
    }

    #[methoddb::bind(name = "view_ray")]
    pub fn api_client_view_ray(&self, out: *mut f32) -> i32 {
        if out.is_null() {
            return -1;
        }
        let Some(client) = self.client_engine.as_ref() else {
            return -1;
        };
        let Some(ent) = self.local_client_entity() else {
            return -1;
        };
        use deerpunk_engine_client::camera_util::{
            camera_world_at_entity, find_child_camera_with_layer,
        };
        use deerpunk_engine_common::components::render_layer::RENDER_LAYER_WORLD;
        use glam::Vec3;

        let pawn = ent;
        let Some(cam_ent) = find_child_camera_with_layer(&client.world, pawn, RENDER_LAYER_WORLD)
        else {
            return -1;
        };
        let Some((eye, view_rot)) = camera_world_at_entity(&client.world, cam_ent) else {
            return -1;
        };
        let dir = (view_rot * Vec3::Y).normalize_or_zero();
        if dir.length_squared() < 1e-8 {
            return -1;
        }
        unsafe {
            *out.add(0) = eye.x;
            *out.add(1) = eye.y;
            *out.add(2) = eye.z;
            *out.add(3) = dir.x;
            *out.add(4) = dir.y;
            *out.add(5) = dir.z;
        }
        0
    }

    #[methoddb::bind(name = "debug_aabb")]
    pub fn api_client_debug_aabb(
        &mut self,
        min: *const f32,
        max: *const f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> i32 {
        if min.is_null() || max.is_null() {
            return -1;
        }
        let Some(client) = self.client_engine.as_mut() else {
            return -1;
        };
        let color = deerpunk_engine_renderer::DebugColor { r, g, b, a };
        let mn = unsafe { [*min, *min.add(1), *min.add(2)] };
        let mx = unsafe { [*max, *max.add(1), *max.add(2)] };
        client.game_debug_mut().aabb(mn, mx, color);
        0
    }
}

#[cfg(not(feature = "client"))]
#[methoddb::namespace(name = "v1:client", on_host, scope = ["client"])]
impl crate::Host {
    #[methoddb::bind(name = "set_view_net_id")]
    pub fn api_client_set_view_net_id(&mut self, _net_id: u16) -> i32 {
        -1
    }

    #[methoddb::bind(name = "scene_time")]
    pub fn api_client_scene_time(&self) -> f32 {
        0.0
    }

    #[methoddb::bind(name = "view_ray")]
    pub fn api_client_view_ray(&self, _out: *mut f32) -> i32 {
        -1
    }

    #[methoddb::bind(name = "debug_aabb")]
    pub fn api_client_debug_aabb(
        &mut self,
        _min: *const f32,
        _max: *const f32,
        _r: f32,
        _g: f32,
        _b: f32,
        _a: f32,
    ) -> i32 {
        -1
    }
}

/// Persistent scene objects. A slot stays until `remove` or until its
/// `entity` is destroyed; submitter keeps the returned slot id.
#[cfg(feature = "client")]
#[methoddb::namespace(name = "v1:scene", on_host, scope = ["client"])]
impl crate::Host {
    /// One persistent scene object from a `SceneSubmit`. Returns the slot id, or -1.
    #[methoddb::bind(name = "insert")]
    pub fn api_scene_insert(
        &mut self,
        desc: *const deerpunk_engine_common::scene_submit::SceneSubmit,
    ) -> i32 {
        if desc.is_null() {
            return -1;
        }
        let desc = unsafe { &*desc };
        let meshes = &self.mesh_registry as *const deerpunk_engine_common::resource::MeshRegistry;
        let Some(client) = self.client_engine.as_mut() else {
            return -1;
        };
        match client.scene_insert(unsafe { &*meshes }, desc) {
            Some(slot) => slot as i32,
            None => -1,
        }
    }

    /// Rewrite `material_data.y` of a slot. `1` = done, `0` = stale slot.
    #[methoddb::bind(name = "update_aux")]
    pub fn api_scene_update_aux(&mut self, slot: u32, aux: u32) -> i32 {
        let Some(client) = self.client_engine.as_mut() else {
            return -1;
        };
        i32::from(client.scene_update_aux(slot, aux))
    }

    /// New material for a slot: shader + GPU material row re-resolved from the handle.
    #[methoddb::bind(name = "update_material")]
    pub fn api_scene_update_material(&mut self, slot: u32, material: u32) -> i32 {
        let Some(client) = self.client_engine.as_mut() else {
            return -1;
        };
        i32::from(client.scene_update_material(
            slot,
            deerpunk_engine_common::material::MaterialHandle(material),
        ))
    }

    /// Hide / show a slot. Hidden slots skip the draw but stay in the scene.
    #[methoddb::bind(name = "set_hidden")]
    pub fn api_scene_set_hidden(&mut self, slot: u32, hidden: u32) -> i32 {
        let Some(client) = self.client_engine.as_mut() else {
            return -1;
        };
        i32::from(client.scene_set_hidden(slot, hidden != 0))
    }

    /// Drop a slot. Its id is reused by later inserts.
    #[methoddb::bind(name = "remove")]
    pub fn api_scene_remove(&mut self, slot: u32) -> i32 {
        let Some(client) = self.client_engine.as_mut() else {
            return -1;
        };
        i32::from(client.scene_remove(slot))
    }

    /// Scene clear epoch: drop cached slot ids when it changes.
    #[methoddb::bind(name = "epoch")]
    pub fn api_scene_epoch(&self) -> u64 {
        self.client_engine
            .as_ref()
            .map(|c| c.scene_epoch())
            .unwrap_or(0)
    }
}

#[cfg(not(feature = "client"))]
#[methoddb::namespace(name = "v1:scene", on_host, scope = ["client"])]
impl crate::Host {
    #[methoddb::bind(name = "insert")]
    pub fn api_scene_insert(
        &mut self,
        _desc: *const deerpunk_engine_api::scene::SceneSubmit,
    ) -> i32 {
        -1
    }

    #[methoddb::bind(name = "update_aux")]
    pub fn api_scene_update_aux(&mut self, _slot: u32, _aux: u32) -> i32 {
        -1
    }

    #[methoddb::bind(name = "update_material")]
    pub fn api_scene_update_material(&mut self, _slot: u32, _material: u32) -> i32 {
        -1
    }

    #[methoddb::bind(name = "set_hidden")]
    pub fn api_scene_set_hidden(&mut self, _slot: u32, _hidden: u32) -> i32 {
        -1
    }

    #[methoddb::bind(name = "remove")]
    pub fn api_scene_remove(&mut self, _slot: u32) -> i32 {
        -1
    }

    #[methoddb::bind(name = "epoch")]
    pub fn api_scene_epoch(&self) -> u64 {
        0
    }
}

#[cfg(feature = "client")]
fn ui_client_op<F>(host: &mut crate::Host, f: F) -> i32
where
    F: FnOnce(&mut deerpunk_engine_client::client_engine::ClientEngine) -> Result<(), String>,
{
    let Some(client) = host.client_engine.as_mut() else {
        log::error!("[ui] no client engine");
        return -1;
    };
    match f(client) {
        Ok(()) => 0,
        Err(e) => {
            log::error!("[ui] {e}");
            -1
        }
    }
}

/// FFI boundary conversion: validate raw ops and copy them into owned types
/// before any engine logic sees them.
#[cfg(feature = "client")]
fn convert_data_model_ops(
    ops: *const deerpunk_engine_common::data_model_op::DataModelOp,
    ops_len: usize,
) -> Result<Vec<deerpunk_ui::DataModelOp>, String> {
    use std::ffi::CStr;

    use deerpunk_engine_common::data_model_op as raw;

    if ops_len == 0 {
        return Ok(Vec::new());
    }
    if ops.is_null() {
        return Err("ops is null".into());
    }
    // SAFETY: `ops` points to `ops_len` `DataModelOp` values per the methoddb
    // ABI; their string pointers are valid for the duration of this call.
    let slice = unsafe { std::slice::from_raw_parts(ops, ops_len) };
    let mut out = Vec::with_capacity(ops_len);
    for (i, op) in slice.iter().enumerate() {
        let fail = |what: String| -> String { format!("data_model_apply op {i}: {what}") };
        if op.path.is_null() {
            return Err(fail("path is null".into()));
        }
        let path = unsafe { CStr::from_ptr(op.path) }
            .to_str()
            .map(str::to_owned)
            .map_err(|e| fail(format!("path is not UTF-8: {e}")))?;
        let value = match op.tag {
            raw::DATA_MODEL_OP_BOOL => {
                // SAFETY: `tag` selects the union member the caller wrote.
                deerpunk_ui::DataModelOpValue::Bool(unsafe { op.value.b } != 0)
            }
            raw::DATA_MODEL_OP_NUMBER => {
                deerpunk_ui::DataModelOpValue::Number(unsafe { op.value.num })
            }
            raw::DATA_MODEL_OP_STRING => {
                if unsafe { op.value.string }.is_null() {
                    return Err(fail("string is null".into()));
                }
                let s = unsafe { CStr::from_ptr(op.value.string) }
                    .to_str()
                    .map(str::to_owned)
                    .map_err(|e| fail(format!("string is not UTF-8: {e}")))?;
                deerpunk_ui::DataModelOpValue::String(s)
            }
            raw::DATA_MODEL_OP_RESIZE => {
                let len = unsafe { op.value.len };
                let len = usize::try_from(len)
                    .map_err(|_| fail(format!("resize length {len} is negative")))?;
                deerpunk_ui::DataModelOpValue::Resize(len)
            }
            other => return Err(fail(format!("unknown op tag {other}"))),
        };
        out.push(deerpunk_ui::DataModelOp { path, value });
    }
    Ok(out)
}

#[cfg(feature = "client")]
#[methoddb::namespace(name = "v1:ui", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "load")]
    pub fn api_ui_load(&mut self, id: &str) -> i32 {
        ui_client_op(self, |c| c.ui_load(id))
    }

    #[methoddb::bind(name = "unload")]
    pub fn api_ui_unload(&mut self, id: &str) -> i32 {
        ui_client_op(self, |c| c.ui_unload(id))
    }

    #[methoddb::bind(name = "show")]
    pub fn api_ui_show(&mut self, id: &str) -> i32 {
        ui_client_op(self, |c| c.ui_show(id))
    }

    #[methoddb::bind(name = "hide")]
    pub fn api_ui_hide(&mut self, id: &str) -> i32 {
        ui_client_op(self, |c| c.ui_hide(id))
    }

    #[methoddb::bind(name = "lua_eval")]
    pub fn api_ui_lua_eval(&mut self, code: &str) -> i32 {
        ui_client_op(self, |c| c.ui_lua_eval(code))
    }

    #[methoddb::bind(name = "data_model_set_bool")]
    pub fn api_ui_data_model_set_bool(&mut self, document: &str, field: &str, value: i32) -> i32 {
        ui_client_op(self, |c| {
            c.ui_data_model_set_bool(document, field, value != 0)
        })
    }

    #[methoddb::bind(name = "data_model_set_number")]
    pub fn api_ui_data_model_set_number(&mut self, document: &str, field: &str, value: f32) -> i32 {
        ui_client_op(self, |c| {
            c.ui_data_model_set_number(document, field, value as f64)
        })
    }

    #[methoddb::bind(name = "data_model_set_string")]
    pub fn api_ui_data_model_set_string(
        &mut self,
        document: &str,
        field: &str,
        value: &str,
    ) -> i32 {
        ui_client_op(self, |c| c.ui_data_model_set_string(document, field, value))
    }

    #[methoddb::bind(name = "data_model_apply")]
    pub fn api_ui_data_model_apply(
        &mut self,
        document: &str,
        ops: *const deerpunk_engine_common::data_model_op::DataModelOp,
        ops_len: usize,
    ) -> i32 {
        ui_client_op(self, |c| {
            let owned = convert_data_model_ops(ops, ops_len)?;
            c.ui_data_model_apply(document, &owned)
        })
    }

    #[methoddb::bind(name = "alloc_texture")]
    pub fn api_ui_alloc_texture(&mut self) -> u32 {
        self.client_engine
            .as_mut()
            .map_or(1, |c| c.ui_alloc_texture())
    }

    #[methoddb::bind(name = "surface_create")]
    pub fn api_ui_surface_create(&mut self, id: u32, w: i32, h: i32) -> i32 {
        ui_client_op(self, |c| c.ui_surface_create(id, w, h))
    }

    #[methoddb::bind(name = "surface_destroy")]
    pub fn api_ui_surface_destroy(&mut self, id: u32) -> i32 {
        ui_client_op(self, |c| {
            c.ui_surface_destroy(id);
            Ok(())
        })
    }

    #[methoddb::bind(name = "surface_load_document")]
    pub fn api_ui_surface_load_document(&mut self, id: u32, path: &str) -> i32 {
        ui_client_op(self, |c| c.ui_surface_load_document(id, path))
    }

    #[methoddb::bind(name = "surface_data_model_open")]
    pub fn api_ui_surface_data_model_open(&mut self, id: u32, model: &str, code: &str) -> i32 {
        ui_client_op(self, |c| c.ui_surface_data_model_open(id, model, code))
    }

    #[methoddb::bind(name = "surface_data_model_apply")]
    pub fn api_ui_surface_data_model_apply(
        &mut self,
        id: u32,
        ops: *const deerpunk_engine_common::data_model_op::DataModelOp,
        ops_len: usize,
    ) -> i32 {
        ui_client_op(self, |c| {
            let owned = convert_data_model_ops(ops, ops_len)?;
            c.ui_surface_data_model_apply(id, &owned)
        })
    }

    #[methoddb::bind(name = "screen_sprite")]
    pub fn api_ui_screen_sprite(&mut self, texture: u32, x: f32, y: f32, w: f32, h: f32) -> i32 {
        ui_client_op(self, |c| {
            c.ui_screen_sprite(texture, x, y, w, h);
            Ok(())
        })
    }
}

#[cfg(not(feature = "client"))]
#[methoddb::namespace(name = "v1:ui", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "load")]
    pub fn api_ui_load(&mut self, _id: &str) -> i32 {
        -1
    }

    #[methoddb::bind(name = "unload")]
    pub fn api_ui_unload(&mut self, _id: &str) -> i32 {
        -1
    }

    #[methoddb::bind(name = "show")]
    pub fn api_ui_show(&mut self, _id: &str) -> i32 {
        -1
    }

    #[methoddb::bind(name = "hide")]
    pub fn api_ui_hide(&mut self, _id: &str) -> i32 {
        -1
    }

    #[methoddb::bind(name = "lua_eval")]
    pub fn api_ui_lua_eval(&mut self, _code: &str) -> i32 {
        -1
    }

    #[methoddb::bind(name = "data_model_set_bool")]
    pub fn api_ui_data_model_set_bool(
        &mut self,
        _document: &str,
        _field: &str,
        _value: i32,
    ) -> i32 {
        -1
    }

    #[methoddb::bind(name = "data_model_apply")]
    pub fn api_ui_data_model_apply(
        &mut self,
        _document: &str,
        _ops: *const deerpunk_engine_common::data_model_op::DataModelOp,
        _ops_len: usize,
    ) -> i32 {
        -1
    }

    #[methoddb::bind(name = "surface_create")]
    pub fn api_ui_surface_create(&mut self, _id: u32, _w: i32, _h: i32) -> i32 {
        -1
    }

    #[methoddb::bind(name = "surface_destroy")]
    pub fn api_ui_surface_destroy(&mut self, _id: u32) -> i32 {
        -1
    }

    #[methoddb::bind(name = "surface_load_document")]
    pub fn api_ui_surface_load_document(&mut self, _id: u32, _path: &str) -> i32 {
        -1
    }

    #[methoddb::bind(name = "surface_data_model_open")]
    pub fn api_ui_surface_data_model_open(&mut self, _id: u32, _model: &str, _code: &str) -> i32 {
        -1
    }

    #[methoddb::bind(name = "surface_data_model_apply")]
    pub fn api_ui_surface_data_model_apply(
        &mut self,
        _id: u32,
        _ops: *const deerpunk_engine_common::data_model_op::DataModelOp,
        _ops_len: usize,
    ) -> i32 {
        -1
    }

    #[methoddb::bind(name = "screen_sprite")]
    pub fn api_ui_screen_sprite(
        &mut self,
        _texture: u32,
        _x: f32,
        _y: f32,
        _w: f32,
        _h: f32,
    ) -> i32 {
        -1
    }
}

#[methoddb::namespace(name = "v1:engine", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "frame")]
    pub fn api_engine_frame(&mut self, _delta_time: f32) -> i32 {
        0
    }

    /// Gamelib `server_shutdown` hook — host exit calls [`Host::shutdown`] separately.
    #[methoddb::bind(name = "shutdown")]
    pub fn api_engine_shutdown(&mut self) {}
}

#[methoddb::namespace(name = "v1:profile", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "zone_begin")]
    pub fn api_profile_zone_begin(&self, name: &str) -> i32 {
        deerpunk_engine_renderer::gamelib_profile::zone_begin(name);
        0
    }

    #[methoddb::bind(name = "zone_end")]
    pub fn api_profile_zone_end(&self) -> i32 {
        deerpunk_engine_renderer::gamelib_profile::zone_end();
        0
    }

    #[methoddb::bind(name = "frame_mark")]
    pub fn api_profile_frame_mark(&self) -> i32 {
        deerpunk_engine_renderer::gamelib_profile::frame_mark();
        0
    }
}

#[methoddb::namespace(name = "v1:log", on_host, scope = ["server", "client"])]
impl crate::Host {
    /// `level`: 1=error, 2=warn, 3=info, 4=debug, 5=trace.
    #[methoddb::bind(name = "write")]
    pub fn api_log_write(&self, level: i32, msg: &str) -> i32 {
        match level {
            1 => log::error!(target: "gamelib", "{msg}"),
            2 => log::warn!(target: "gamelib", "{msg}"),
            3 => log::info!(target: "gamelib", "{msg}"),
            4 => log::debug!(target: "gamelib", "{msg}"),
            5 => log::trace!(target: "gamelib", "{msg}"),
            _ => log::info!(target: "gamelib", "{msg}"),
        }
        0
    }
}

/// The host's process-wide allocator, called by the gamelib SDK's allocator
/// proxy (`deerpunk_engine_sdk::heap`). Pointers travel as `usize` because
/// MethodDB has no raw-pointer return type; `dealloc` returns `()`.
#[methoddb::namespace(name = "v1:mem", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "alloc")]
    pub fn api_mem_alloc(&self, size: usize, align: usize) -> usize {
        deerpunk_engine_common::mem::host_alloc(size, align) as usize
    }

    #[methoddb::bind(name = "realloc")]
    pub fn api_mem_realloc(
        &self,
        ptr: usize,
        old_size: usize,
        align: usize,
        new_size: usize,
    ) -> usize {
        deerpunk_engine_common::mem::host_realloc(ptr as *mut u8, old_size, align, new_size)
            as usize
    }

    #[methoddb::bind(name = "dealloc")]
    pub fn api_mem_dealloc(&self, ptr: usize, size: usize, align: usize) {
        deerpunk_engine_common::mem::host_dealloc(ptr as *mut u8, size, align)
    }
}

#[methoddb::namespace(name = "v1:resources", on_host, scope = ["server", "client"])]
impl crate::Host {
    /// Length of the mounted package path in UTF-8 bytes; zero for the base game.
    /// # Safety
    /// A non-null `out` must be writable for `capacity` bytes during this call.
    #[methoddb::bind(name = "locale_root")]
    pub unsafe fn api_resources_locale_root(&self, out: *mut u8, capacity: usize) -> i32 {
        let Some(root) = self.fs.locale.root() else {
            return 0;
        };
        let Some(path) = root.to_str() else {
            return -1;
        };
        // SAFETY: The caller owns the output buffer, separate from the mount.
        unsafe { crate::cvar::write_cvar_string(path, out, capacity) }
    }

    #[methoddb::bind(name = "register")]
    pub fn api_resources_register(&mut self, desc: &ResourceLoaderDesc) -> i32 {
        crate::engine_api::resources::register_loader_desc(self, desc)
    }

    /// Load `gamedir/materials/*.mat.json` (or URI) → [`AssetId`]. Sync; GPU via `v1:materials:resolve`.
    #[methoddb::bind(name = "load_material")]
    pub fn api_resources_load_material(&mut self, path: &str) -> u64 {
        crate::engine_api::resources_load::resources_load_material(self, path)
    }

    /// 1 if asset is in Loaded state, else 0.
    #[methoddb::bind(name = "is_loaded")]
    pub fn api_resources_is_loaded(&self, asset_id: u64) -> i32 {
        crate::engine_api::resources_load::resources_is_loaded(self, asset_id)
    }
}

#[cfg(feature = "client")]
#[methoddb::namespace(name = "v1:renderer", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "load_texture")]
    pub fn api_renderer_load_texture(&mut self, path: &str) -> u32 {
        match image::open(path) {
            Ok(img) => {
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                let pixels = rgba.into_raw();
                self.client_engine
                    .as_mut()
                    .map(|ce| {
                        ce.renderer_mut()
                            .upload_texture(COLOR_TEX_FORMAT, &pixels, w, h, None)
                            .0
                    })
                    .unwrap_or(0)
            }
            Err(e) => {
                log::error!("[renderer] failed to load texture '{}': {}", path, e);
                0
            }
        }
    }
}

#[cfg(not(feature = "client"))]
#[methoddb::namespace(name = "v1:renderer", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "load_texture")]
    pub fn api_renderer_load_texture(&mut self, _path: &str) -> u32 {
        0
    }
}
#[cfg(feature = "client")]
#[methoddb::namespace(name = "v1:input", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "window_focused")]
    pub fn api_input_window_focused(&self) -> bool {
        self.client_engine
            .as_ref()
            .is_some_and(|c| c.window_focused())
    }

    #[methoddb::bind(name = "is_key_down")]
    pub fn api_input_is_key_down(&self, key: u32) -> bool {
        self.client_engine
            .as_ref()
            .map(|ce| ce.input.is_down(key as u16))
            .unwrap_or(false)
    }

    #[methoddb::bind(name = "mouse_dx")]
    pub fn api_input_mouse_dx(&self) -> f32 {
        self.client_engine
            .as_ref()
            .map(|ce| ce.input.mouse_dx())
            .unwrap_or(0.0)
    }

    #[methoddb::bind(name = "mouse_dy")]
    pub fn api_input_mouse_dy(&self) -> f32 {
        self.client_engine
            .as_ref()
            .map(|ce| ce.input.mouse_dy())
            .unwrap_or(0.0)
    }

    /// Resolved `bindaxis look_yaw` value (raw stick × binding sign, per frame).
    #[methoddb::bind(name = "joy_look_yaw")]
    pub fn api_input_joy_look_yaw(&self) -> f32 {
        self.client_engine
            .as_ref()
            .map(|ce| ce.input.joy_look_yaw())
            .unwrap_or(0.0)
    }

    /// Resolved `bindaxis look_pitch` value (raw stick × binding sign, per frame).
    #[methoddb::bind(name = "joy_look_pitch")]
    pub fn api_input_joy_look_pitch(&self) -> f32 {
        self.client_engine
            .as_ref()
            .map(|ce| ce.input.joy_look_pitch())
            .unwrap_or(0.0)
    }

    /// Device of the latest real input activity: 0=keyboard, 1=mouse, 2=gamepad.
    #[methoddb::bind(name = "last_device")]
    pub fn api_input_last_device(&self) -> i32 {
        self.client_engine
            .as_ref()
            .map(|ce| ce.input.last_device() as i32)
            .unwrap_or(0)
    }

    /// Write the key name as UTF-8 bytes (no terminator), returning its length
    /// or zero if unavailable or the buffer is too small.
    ///
    /// # Safety
    /// Non-null `command` must be readable for `command_len` bytes, and
    /// non-null `out` must be writable for `capacity` bytes.
    #[methoddb::bind(name = "primary_bind")]
    pub unsafe fn api_input_primary_bind(
        &self,
        command: *const c_void,
        command_len: usize,
        gamepad: bool,
        out: *mut u8,
        capacity: usize,
    ) -> usize {
        if self.client_engine.is_none()
            || command.is_null()
            || command_len == 0
            || command_len > isize::MAX as usize
            || out.is_null()
            || capacity == 0
        {
            return 0;
        }
        // SAFETY: The caller supplies readable bytes for the checked length.
        let command = unsafe { std::slice::from_raw_parts(command.cast::<u8>(), command_len) };
        let Ok(command) = std::str::from_utf8(command) else {
            return 0;
        };
        let Some(key) = crate::binds::global()
            .primary_bind(command, gamepad)
            .map(crate::binds::key_name)
        else {
            return 0;
        };
        if key.len() > capacity {
            return 0;
        }
        // SAFETY: The caller's output is writable and separate from the owned key.
        unsafe { std::ptr::copy_nonoverlapping(key.as_ptr(), out, key.len()) };
        key.len()
    }

    #[methoddb::bind(name = "take_mouse_wheel")]
    pub fn api_input_take_mouse_wheel(&mut self) -> f32 {
        self.client_engine
            .as_mut()
            .map(|ce| ce.input.take_mouse_wheel())
            .unwrap_or(0.0)
    }

    #[methoddb::bind(name = "set_relative_mouse")]
    pub fn api_input_set_relative_mouse(&mut self, on: bool) -> i32 {
        if let Some(ce) = self.client_engine.as_mut() {
            ce.set_relative_mouse(on);
        }
        0
    }

    /// Motor support of the open pad: bit 0 body, bit 1 triggers.
    #[methoddb::bind(name = "haptic_support")]
    pub fn api_input_haptic_support(&self) -> u32 {
        self.client_engine
            .as_ref()
            .map(|ce| ce.haptic_caps() as u32)
            .unwrap_or(0)
    }

    /// Drive the open pad's motors; each strength is 0..1 (clamped). Non-finite
    /// strengths are treated as 0 — validated here, at the FFI boundary.
    #[methoddb::bind(name = "rumble")]
    pub fn api_input_rumble(
        &mut self,
        low: f32,
        high: f32,
        left_trigger: f32,
        right_trigger: f32,
        duration_ms: u32,
    ) -> i32 {
        let sanitize = |v: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        match ce.rumble(
            sanitize(low),
            sanitize(high),
            sanitize(left_trigger),
            sanitize(right_trigger),
            duration_ms,
        ) {
            Ok(()) => 0,
            Err(e) => {
                log::warn!("[input] rumble: {e}");
                -1
            }
        }
    }

    /// Stop the open pad's motors.
    #[methoddb::bind(name = "rumble_stop")]
    pub fn api_input_rumble_stop(&mut self) -> i32 {
        if let Some(ce) = self.client_engine.as_mut() {
            ce.stop_haptics();
        }
        0
    }
}

#[cfg(not(feature = "client"))]
#[methoddb::namespace(name = "v1:input", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "window_focused")]
    pub fn api_input_window_focused(&self) -> bool {
        false
    }

    #[methoddb::bind(name = "is_key_down")]
    pub fn api_input_is_key_down(&self, _key: u32) -> bool {
        false
    }

    #[methoddb::bind(name = "mouse_dx")]
    pub fn api_input_mouse_dx(&self) -> f32 {
        0.0
    }

    #[methoddb::bind(name = "mouse_dy")]
    pub fn api_input_mouse_dy(&self) -> f32 {
        0.0
    }

    #[methoddb::bind(name = "joy_look_yaw")]
    pub fn api_input_joy_look_yaw(&self) -> f32 {
        0.0
    }

    #[methoddb::bind(name = "joy_look_pitch")]
    pub fn api_input_joy_look_pitch(&self) -> f32 {
        0.0
    }

    #[methoddb::bind(name = "last_device")]
    pub fn api_input_last_device(&self) -> i32 {
        0
    }

    #[methoddb::bind(name = "primary_bind")]
    pub fn api_input_primary_bind(
        &self,
        _command: *const c_void,
        _command_len: usize,
        _gamepad: bool,
        _out: *mut u8,
        _capacity: usize,
    ) -> usize {
        0
    }

    #[methoddb::bind(name = "take_mouse_wheel")]
    pub fn api_input_take_mouse_wheel(&self) -> f32 {
        0.0
    }

    #[methoddb::bind(name = "set_relative_mouse")]
    pub fn api_input_set_relative_mouse(&mut self, _on: bool) -> i32 {
        0
    }

    #[methoddb::bind(name = "haptic_support")]
    pub fn api_input_haptic_support(&self) -> u32 {
        0
    }

    #[methoddb::bind(name = "rumble")]
    pub fn api_input_rumble(
        &mut self,
        _low: f32,
        _high: f32,
        _left_trigger: f32,
        _right_trigger: f32,
        _duration_ms: u32,
    ) -> i32 {
        0
    }

    #[methoddb::bind(name = "rumble_stop")]
    pub fn api_input_rumble_stop(&mut self) -> i32 {
        0
    }
}

#[methoddb::namespace(name = "v1:input", on_host, ctx = "server", scope = ["server", "client"])]
impl crate::server_ctx::ServerThreadCtx {
    #[methoddb::bind(name = "window_focused")]
    pub fn api_input_window_focused(&self) -> bool {
        false
    }

    #[methoddb::bind(name = "primary_bind")]
    pub fn api_input_primary_bind(
        &self,
        _command: *const c_void,
        _command_len: usize,
        _gamepad: bool,
        _out: *mut u8,
        _capacity: usize,
    ) -> usize {
        0
    }
}

#[methoddb::namespace(name = "v1:host", on_host, scope = ["server"])]
impl crate::Host {
    /// Kept for gamelib ABI compatibility. There is no second Host/server
    /// thread anymore: gamelib commands register directly on the shared
    /// [`CmdSystem`], so a main-console proxy is unnecessary.
    #[methoddb::bind(name = "register_main_console")]
    pub fn api_host_register_main_console(&mut self, name: &str) -> i32 {
        let _ = name;
        0
    }
}

#[methoddb::namespace(name = "v1:host", on_host, scope = ["client"])]
impl crate::Host {
    /// Start / switch the listen-server world (direct call on this host).
    #[methoddb::bind(name = "start_listen_map")]
    pub fn api_host_start_listen_map(&mut self, world: &str, seed: i32) -> i32 {
        self.request_listen_map(world, seed as i64)
    }
}

#[methoddb::namespace(name = "v1:host", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "loader_queue_set")]
    pub fn api_host_loader_queue_set(
        &self,
        active: i32,
        done: i32,
        total: i32,
        status: &str,
        hint: &str,
    ) {
        self.loader_queue.set(
            active != 0,
            done.max(0) as u32,
            total.max(0) as u32,
            status,
            hint,
        );
    }

    #[methoddb::bind(name = "loader_queue_clear")]
    pub fn api_host_loader_queue_clear(&self) {
        self.loader_queue.clear();
    }

    #[methoddb::bind(name = "flush_pending_albedos")]
    pub fn api_host_flush_pending_albedos(&mut self) -> i32 {
        #[cfg(feature = "client")]
        {
            self.flush_pending_albedos() as i32
        }
        #[cfg(not(feature = "client"))]
        {
            -1
        }
    }

    #[methoddb::bind(name = "refresh_stream_meshes")]
    pub fn api_host_refresh_stream_meshes(&mut self) -> i32 {
        #[cfg(feature = "client")]
        {
            if let Some(ce) = self.client_engine.as_mut() {
                let gamedir = self.fs.gamedir().to_path_buf();
                ce.refresh_stream_meshes(&mut self.mesh_registry, &gamedir, &self.resources);
            }
            0
        }
        #[cfg(not(feature = "client"))]
        {
            -1
        }
    }

    #[methoddb::bind(name = "client_track_static")]
    pub fn api_host_client_track_static(&mut self, entity: u64) -> i32 {
        #[cfg(feature = "client")]
        {
            if let Some(client) = self.client_engine.as_mut() {
                client.mesh_adopt_entity(&mut self.mesh_registry, entity);
                client.rep.track_static_entity(entity);
            }
            0
        }
        #[cfg(not(feature = "client"))]
        {
            let _ = entity;
            -1
        }
    }

    /// Load `Mesh3D` on the client ECS from a mesh URI.
    #[methoddb::bind(name = "client_apply_mesh_uri")]
    pub fn api_host_client_apply_mesh_uri(
        &mut self,
        entity: u64,
        uri_ptr: *mut u8,
        uri_len: usize,
    ) -> i32 {
        #[cfg(feature = "client")]
        {
            let uri = methoddb_read_cstr(uri_ptr, uri_len);
            if uri.is_empty() {
                return 0;
            }
            let Some(ce) = self.client_engine.as_mut() else {
                return 0;
            };
            let gamedir = self.fs.gamedir().to_path_buf();
            match deerpunk_engine_common::scene::apply_mesh3d_uri(
                &ce.world,
                &mut self.mesh_registry,
                &gamedir,
                &self.resources,
                entity,
                &uri,
            ) {
                Ok(()) => {
                    ce.mesh_adopt_entity(&mut self.mesh_registry, entity);
                    let mesh_comp = ce.world.component_init::<Mesh3D>();
                    if let Some(mesh3d) = ce.world.get::<Mesh3D>(entity, mesh_comp) {
                        let detail = self
                            .mesh_registry
                            .get(mesh3d.mesh)
                            .map(|m| {
                                format!(
                                    "handle={} verts={} indices={}",
                                    mesh3d.mesh.0,
                                    m.positions.len(),
                                    m.indices.len()
                                )
                            })
                            .unwrap_or_else(|| {
                                format!(
                                    "handle={} (missing in registry — Mesh3D set via FFI may have released slot)",
                                    mesh3d.mesh.0
                                )
                            });
                        log::info!("[host] client_apply_mesh_uri '{uri}' ent={entity:#x} {detail}");
                    }
                    1
                }
                Err(e) => {
                    log::error!("[host] client_apply_mesh_uri '{uri}': {e}");
                    0
                }
            }
        }
        #[cfg(not(feature = "client"))]
        {
            let _ = (entity, uri_ptr, uri_len);
            0
        }
    }
}

fn methoddb_read_cstr(ptr: *mut u8, len: usize) -> String {
    if ptr.is_null() || len == 0 {
        return String::new();
    }
    unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len)).to_string() }
}

fn audio_queue_play(host: &mut crate::Host, play: SoundPlayRpc) {
    let mut packet = Vec::with_capacity(play.event.len() + 48);
    packet.push(SVC::SoundPlay as u8);
    packet.extend_from_slice(&play.encode());
    host.queue_sound_packet(packet);
}

fn audio_queue_stop(host: &mut crate::Host, sound_id: u32) {
    let pkt = SoundStopRpc::new(sound_id).to_packet();
    host.queue_sound_packet(pkt);
}

#[methoddb::namespace(name = "v1:audio", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "play_2d")]
    pub fn api_audio_play_2d(&mut self, event: &str, volume_u8: u32) -> u32 {
        if !self.audio_enabled {
            return 0;
        }
        let id = self.alloc_sound_id();
        audio_queue_play(
            self,
            SoundPlayRpc::play_2d(id, event, volume_u8 as f32 / 255.0, Vec::new()),
        );
        id
    }

    #[methoddb::bind(name = "play_3d")]
    pub fn api_audio_play_3d(
        &mut self,
        event: &str,
        x: f32,
        y: f32,
        z: f32,
        volume_u8: u32,
        params_ptr: *const deerpunk_engine_api::audio::AudioParam,
        param_count: usize,
    ) -> u32 {
        if !self.audio_enabled {
            return 0;
        }
        let mut params = Vec::new();
        if !params_ptr.is_null() && param_count > 0 {
            let abi_params = unsafe { std::slice::from_raw_parts(params_ptr, param_count) };
            params.reserve(abi_params.len());
            for param in abi_params {
                if param.name.is_null() || param.name_len == 0 {
                    continue;
                }
                let bytes = unsafe { std::slice::from_raw_parts(param.name, param.name_len) };
                params.push((String::from_utf8_lossy(bytes).into_owned(), param.value));
            }
        }
        let id = self.alloc_sound_id();
        audio_queue_play(
            self,
            SoundPlayRpc::play_3d(id, event, [x, y, z], volume_u8 as f32 / 255.0, params),
        );
        id
    }

    #[methoddb::bind(name = "start_attached")]
    pub fn api_audio_start_attached(
        &mut self,
        entity: u64,
        event: &str,
        x: f32,
        y: f32,
        z: f32,
        volume_u8: u32,
    ) -> u32 {
        if !self.audio_enabled {
            return 0;
        }
        // No server rep on the main host; the sim-thread facade fills net ids.
        let id = self.alloc_sound_id();
        let net_id = 0u16;
        audio_queue_play(
            self,
            SoundPlayRpc::play_loop(id, event, [x, y, z], volume_u8 as f32 / 255.0, net_id),
        );
        id
    }

    #[methoddb::bind(name = "stop_sound")]
    pub fn api_audio_stop_sound(&mut self, sound_id: u32) -> i32 {
        if !self.audio_enabled || sound_id == 0 {
            return -1;
        }
        audio_queue_stop(self, sound_id);
        0
    }
}

#[cfg(feature = "client")]
#[methoddb::namespace(name = "v1:audio", on_host, scope = ["client"])]
impl crate::Host {
    #[methoddb::bind(name = "set_world_mesh")]
    pub fn api_audio_set_world_mesh(&mut self, entity: u64) -> i32 {
        let ok = self
            .client_engine
            .as_mut()
            .map(|ce| ce.install_audio_world_mesh(&self.mesh_registry, entity))
            .unwrap_or(false);
        if ok {
            0
        } else {
            -1
        }
    }

    /// Swap the client audio backend for the gamelib's provider (`null` →
    /// engine default). `0` = the provider (or the fallback) is live.
    #[methoddb::bind(name = "set_provider")]
    pub fn api_audio_set_provider(&mut self, provider: *const AudioProvider) -> i32 {
        if self.install_audio_provider(provider) {
            0
        } else {
            -1
        }
    }
}
#[cfg(feature = "client")]
#[methoddb::namespace(name = "v1:client_world", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "get")]
    pub fn api_client_world_get(&self, entity: u64, comp: u64) -> *mut c_void {
        deerpunk_engine_common::ecs_validate::assert_component_id(comp, "client_world::get");
        let Some(world) = self.client_engine.as_ref().map(|c| &c.world) else {
            return std::ptr::null_mut();
        };
        let ptr = world.get_raw(entity, comp);
        if ptr.is_null() {
            std::ptr::null_mut()
        } else {
            ptr as *mut c_void
        }
    }

    #[methoddb::bind(name = "set")]
    pub fn api_client_world_set(
        &mut self,
        entity: u64,
        comp: u64,
        data: *const c_void,
        size: usize,
    ) {
        let Some(ce) = self.client_engine.as_mut() else {
            log::error!(
                "[client_world] set entity {entity:#x} comp {comp:#x}: client engine not initialized"
            );
            return;
        };
        deerpunk_engine_common::ecs_validate::assert_component_id(comp, "client_world::set");
        deerpunk_engine_common::ecs_validate::assert_entity_alive(
            &ce.world,
            entity,
            "client_world::set",
        );
        if data.is_null() {
            panic!("[client_world] set entity {entity:#x} comp {comp:#x}: null data pointer");
        }
        if size == 0 {
            panic!(
                "[client_world] set entity {entity:#x} comp {comp:#x}: payload size is 0 \
                 (zero-sized component type?)"
            );
        }
        if size == std::mem::size_of::<Mesh3D>() {
            crate::mesh_components::set_mesh3d_raw(
                &ce.world,
                &mut self.mesh_registry,
                entity,
                comp,
                data,
                size,
            );
            ce.mesh_adopt_entity(&mut self.mesh_registry, entity);
            return;
        }
        if size == std::mem::size_of::<MultiMesh3D>() {
            ce.multi_mesh_set(entity, comp, data, size);
            ce.mesh_adopt_entity(&mut self.mesh_registry, entity);
            return;
        }
        ce.world.set_raw(entity, comp, data, size);
        use deerpunk_engine_common::material::DrawMaterial;
        if size == std::mem::size_of::<DrawMaterial>()
            && comp == ce.world.component_init::<DrawMaterial>()
        {
            let _ = deerpunk_engine_client::draw_material_resolve::resolve_draw_material_uri(
                ce,
                &self.resources,
                entity,
                false,
            );
        }
    }

    #[methoddb::bind(name = "has")]
    pub fn api_client_world_has(&self, entity: u64, comp: u64) -> bool {
        deerpunk_engine_common::ecs_validate::assert_component_id(comp, "client_world::has");
        self.client_engine
            .as_ref()
            .map(|c| c.world.has(entity, comp))
            .unwrap_or(false)
    }

    #[methoddb::bind(name = "is_alive")]
    pub fn api_client_world_is_alive(&self, entity: u64) -> bool {
        self.client_engine
            .as_ref()
            .map(|c| c.world.is_alive(entity))
            .unwrap_or(false)
    }

    #[methoddb::bind(name = "spawn")]
    pub fn api_client_world_spawn(&self) -> u64 {
        self.client_engine
            .as_ref()
            .map(|c| c.world.spawn())
            .unwrap_or(0)
    }

    #[methoddb::bind(name = "spawn_prefab")]
    pub fn api_client_world_spawn_prefab(&mut self, name: &str) -> u64 {
        let Some(ce) = self.client_engine.as_mut() else {
            log::error!("[client_world] spawn_prefab '{name}': client engine not initialized");
            return 0;
        };
        match deerpunk_engine_common::scene::spawn_prefab_entity(
            &mut ce.world,
            &mut self.mesh_registry,
            self.fs.gamedir(),
            &self.resources,
            name,
        ) {
            Ok(id) => id,
            Err(e) => {
                log::error!("[client_world] spawn_prefab '{name}': {}", e.message);
                0
            }
        }
    }

    #[methoddb::bind(name = "destroy")]
    pub fn api_client_world_destroy(&mut self, entity: u64) {
        if let Some(ce) = self.client_engine.as_mut() {
            // A scene flush can precede the gamelib's map-leave cleanup.
            if !ce.world.is_alive(entity) {
                return;
            }
            ce.mesh_release_entity(&mut self.mesh_registry, entity);
            ce.drop_heap_mesh_components(&mut self.mesh_registry, entity);
            ce.release_resolved_draw_material_tree(entity);
            ce.world.destroy(entity);
        }
    }

    #[methoddb::bind(name = "remove")]
    pub fn api_client_world_remove(&mut self, entity: u64, comp: u64) {
        let Some(ce) = self.client_engine.as_mut() else {
            log::error!(
                "[client_world] remove entity {entity:#x} comp {comp:#x}: client engine not initialized"
            );
            return;
        };
        deerpunk_engine_common::ecs_validate::assert_component_id(comp, "client_world::remove");
        deerpunk_engine_common::ecs_validate::assert_entity_alive(
            &ce.world,
            entity,
            "client_world::remove",
        );
        if comp
            == ce
                .world
                .component_init::<deerpunk_engine_common::material::DrawMaterial>()
        {
            ce.release_resolved_draw_material(entity);
        }
        ce.world.remove(entity, comp);
    }

    #[methoddb::bind(name = "get_parent")]
    pub fn api_client_world_get_parent(&self, entity: u64) -> u64 {
        self.client_engine
            .as_ref()
            .and_then(|c| c.world.get_parent(entity))
            .unwrap_or(0)
    }

    #[methoddb::bind(name = "set_parent")]
    pub fn api_client_world_set_parent(&mut self, entity: u64, parent: u64, has_parent: bool) {
        let Some(ce) = self.client_engine.as_mut() else {
            log::error!(
                "[client_world] set_parent entity {entity:#x}: client engine not initialized"
            );
            return;
        };
        deerpunk_engine_common::ecs_validate::assert_entity_alive(
            &ce.world,
            entity,
            "client_world::set_parent",
        );
        ce.world
            .set_parent(entity, if has_parent { Some(parent) } else { None });
    }

    #[methoddb::bind(name = "component_register")]
    pub fn api_client_world_component_register(&self, desc: &ComponentRegisterDesc) -> u64 {
        crate::engine_api::components::register_client_component_desc(self, desc)
    }

    #[methoddb::bind(name = "query")]
    pub fn api_client_world_query(
        &mut self,
        require: &[u64],
        exclude: &[u64],
        out: *mut u64,
        max: usize,
    ) -> usize {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        let mut ids = Vec::new();
        ce.world.query_scoped_filtered(require, exclude, |batches| {
            if let Some(batches) = batches {
                for batch in batches {
                    let entities =
                        unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                    ids.extend_from_slice(entities);
                }
            }
        });
        let mut written = 0usize;
        for &e in &ids {
            if written >= max || out.is_null() {
                break;
            }
            unsafe {
                *out.add(written) = e;
            }
            written += 1;
        }
        written
    }

    #[methoddb::bind(name = "system_register")]
    pub fn api_client_world_system_register(
        &mut self,
        name: &str,
        query: &str,
        run: crate::gamelib_system::WorldProgressSystemFn,
        user_data: *mut c_void,
        interval_secs: f32,
    ) -> u64 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        crate::gamelib_system::register_progress_system(
            &ce.world,
            name,
            query,
            run,
            user_data,
            interval_secs,
        )
    }

    #[methoddb::bind(name = "system_set_stage")]
    pub fn api_client_world_system_set_stage(&mut self, system_id: u64, stage: &str) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return -1;
        };
        crate::gamelib_system::set_system_stage(&ce.world, system_id, stage)
    }

    #[methoddb::bind(name = "system_set_interval")]
    pub fn api_client_world_system_set_interval(
        &mut self,
        system_id: u64,
        interval_secs: f32,
    ) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return -1;
        };
        crate::gamelib_system::set_progress_system_interval(&ce.world, system_id, interval_secs);
        0
    }

    #[methoddb::bind(name = "register_observer")]
    pub fn api_client_world_register_observer(
        &mut self,
        query_ptr: *mut u8,
        query_len: usize,
        events: u32,
        callback_ptr: u64,
    ) -> i32 {
        if callback_ptr == 0 {
            return 0;
        }
        let callback: extern "C" fn(u64) = unsafe { std::mem::transmute(callback_ptr) };
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        if query_ptr.is_null() || query_len == 0 || callback as usize == 0 {
            return 0;
        }
        let query = unsafe {
            std::str::from_utf8_unchecked(std::slice::from_raw_parts(query_ptr, query_len))
        };
        let on_add = events & 1 != 0;
        let on_set = events & 2 != 0;
        match deerpunk_engine_common::ecs_observer::register_client_observer(
            &ce.world, query, on_add, on_set, callback,
        ) {
            Ok(()) => 1,
            Err(e) => {
                log::error!("[client_world] register_observer '{query}': {e}");
                0
            }
        }
    }
}

#[methoddb::namespace(name = "v1:particles", on_host, scope = ["server", "client"])]
impl crate::Host {
    /// Spawn a burst of an engine catalog effect on the client.
    /// `payload_json` is a serialized `SpawnPayload` (`{}` = template defaults);
    /// plain serializable so the net layer can forward it verbatim.
    #[methoddb::bind(name = "spawn_burst")]
    pub fn api_particles_spawn_burst(
        &mut self,
        effect: &str,
        x: f32,
        y: f32,
        z: f32,
        vx: f32,
        vy: f32,
        vz: f32,
        payload_json: &str,
    ) -> u32 {
        self.spawn_particles_burst(effect, [x, y, z], [vx, vy, vz], payload_json)
    }

    /// Register the world raycast hook used by `collide_world` affectors.
    /// Called from the client particle tick; `user_data` is passed through
    /// verbatim and must stay alive (no drop callback).
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "set_world_collider")]
    pub fn api_particles_set_world_collider(
        &mut self,
        raycast: crate::particles_spawn::ParticleRaycastFn,
        user_data: *mut c_void,
    ) -> u32 {
        self.set_particles_world_collider(raycast, user_data)
    }
}

impl crate::Host {
    /// Log + failure value for the retired unpacked mesh binds
    /// (`v1:mesh:create` / `create_with` / `update`): `0` handle / `false`.
    fn mesh_upload_rejected(method: &str) -> usize {
        log::error!(
            "{method}: unpacked mesh upload was removed with the GPU persistent scene; \
             meshes must arrive packed (`v1:mesh:create_packed` / `update_packed` / `write_packed_dirty`)"
        );
        0
    }
}

#[methoddb::namespace(name = "v1:mesh", on_host, scope = ["client", "server"])]
impl crate::Host {
    /// Retired unpacked upload: the mesh path is packed-only (the GPU scene
    /// draws persistent slots from packed GPU ranges). The bind stays for ABI
    /// stability; it always reports failure.
    #[methoddb::bind(name = "create")]
    pub fn api_mesh_create(
        &mut self,
        _positions: *const f32,
        _vertex_count: u32,
        _normals: *const f32,
        _uvs: *const f32,
        _indices: *const c_void,
        _index_count: u32,
        _joint_indices: *const c_void,
        _joint_weights: *const f32,
        _lightmap_uvs: *const f32,
        _lightmap_styles: *const f32,
        _atlas_rects: *const f32,
        _vertex_size: u32,
        _vertex_bytes: *mut u8,
        _vertex_byte_len: u32,
    ) -> usize {
        Self::mesh_upload_rejected("v1:mesh:create")
    }

    /// Like `v1:mesh:create` but tags the mesh with a registered custom
    /// allocator (`allocator_id`) so the renderer routes uploads/frees
    /// through it instead of the built-in slab. Used by streaming voxel
    /// chunks to reclaim GPU regions on rebuild.
    ///
    /// Retired unpacked upload (see `v1:mesh:create`); always reports failure.
    #[methoddb::bind(name = "create_with")]
    pub fn api_mesh_create_with(
        &mut self,
        _positions: *const f32,
        _vertex_count: u32,
        _normals: *const f32,
        _uvs: *const f32,
        _indices: *const c_void,
        _index_count: u32,
        _joint_indices: *const c_void,
        _joint_weights: *const f32,
        _lightmap_uvs: *const f32,
        _lightmap_styles: *const f32,
        _atlas_rects: *const f32,
        _vertex_size: u32,
        _vertex_bytes: *mut u8,
        _vertex_byte_len: u32,
        _allocator_id: u32,
    ) -> usize {
        Self::mesh_upload_rejected("v1:mesh:create_with")
    }

    /// Replace CPU vertices of an existing mesh. Same [`MeshHandle`] and `content_id`.
    /// Bumps `gpu_revision`; the renderer re-uploads on the next extract. No GPU calls here.
    ///
    /// Retired unpacked upload (see `v1:mesh:create`); always reports failure.
    #[methoddb::bind(name = "update")]
    pub fn api_mesh_update(
        &mut self,
        _handle: usize,
        _positions: *const f32,
        _vertex_count: u32,
        _normals: *const f32,
        _uvs: *const f32,
        _indices: *const c_void,
        _index_count: u32,
        _joint_indices: *const c_void,
        _joint_weights: *const f32,
        _lightmap_uvs: *const f32,
        _lightmap_styles: *const f32,
        _atlas_rects: *const f32,
        _vertex_size: u32,
        _vertex_bytes: *mut u8,
        _vertex_byte_len: u32,
    ) -> i32 {
        Self::mesh_upload_rejected("v1:mesh:update") as i32
    }

    /// Packed buffer + caller AABB. No position array, no bounds scan on the host.
    #[methoddb::bind(name = "update_packed")]
    pub fn api_mesh_update_packed(
        &mut self,
        handle: usize,
        bounds_min_x: f32,
        bounds_min_y: f32,
        bounds_min_z: f32,
        bounds_max_x: f32,
        bounds_max_y: f32,
        bounds_max_z: f32,
        vertex_size: u32,
        vertex_bytes: *mut u8,
        vertex_byte_len: u32,
        indices: *const c_void,
        index_count: u32,
    ) -> i32 {
        use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
        let desc = crate::mesh_upload::MeshPackedDesc {
            bounds_min: [bounds_min_x, bounds_min_y, bounds_min_z],
            bounds_max: [bounds_max_x, bounds_max_y, bounds_max_z],
            vertex_size,
            vertex_bytes,
            vertex_byte_len,
            indices: indices as *const u32,
            index_count,
            allocator_id: 0,
        };
        let Some(mesh) = crate::mesh_upload::mesh_from_packed(&desc) else {
            return 0;
        };
        if self.mesh_registry.replace(MeshHandle(handle), mesh) {
            1
        } else {
            0
        }
    }

    /// Resize the mesh's vertex bytes and index storage. Returns 1 and writes pointers
    /// (as usize) when the handle is live. Same allocation when sizes match.
    #[methoddb::bind(name = "get_buffer")]
    pub fn api_mesh_get_buffer(
        &mut self,
        handle: usize,
        vertex_bytes: u32,
        index_count: u32,
        out_vertex_ptr: *mut u64,
        out_index_ptr: *mut u64,
    ) -> i32 {
        use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
        let Some((verts, indices)) = self.mesh_registry.resize_buffers(
            MeshHandle(handle),
            vertex_bytes as usize,
            index_count as usize,
        ) else {
            return 0;
        };
        if !out_vertex_ptr.is_null() {
            unsafe { *out_vertex_ptr = verts as u64 };
        }
        if !out_index_ptr.is_null() {
            unsafe { *out_index_ptr = indices as u64 };
        }
        1
    }

    /// CPU buffer changed. Renderer re-uploads on the next extract. No GPU work here.
    #[methoddb::bind(name = "mark_dirty")]
    pub fn api_mesh_mark_dirty(&mut self, handle: usize) -> i32 {
        use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
        if self.mesh_registry.mark_dirty(MeshHandle(handle)) {
            1
        } else {
            0
        }
    }

    /// Like [`api_mesh_update_packed`] but inserts a new handle. `allocator_id` 0 = default slab.
    #[methoddb::bind(name = "create_packed")]
    pub fn api_mesh_create_packed(
        &mut self,
        bounds_min_x: f32,
        bounds_min_y: f32,
        bounds_min_z: f32,
        bounds_max_x: f32,
        bounds_max_y: f32,
        bounds_max_z: f32,
        vertex_size: u32,
        vertex_bytes: *mut u8,
        vertex_byte_len: u32,
        indices: *const c_void,
        index_count: u32,
        allocator_id: u32,
    ) -> usize {
        let desc = crate::mesh_upload::MeshPackedDesc {
            bounds_min: [bounds_min_x, bounds_min_y, bounds_min_z],
            bounds_max: [bounds_max_x, bounds_max_y, bounds_max_z],
            vertex_size,
            vertex_bytes,
            vertex_byte_len,
            indices: indices as *const u32,
            index_count,
            allocator_id,
        };
        match crate::mesh_upload::mesh_from_packed(&desc) {
            Some(mesh) => self.mesh_registry.insert(mesh).0,
            None => 0,
        }
    }

    /// Like [`api_mesh_create_packed`] but tags the mesh with `batch_id`:
    /// the client renderer uploads the whole batch as ONE vertex+index slab
    /// allocation at its next prep (see `Renderer::queue_slab_batch`), and
    /// each mesh's draw slices its own sub-range. `batch_id` 0 = unbatched
    /// (identical to `create_packed`). Creation stays CPU-only; the batch
    /// upload replaces the N separate first-draw uploads.
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "create_packed_batch")]
    pub fn api_mesh_create_packed_batch(
        &mut self,
        bounds_min_x: f32,
        bounds_min_y: f32,
        bounds_min_z: f32,
        bounds_max_x: f32,
        bounds_max_y: f32,
        bounds_max_z: f32,
        vertex_size: u32,
        vertex_bytes: *mut u8,
        vertex_byte_len: u32,
        indices: *const c_void,
        index_count: u32,
        allocator_id: u32,
        batch_id: u64,
    ) -> usize {
        let desc = crate::mesh_upload::MeshPackedDesc {
            bounds_min: [bounds_min_x, bounds_min_y, bounds_min_z],
            bounds_max: [bounds_max_x, bounds_max_y, bounds_max_z],
            vertex_size,
            vertex_bytes,
            vertex_byte_len,
            indices: indices as *const u32,
            index_count,
            allocator_id,
        };
        let Some(mesh) = crate::mesh_upload::mesh_from_packed(&desc) else {
            return 0;
        };
        let handle = self.mesh_registry.insert(mesh);
        if batch_id != 0 {
            if let Some(ce) = self.client_engine.as_mut() {
                ce.renderer_mut().queue_slab_batch(batch_id, handle);
            }
        }
        handle.0 as usize
    }

    /// Register a custom (game-supplied) mesh allocator. The engine wraps
    /// the FFI vtable + opaque ctx in a `ForeignMeshAllocator`, pushes it
    /// onto the client renderer's allocator table, and returns a stable
    /// id. The id is reused across `create_with` calls. Used by streaming
    /// voxel chunks to reclaim GPU regions on rebuild.
    ///
    /// `vtable_bytes` is the raw byte representation of
    /// `MeshAllocatorVTable` (three `extern "C" fn` pointers, `repr(C)`).
    /// `alloc_ctx` is an opaque pointer the engine passes back to every
    /// vtable call; the game keeps ownership and must keep it alive until
    /// the allocator is unregistered (engine shutdown / level end).
    ///
    /// Returns `u32::MAX` on failure (no client renderer, bad name, bad
    /// vtable size). Re-registering an existing name returns the
    /// previously assigned id without pushing a new entry.
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "register_allocator")]
    pub fn api_mesh_register_allocator(
        &mut self,
        name: &str,
        vtable_bytes: &[u8],
        alloc_ctx: *mut u8,
    ) -> u32 {
        use deerpunk_engine_common::resource::mesh_allocator::{
            ForeignMeshAllocator, MeshAllocatorRegistration, MeshAllocatorVTable,
        };

        if name.is_empty() {
            return u32::MAX;
        }
        // Idempotent: re-registering the same name returns the old id.
        if let Some(&id) = self.mesh_allocator_names.get(name) {
            return id;
        }
        if vtable_bytes.len() != std::mem::size_of::<MeshAllocatorVTable>() {
            return u32::MAX;
        }
        let vtable = unsafe {
            std::ptr::read_unaligned(vtable_bytes.as_ptr() as *const MeshAllocatorVTable)
        };
        let reg = MeshAllocatorRegistration {
            vtable,
            ctx: alloc_ctx,
        };

        let Some(ce) = self.client_engine.as_mut() else {
            // Server-only host: nothing to register with.
            return u32::MAX;
        };
        let id = ce
            .renderer_mut()
            .register_mesh_allocator(Box::new(ForeignMeshAllocator::new(reg)));
        self.mesh_allocator_names.insert(name.to_owned(), id);
        id
    }

    /// Look up a registered allocator's id by name. Returns `u32::MAX` if
    /// no allocator is registered under `name`.
    #[methoddb::bind(name = "allocator_id")]
    pub fn api_mesh_allocator_id(&self, name: &str) -> u32 {
        self.mesh_allocator_names
            .get(name)
            .copied()
            .unwrap_or(u32::MAX)
    }

    /// Keep a mesh that is not referenced by `Mesh3D`.
    /// The game calls this when it owns the handle (chunk layers) and
    /// [`api_mesh_unpin`] when that owner drops it.
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "pin")]
    pub fn api_mesh_pin(&mut self, handle: usize) {
        use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
        let Some(ce) = self.client_engine.as_mut() else {
            return;
        };
        ce.mesh_pin_handle(&mut self.mesh_registry, MeshHandle(handle));
    }

    /// Inverse of [`api_mesh_pin`].
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "unpin")]
    pub fn api_mesh_unpin(&mut self, handle: usize) {
        use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
        let Some(ce) = self.client_engine.as_mut() else {
            return;
        };
        ce.mesh_unpin_handle(&mut self.mesh_registry, MeshHandle(handle));
    }

    /// `v1:mesh:release` is **removed**: mesh lifetime is owned by the
    /// `MeshRegistry` and reclaimed by its per-frame sweep. Calling this
    /// entry point is a programming error — there is no valid use case.
    #[methoddb::bind(name = "release")]
    pub fn api_mesh_release(&mut self, _handle: usize) {
        panic!(
            "v1:mesh:release is removed — mesh lifetime is owned by MeshRegistry and \
            reclaimed by the per-frame sweep. Drop the Mesh3D component or \
            destroy the entity instead."
        );
    }

    #[methoddb::bind(name = "content_id")]
    pub fn api_mesh_content_id(&self, handle: usize) -> u64 {
        use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
        self.mesh_registry.content_id(MeshHandle(handle))
    }
}

#[cfg(feature = "client")]
#[methoddb::namespace(name = "v1:bone_buffer", on_host, scope = ["client"])]
impl crate::Host {
    #[methoddb::bind(name = "alloc")]
    pub fn api_bone_buffer_alloc(&mut self, bone_count: u32) -> u32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        ce.bone_buffer_alloc(bone_count as usize).0
    }

    #[methoddb::bind(name = "free")]
    pub fn api_bone_buffer_free(&mut self, handle: u32) {
        if let Some(ce) = self.client_engine.as_mut() {
            ce.bone_buffer_free(deerpunk_engine_client::bone_buffer_pool::BoneBufferHandle(
                handle,
            ));
        }
    }

    #[methoddb::bind(name = "write")]
    pub fn api_bone_buffer_write(
        &mut self,
        handle: u32,
        matrices_ptr: *const f32,
        bone_count: u32,
    ) -> i32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        if matrices_ptr.is_null() || bone_count == 0 {
            return 0;
        }
        let n = bone_count as usize;
        let floats = n * 16;
        if floats == 0 {
            return 0;
        }
        let slice = unsafe { std::slice::from_raw_parts(matrices_ptr, floats) };
        let mut mats = Vec::with_capacity(n);
        for i in 0..n {
            let off = i * 16;
            let cols: [f32; 16] = slice[off..off + 16].try_into().unwrap_or([0.0; 16]);
            let m = glam::Mat4::from_cols_array(&cols);
            mats.push(m);
        }
        if ce.bone_buffer_write(
            deerpunk_engine_client::bone_buffer_pool::BoneBufferHandle(handle),
            &mats,
        ) {
            1
        } else {
            0
        }
    }
}

/// Skeletal animation resources. Files resolve through the engine file
/// system (`self.fs`, like `exec` / asset paths: gamedir-relative, absolute
/// allowed); the engine owns the loaded skeletons / clips / inverse-bind
/// palettes and their handles. Playback state is not method-driven — game
/// libraries write the `AnimationPlayer` component on the skinned entity.
#[cfg(feature = "client")]
#[methoddb::namespace(name = "v1:anim", on_host, scope = ["client"])]
impl crate::Host {
    /// Load `<path>` (`.ozz` skeleton archive) → handle, `0` on failure.
    #[methoddb::bind(name = "skeleton_load")]
    pub fn api_anim_skeleton_load(&mut self, path: &str) -> u32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        match std::fs::read(self.fs.resolve_asset(path)) {
            Ok(bytes) => {
                let handle = ce.anim_skeleton_load(&bytes);
                if handle == 0 {
                    log::error!("[anim] skeleton_load '{path}' failed (engine log has the cause)");
                }
                handle
            }
            Err(e) => {
                log::error!("[anim] skeleton_load '{path}': {e}");
                0
            }
        }
    }

    /// Load `<path>` (`.ozz` clip archive) → handle, `0` on failure.
    #[methoddb::bind(name = "animation_load")]
    pub fn api_anim_animation_load(&mut self, path: &str) -> u32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        match std::fs::read(self.fs.resolve_asset(path)) {
            Ok(bytes) => {
                let handle = ce.anim_animation_load(&bytes);
                if handle == 0 {
                    log::error!("[anim] animation_load '{path}' failed (engine log has the cause)");
                }
                handle
            }
            Err(e) => {
                log::error!("[anim] animation_load '{path}': {e}");
                0
            }
        }
    }

    /// Build a skeleton from raw joint data → handle, `0` on failure.
    /// `parents` holds little-endian i16 pairs, one per joint, in depth-first
    /// MDL order (`-1` = root; a parent index is always smaller than its
    /// child's). `rest_soa` holds the SoA rest pose as little-endian f32:
    /// `ceil(joints / 4)` elements of 40 floats - translation (3 float4
    /// lanes), rotation quaternion (4 lanes), scale (3 lanes); the engine
    /// copies it into its 16-byte aligned pose allocator. `names` is empty
    /// for unnamed joints, else a NUL-separated blob with exactly one
    /// NUL-terminated name per joint.
    #[methoddb::bind(name = "skeleton_build")]
    pub fn api_anim_skeleton_build(
        &mut self,
        parents: &[u8],
        rest_soa: &[u8],
        names: &[u8],
    ) -> u32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        // The wire is a plain byte blob, decoded lane by lane so no alignment
        // is demanded from the caller (little-endian on every target).
        if parents.len() % 2 != 0 {
            log::error!("[anim] skeleton_build: parents buffer is not i16 pairs");
            return 0;
        }
        let joint_count = parents.len() / 2;
        let parents: Vec<i16> = parents
            .chunks_exact(2)
            .map(|p| i16::from_le_bytes([p[0], p[1]]))
            .collect();
        if rest_soa.len() % 4 != 0 {
            log::error!("[anim] skeleton_build: rest_soa buffer is not f32 lanes");
            return 0;
        }
        let rest_soa: Vec<f32> = rest_soa
            .chunks_exact(4)
            .map(|f| f32::from_le_bytes([f[0], f[1], f[2], f[3]]))
            .collect();
        let names: Option<Vec<String>> = if names.is_empty() {
            None
        } else {
            // Each name is NUL-terminated, including the last one; the single
            // trailing empty element the final NUL produces is the terminator,
            // any further empty names are real empty names.
            let mut split: Vec<String> = names
                .split(|&b| b == 0)
                .map(|n| String::from_utf8_lossy(n).into_owned())
                .collect();
            if split.last().map(String::is_empty).unwrap_or(false) {
                split.pop();
            }
            if split.len() != joint_count {
                log::error!(
                    "[anim] skeleton_build: {} names for {joint_count} joints",
                    split.len()
                );
                return 0;
            }
            Some(split)
        };
        let name_refs: Option<Vec<&str>> = names
            .as_deref()
            .map(|n| n.iter().map(String::as_str).collect());
        let handle = ce.anim_skeleton_build(&parents, &rest_soa, name_refs.as_deref());
        if handle == 0 {
            log::error!("[anim] skeleton_build failed (engine log has the cause)");
        }
        handle
    }

    /// Build a clip from raw per-track keyframes → handle, `0` on failure.
    /// `keys` holds flat keyframe records as little-endian f32, 12 lanes
    /// (48 bytes) per key: track index (i32), time, translation xyz, rotation
    /// quaternion xyzw, scale xyz. `track_count` is the number of tracks
    /// (bones) the clip covers; tracks without keys are valid. `duration` is
    /// clamped up to the last key time (the engine's playback uses the
    /// effective duration). Keys may arrive in any order; per-track times
    /// must be strictly ascending.
    #[methoddb::bind(name = "animation_build")]
    pub fn api_anim_animation_build(
        &mut self,
        duration: f32,
        track_count: u32,
        keys: &[u8],
    ) -> u32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        // 12 f32 lanes per record (deerpunk_engine_animation::KEY_ELEMENT_F32),
        // 4 bytes each.
        const KEY_BYTES: usize = 48;
        if keys.len() % KEY_BYTES != 0 || keys.len() / KEY_BYTES > i32::MAX as usize {
            log::error!("[anim] animation_build: keys buffer is not 48-byte records");
            return 0;
        }
        let keys: Vec<f32> = keys
            .chunks_exact(4)
            .map(|f| f32::from_le_bytes([f[0], f[1], f[2], f[3]]))
            .collect();
        let handle = ce.anim_animation_build(duration, track_count as usize, &keys);
        if handle == 0 {
            log::error!("[anim] animation_build failed (engine log has the cause)");
        }
        handle
    }

    /// Store one skin's inverse-bind palettes → handle, `0` on failure.
    /// `matrices_ptr` holds `count` column-major 4×4 matrices (16 floats per
    /// joint, glTF joint-list order). The engine copies the data.
    #[methoddb::bind(name = "bind_set")]
    pub fn api_anim_bind_set(&mut self, count: u32, matrices_ptr: *const f32) -> u32 {
        let Some(ce) = self.client_engine.as_mut() else {
            return 0;
        };
        if matrices_ptr.is_null() || count == 0 {
            return 0;
        }
        let floats = count as usize * 16;
        let slice = unsafe { std::slice::from_raw_parts(matrices_ptr, floats) };
        let mut binds = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let cols: [f32; 16] = slice[i * 16..(i + 1) * 16].try_into().unwrap_or([0.0; 16]);
            binds.push(glam::Mat4::from_cols_array(&cols));
        }
        ce.anim_bind_set(binds)
    }

    #[methoddb::bind(name = "skeleton_free")]
    pub fn api_anim_skeleton_free(&mut self, handle: u32) {
        if let Some(ce) = self.client_engine.as_mut() {
            ce.anim_skeleton_free(handle);
        }
    }

    #[methoddb::bind(name = "animation_free")]
    pub fn api_anim_animation_free(&mut self, handle: u32) {
        if let Some(ce) = self.client_engine.as_mut() {
            ce.anim_animation_free(handle);
        }
    }

    #[methoddb::bind(name = "bind_free")]
    pub fn api_anim_bind_free(&mut self, handle: u32) {
        if let Some(ce) = self.client_engine.as_mut() {
            ce.anim_bind_free(handle);
        }
    }

    /// Index of the clip in `handles` whose recorded name matches `name`
    /// (case-insensitive) → `-1` when none. Stale handles in the slice are
    /// skipped, not errors.
    #[methoddb::bind(name = "clip_find")]
    pub fn api_anim_clip_find(&mut self, handles: &[u64], name: &str) -> i32 {
        let Some(ce) = self.client_engine.as_ref() else {
            return -1;
        };
        let handles: Vec<u32> = handles.iter().map(|h| *h as u32).collect();
        ce.anim_clip_find(&handles, name)
    }

    /// Log the live pool counts and return their sum (leak diagnostics).
    #[methoddb::bind(name = "stats")]
    pub fn api_anim_stats(&mut self) -> usize {
        let Some(ce) = self.client_engine.as_ref() else {
            return 0;
        };
        let (s, c, b) = ce.anim_stats();
        s + c + b
    }
}

// ── Main-host stubs for server-thread binds ──────────────────
//
// The sim thread owns the server world/engine now (`ServerThreadCtx`, ctx =
// "server" tramps). These host-side entries keep the client DLL's resolver
// table complete (EngineApi::new resolves every name); bodies mirror the old
// main-host behavior (no server engine → neutral/error returns).

#[methoddb::namespace(name = "v1:world", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "spawn")]
    pub fn api_world_spawn(&mut self) -> u64 {
        log::warn!("[world] spawn on main host (server world is on the sim thread)");
        0
    }

    #[methoddb::bind(name = "spawn_child")]
    pub fn api_world_spawn_child(&mut self, _parent: u64) -> u64 {
        log::warn!("[world] spawn_child on main host (server world is on the sim thread)");
        0
    }

    #[methoddb::bind(name = "set_parent")]
    pub fn api_world_set_parent(&mut self, _child: u64, _parent: u64, _has_parent: bool) {
        log::warn!("[world] set_parent on main host (server world is on the sim thread)");
    }

    #[methoddb::bind(name = "is_alive")]
    pub fn api_world_is_alive(&self, _entity: u64) -> bool {
        false
    }

    #[methoddb::bind(name = "has")]
    pub fn api_world_has(&self, _entity: u64, _comp: u64) -> bool {
        false
    }

    #[methoddb::bind(name = "remove")]
    pub fn api_world_remove(&mut self, _entity: u64, _comp: u64) {}

    #[methoddb::bind(name = "get")]
    pub fn api_world_get(&mut self, _entity: u64, _comp: u64) -> *mut c_void {
        std::ptr::null_mut()
    }

    #[methoddb::bind(name = "set")]
    pub fn api_world_set(&mut self, _entity: u64, _comp: u64, _data: *const c_void, _size: usize) {
        log::warn!("[world] set on main host (server world is on the sim thread)");
    }

    #[methoddb::bind(name = "clear")]
    pub fn api_world_clear(&mut self) {}

    #[methoddb::bind(name = "set_entity_name")]
    pub fn api_world_set_entity_name(&mut self, _entity: u64, _name: &str) {
        log::warn!("[world] set_entity_name on main host (server world is on the sim thread)");
    }

    #[methoddb::bind(name = "free_value")]
    pub fn api_world_free_value(&mut self, _ptr: *mut c_void) {}

    #[methoddb::bind(name = "spawn_prefab")]
    pub fn api_world_spawn_prefab(&mut self, _name: &str) -> u64 {
        0
    }
}

#[methoddb::namespace(name = "v1:world", on_host, scope = ["server"])]
impl crate::Host {
    #[methoddb::bind(name = "destroy")]
    pub fn api_world_destroy(&mut self, _entity: u64) {}

    #[methoddb::bind(name = "destroy_deferred")]
    pub fn api_world_destroy_deferred(&mut self, _entity: u64) {}

    #[methoddb::bind(name = "component_register")]
    pub fn api_world_component_register(&mut self, _desc: &ComponentRegisterDesc) -> u64 {
        log::warn!("[world] component_register on main host (server world is on the sim thread)");
        0
    }
}

#[methoddb::namespace(name = "v1:world", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "query")]
    pub fn api_world_query(
        &mut self,
        _require: &[u64],
        _exclude: &[u64],
        _out: *mut u64,
        _max: usize,
    ) -> usize {
        0
    }

    #[methoddb::bind(name = "query_count")]
    pub fn api_world_query_count(&mut self, _require: &[u64], _exclude: &[u64]) -> usize {
        0
    }

    #[methoddb::bind(name = "query_matches")]
    pub fn api_world_query_matches(
        &self,
        _entity: u64,
        _require: &[u64],
        _exclude: &[u64],
    ) -> bool {
        false
    }

    #[methoddb::bind(name = "query_prepare")]
    pub fn api_world_query_prepare(&mut self, _expr: &str) -> u32 {
        0
    }

    #[methoddb::bind(name = "query_execute")]
    pub fn api_world_query_execute(
        &mut self,
        _query_id: u32,
        _callback: crate::gamelib_abi::WorldQueryCallback,
        _ctx: *mut c_void,
    ) {
    }

    #[methoddb::bind(name = "system_register")]
    pub fn api_world_system_register(
        &mut self,
        _name: &str,
        _query: &str,
        _run: crate::gamelib_abi::WorldProgressSystemFn,
        _user_data: *mut c_void,
        _interval_secs: f32,
    ) -> u64 {
        0
    }

    #[methoddb::bind(name = "system_set_stage")]
    pub fn api_world_system_set_stage(&mut self, _system_id: u64, _stage: &str) -> i32 {
        0
    }

    #[methoddb::bind(name = "system_set_interval")]
    pub fn api_world_system_set_interval(&mut self, _system_id: u64, _interval_secs: f32) -> i32 {
        0
    }
}

#[methoddb::namespace(name = "v1:server", on_host, scope = ["server", "client"])]
impl crate::Host {
    /// Server enable/disable runs on the sim thread; main host reflects it via
    /// the console channel (`v1:server:set_enabled` is a server-ctx bind).
    #[methoddb::bind(name = "set_enabled")]
    pub fn api_set_server_enabled(&mut self, _enabled: bool) {}

    #[methoddb::bind(name = "activated")]
    pub fn api_server_activated(&mut self) {
        self.on_server_activated();
    }

    /// Mirrored sim-thread engine state (no engine on the main host anymore).
    #[methoddb::bind(name = "is_enabled")]
    pub fn api_server_is_enabled(&self) -> i32 {
        if self.listen_server_enabled() {
            1
        } else {
            0
        }
    }

    #[methoddb::bind(name = "sim_time_secs")]
    pub fn api_server_sim_time_secs(&self) -> f32 {
        0.0
    }
}

#[methoddb::namespace(name = "v1:physics", on_host, scope = ["server", "client"])]
impl crate::Host {
    /// Client-side physics on this Host: the query-only backend attached to
    /// the client world (see `client_physics.rs`). Server-scope callers reach
    /// the sim-thread backend through the `ServerThreadCtx` binds instead.
    #[methoddb::bind(name = "trace_line")]
    pub fn api_physics_trace_line(
        &mut self,
        ox: f32,
        oy: f32,
        oz: f32,
        ex: f32,
        ey: f32,
        ez: f32,
        exclude_entity: u64,
        out: &mut PhysicsTraceResult,
    ) -> i32 {
        crate::client_physics::client_physics_trace_line(
            self,
            ox,
            oy,
            oz,
            ex,
            ey,
            ez,
            exclude_entity,
            out,
        )
    }

    #[methoddb::bind(name = "create_shape")]
    pub fn api_physics_create_shape(&mut self, abi: &[u8]) -> u32 {
        if abi.is_empty() {
            return 0;
        }
        self.client_physics.create_shape(abi)
    }

    #[methoddb::bind(name = "destroy_shape")]
    pub fn api_physics_destroy_shape(&mut self, handle: u32) -> i32 {
        self.client_physics.destroy_shape(handle);
        0
    }

    #[methoddb::bind(name = "create_parts")]
    pub fn api_physics_create_parts(
        &mut self,
        parts_ptr: *const ColliderPart,
        count: usize,
    ) -> u32 {
        if parts_ptr.is_null() || count == 0 {
            return 0;
        }
        let parts = unsafe { std::slice::from_raw_parts(parts_ptr, count) };
        self.client_physics.create_parts(parts)
    }

    #[methoddb::bind(name = "destroy_parts")]
    pub fn api_physics_destroy_parts(&mut self, handle: u32) -> i32 {
        self.client_physics.destroy_parts(handle);
        0
    }

    #[methoddb::bind(name = "set_body_linvel")]
    pub fn api_physics_set_body_linvel(&mut self, entity: u64, vx: f32, vy: f32, vz: f32) -> i32 {
        self.client_physics.set_body_linvel(entity, [vx, vy, vz]);
        0
    }

    #[methoddb::bind(name = "cast_capsule")]
    pub fn api_physics_cast_capsule(
        &mut self,
        center: *const f32,
        half_height: f32,
        radius: f32,
        dir: *const f32,
        max_dist: f32,
        exclude_entity: u64,
        out: &mut CapsuleCastHitOut,
    ) -> i32 {
        self.api_physics_cast_capsule_masked(
            center,
            half_height,
            radius,
            dir,
            max_dist,
            exclude_entity,
            u32::MAX,
            out,
        )
    }

    #[methoddb::bind(name = "cast_capsule_masked")]
    pub fn api_physics_cast_capsule_masked(
        &mut self,
        center: *const f32,
        half_height: f32,
        radius: f32,
        dir: *const f32,
        max_dist: f32,
        exclude_entity: u64,
        mask: u32,
        out: &mut CapsuleCastHitOut,
    ) -> i32 {
        // SAFETY: both input vectors are borrowed from the SDK for this call.
        unsafe {
            out.cast(
                self.client_physics.as_mut(),
                center,
                half_height,
                radius,
                dir,
                max_dist,
                exclude_entity,
                mask,
            )
        }
    }

    /// Contact-force events are a server-sim feature: the client backend has
    /// none, so this is a no-op (kept so the client DLL's resolver table is
    /// complete).
    #[methoddb::bind(name = "set_contact_events")]
    pub fn api_physics_set_contact_events(&mut self, entity: u64, enable: u32) -> i32 {
        self.client_physics.set_contact_events(entity, enable != 0);
        0
    }

    /// Client-side no-op counterpart of the server `pop_contacts` bind: writes
    /// nothing, returns 0.
    #[methoddb::bind(name = "pop_contacts")]
    pub fn api_physics_pop_contacts(&mut self, out: *mut c_void, max: usize) -> i32 {
        let _ = (out, max);
        0
    }
}

#[methoddb::namespace(name = "v1:schedule", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "add_system")]
    pub fn api_schedule_add_system(
        &mut self,
        _system_fn: ScheduleSystemFn,
        _user_data: *mut c_void,
    ) {
    }

    #[methoddb::bind(name = "add_named_system")]
    pub fn api_schedule_add_named_system(
        &mut self,
        _name: &str,
        _system_fn: ScheduleSystemFn,
        _user_data: *mut c_void,
    ) {
    }

    #[methoddb::bind(name = "add_named_rate_system")]
    pub fn api_schedule_add_named_rate_system(
        &mut self,
        _name: &str,
        _rate_hz: f32,
        _system_fn: ScheduleSystemFn,
        _user_data: *mut c_void,
    ) {
    }

    #[methoddb::bind(name = "clear")]
    pub fn api_schedule_clear(&mut self) {}

    #[methoddb::bind(name = "run")]
    pub fn api_schedule_run(&mut self, _delta_time: f32) {}
}

#[methoddb::namespace(name = "v1:players", on_host, scope = ["server", "client"])]
impl crate::Host {
    #[methoddb::bind(name = "set_entity")]
    pub fn api_players_set_entity(&mut self, _slot: u32, _entity: u64) -> i32 {
        -1
    }

    #[methoddb::bind(name = "get_usercmd")]
    pub fn api_players_get_usercmd(&self, _slot: u32, _out: *mut u8, _out_len: usize) -> i32 {
        -1
    }

    /// Main host never owns the server engine → no queued cmd.
    #[methoddb::bind(name = "pop_usercmd")]
    pub fn api_players_pop_usercmd(&mut self, _slot: u32, _out: *mut u8, _out_len: usize) -> i32 {
        -1
    }

    /// Main host never owns the server engine → nothing to stage; the real
    /// setter lives in `server_ctx.rs` (`ctx = "server"`). Arguments are still
    /// validated so callers get a meaningful error, not a silent swallow.
    #[methoddb::bind(name = "set_usercmd_ack_payload")]
    pub fn api_players_set_usercmd_ack_payload(
        &mut self,
        _slot: u32,
        _sequence: u32,
        data: *const u8,
        len: usize,
    ) -> i32 {
        if len > UserCmdAckRpc::MAX_GAME_PAYLOAD {
            return -2;
        }
        if len > 0 && data.is_null() {
            return -1;
        }
        -1
    }

    /// Copy the opaque payload the client accepted with `sequence` into `out`.
    /// Returns the byte count, or negative when stale (`sequence` is not the
    /// last accepted ack), the buffer is too small, or no client is active.
    /// Never truncates; the slice is capped at `MAX_GAME_PAYLOAD`, which the
    /// stored payload cannot exceed.
    #[methoddb::bind(name = "usercmd_ack_payload")]
    pub fn api_players_usercmd_ack_payload(
        &self,
        sequence: u32,
        out: *mut u8,
        out_len: usize,
    ) -> i32 {
        if out_len > 0 && out.is_null() {
            return -1;
        }
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_ref() {
            let cap = out_len.min(UserCmdAckRpc::MAX_GAME_PAYLOAD);
            let buf = if cap == 0 {
                &mut [][..]
            } else {
                unsafe { std::slice::from_raw_parts_mut(out, cap) }
            };
            return match client.usercmd_channel.ack_payload(sequence, buf) {
                Some(n) => n as i32,
                None => -3,
            };
        }
        -1
    }
}

#[methoddb::namespace(name = "v1:net", on_host, scope = ["server", "client"])]
impl crate::Host {
    /// Old main-host behavior: no server engine on this host → -1.
    #[methoddb::bind(name = "pop_client_command")]
    pub fn api_net_pop_client_command(
        &mut self,
        _out_slot: *mut f32,
        _out_buf: *mut u8,
        _out_buf_len: usize,
    ) -> i32 {
        -1
    }
}
