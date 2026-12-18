use crate::Resolver;
use deerpunk_engine_common::network::{UserCmd, USERCMD_SIZE};

/// Result of [`NetApi::send_usercmd`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsercmdSend {
    Sent,
    Throttled,
}

fn resolve(r: Resolver, name: &str) -> Option<*const ()> {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

type BlobSendFn = extern "C" fn(*mut u8, u32, u64, *const u8, usize) -> i32;
type BlobTakeFn = extern "C" fn(*mut u8, *mut u32, *mut u64, *mut u8, usize) -> i32;
type ClientCmdFn = extern "C" fn(*mut u8, *const u8, usize) -> i32;
type SetEnabledFn = extern "C" fn(*mut u8, i32) -> i32;
type IsEnabledFn = extern "C" fn(*mut u8) -> i32;
type ServerActivatedFn = extern "C" fn(*mut u8) -> i32;
type InGameFn = extern "C" fn(*mut u8) -> i32;
type SetPlayerEntityFn = extern "C" fn(*mut u8, u32, u64) -> i32;
type SendUsercmdFn = extern "C" fn(*mut u8, *const u8, usize) -> i32;
type SendClientCommandFn = extern "C" fn(*mut u8, *const u8, usize) -> i32;
type PopClientCommandFn = extern "C" fn(*mut u8, *mut f32, *mut u8, usize) -> i32;
type GetUsercmdFn = extern "C" fn(*mut u8, u32, *mut u8, usize) -> i32;
type MoveSnapshotFn = extern "C" fn(*mut u8, *mut f32, usize, *mut u64) -> i32;
/// yaw, pitch, roll, eye_height, fov_y (radians where angular).
type LocalEntityFn = extern "C" fn(*mut u8) -> u64;
/// register(name, size) → msgid (>0) or -1
type UmRegisterFn = extern "C" fn(*mut u8, *const u8, usize, i16) -> i32;
/// send(dest, name, data) — dest 0 = broadcast; >0 = player slot
type UmSendFn = extern "C" fn(*mut u8, i32, *const u8, usize, *const u8, usize) -> i32;
/// hook(name, callback) — client MsgFunc
type UmHookFn = extern "C" fn(
    *mut u8,
    *const u8,
    usize,
    extern "C" fn(*const u8, usize, *const u8, usize),
) -> i32;
type PlayerNetIdFn = extern "C" fn(*mut u8, u32) -> u32;
type ClientSetViewNetIdFn = extern "C" fn(*mut u8, u16) -> i32;
type UsercmdAckFn = extern "C" fn(*mut u8) -> u32;
type UsercmdOutgoingFn = extern "C" fn(*mut u8) -> u32;
type UsercmdLookupFn = extern "C" fn(*mut u8, u32, *mut u8, usize) -> i32;
type SetSimorgFn = extern "C" fn(*mut u8, f32, f32, f32) -> i32;
type ClearSimorgFn = extern "C" fn(*mut u8) -> i32;
type UsercmdSentTimeFn = extern "C" fn(*mut u8, u32) -> f32;
type ServerFeetFn = extern "C" fn(*mut u8, *mut f32) -> i32;
type PredictionCorrectionFn = extern "C" fn(*mut u8, f32, f32, f32, f32, f32, f32) -> i32;
/// (slot, sequence, data, len) → 0 success, negative error
type SetUsercmdAckPayloadFn = extern "C" fn(*mut u8, u32, u32, *const u8, usize) -> i32;
/// (sequence, out, len) → byte count, negative error
type UsercmdAckPayloadFn = extern "C" fn(*mut u8, u32, *mut u8, usize) -> i32;
pub struct NetApi {
    ctx: *mut u8,
    blob_send_fn: Option<BlobSendFn>,
    blob_take_fn: Option<BlobTakeFn>,
    client_cmd_fn: ClientCmdFn,
    set_enabled_fn: SetEnabledFn,
    is_enabled_fn: IsEnabledFn,
    server_activated_fn: ServerActivatedFn,
    in_game_fn: InGameFn,
    set_player_entity_fn: SetPlayerEntityFn,
    send_usercmd_fn: Option<SendUsercmdFn>,
    send_client_command_fn: SendClientCommandFn,
    pop_client_command_fn: PopClientCommandFn,
    get_usercmd_fn: GetUsercmdFn,
    /// Same ABI as `get_usercmd_fn` (0 = cmd, 1 = empty, -1 = error); None on old hosts.
    pop_usercmd_fn: Option<GetUsercmdFn>,
    move_snapshot_fn: MoveSnapshotFn,
    local_entity_fn: LocalEntityFn,
    um_register_fn: UmRegisterFn,
    um_send_fn: UmSendFn,
    um_hook_fn: UmHookFn,
    player_net_id_fn: PlayerNetIdFn,
    client_set_view_net_id_fn: ClientSetViewNetIdFn,
    usercmd_ack_fn: UsercmdAckFn,
    usercmd_outgoing_fn: UsercmdOutgoingFn,
    usercmd_lookup_fn: UsercmdLookupFn,
    set_simorg_fn: SetSimorgFn,
    clear_simorg_fn: ClearSimorgFn,
    usercmd_sent_time_fn: UsercmdSentTimeFn,
    server_feet_fn: ServerFeetFn,
    prediction_correction_fn: PredictionCorrectionFn,
    /// None on old hosts.
    set_usercmd_ack_payload_fn: Option<SetUsercmdAckPayloadFn>,
    /// None on old hosts.
    usercmd_ack_payload_fn: Option<UsercmdAckPayloadFn>,
}

unsafe impl Send for NetApi {}
unsafe impl Sync for NetApi {}

impl NetApi {
    /// Queue one reliable payload. The client targets slot zero (the server).
    /// False means not queued, including when the peer is backpressured.
    pub fn blob_send(&self, slot: u32, id: u64, data: &[u8]) -> bool {
        (crate::optional_fn(&self.blob_send_fn, "v1:net:blob_send"))(
            self.ctx,
            slot,
            id,
            data.as_ptr(),
            data.len(),
        ) == 1
    }

    /// Pop a complete payload with its authenticated source slot and application ID.
    pub fn blob_take(&self) -> Option<(u32, u64, Vec<u8>)> {
        let (mut slot, mut id) = (0, 0);
        let mut data = Vec::new();
        let take = crate::optional_fn(&self.blob_take_fn, "v1:net:blob_take");
        let len = take(self.ctx, &mut slot, &mut id, data.as_mut_ptr(), 0);
        if len <= 0 || len as usize > deerpunk_engine_common::network::blob::MAX_BLOB_BYTES {
            return None;
        }
        data.reserve_exact(len as usize);
        let n = take(
            self.ctx,
            &mut slot,
            &mut id,
            data.as_mut_ptr(),
            len as usize,
        );
        if n <= 0 || n > len {
            return None;
        }
        // SAFETY: the host initializes exactly n bytes when the buffer fits.
        unsafe { data.set_len(n as usize) };
        Some((slot, id, data))
    }

    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            blob_send_fn: resolve(r, "v1:net:blob_send")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            blob_take_fn: resolve(r, "v1:net:blob_take")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            client_cmd_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:net:client_cmd").expect("v1:net:client_cmd"))
            },
            set_enabled_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:server:set_enabled").expect("v1:server:set_enabled"),
                )
            },
            is_enabled_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:server:is_enabled").expect("v1:server:is_enabled"),
                )
            },
            server_activated_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:server:activated").expect("v1:server:activated"),
                )
            },
            in_game_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:net:in_game").expect("v1:net:in_game"))
            },
            set_player_entity_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:players:set_entity").expect("v1:players:set_entity"),
                )
            },
            send_usercmd_fn: resolve(r, "v1:net:send_usercmd")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            send_client_command_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:net:send_client_command").expect("v1:net:send_client_command"),
                )
            },
            pop_client_command_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:net:pop_client_command").expect("v1:net:pop_client_command"),
                )
            },
            get_usercmd_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:players:get_usercmd").expect("v1:players:get_usercmd"),
                )
            },
            pop_usercmd_fn: resolve(r, "v1:players:pop_usercmd")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            move_snapshot_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:move:snapshot").expect("v1:move:snapshot"))
            },
            local_entity_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:players:local_entity").expect("v1:players:local_entity"),
                )
            },
            um_register_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:net:msg_register").expect("v1:net:msg_register"),
                )
            },
            um_send_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:net:msg_send").expect("v1:net:msg_send"))
            },
            um_hook_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:net:msg_hook").expect("v1:net:msg_hook"))
            },
            player_net_id_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:net:player_net_id").expect("v1:net:player_net_id"),
                )
            },
            client_set_view_net_id_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:client:set_view_net_id").expect("v1:client:set_view_net_id"),
                )
            },
            usercmd_ack_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:players:usercmd_ack").expect("v1:players:usercmd_ack"),
                )
            },
            usercmd_outgoing_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:players:usercmd_outgoing").expect("v1:players:usercmd_outgoing"),
                )
            },
            usercmd_lookup_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:players:usercmd_lookup").expect("v1:players:usercmd_lookup"),
                )
            },
            set_simorg_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:players:set_simorg").expect("v1:players:set_simorg"),
                )
            },
            clear_simorg_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:players:clear_simorg").expect("v1:players:clear_simorg"),
                )
            },
            usercmd_sent_time_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:players:usercmd_sent_time")
                        .expect("v1:players:usercmd_sent_time"),
                )
            },
            server_feet_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:players:server_feet").expect("v1:players:server_feet"),
                )
            },
            prediction_correction_fn: unsafe {
                crate::fn_from_erased(
                    resolve(r, "v1:players:prediction_correction")
                        .expect("v1:players:prediction_correction"),
                )
            },
            set_usercmd_ack_payload_fn: resolve(r, "v1:players:set_usercmd_ack_payload")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            usercmd_ack_payload_fn: resolve(r, "v1:players:usercmd_ack_payload")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
        }
    }

    /// Queue client→server intent (`map <name>`, `disconnect`).
    pub fn client_cmd(&self, line: &str) -> Result<(), String> {
        let bytes = line.as_bytes();
        let rc = (self.client_cmd_fn)(self.ctx, bytes.as_ptr(), bytes.len());
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("net.client_cmd failed: {line}"))
        }
    }

    pub fn set_server_enabled(&self, on: bool) {
        (self.set_enabled_fn)(self.ctx, if on { 1 } else { 0 });
    }

    pub fn server_enabled(&self) -> bool {
        (self.is_enabled_fn)(self.ctx) != 0
    }

    /// Notify host: server world ready (after `map`); host runs local client connect + init.
    pub fn server_activated(&self) {
        (self.server_activated_fn)(self.ctx);
    }

    /// Client in **play** phase (listen in-process or UDP remote).
    pub fn in_game(&self) -> bool {
        (self.in_game_fn)(self.ctx) != 0
    }

    /// Bind a spawned pawn entity to a player connection slot.
    pub fn set_player_entity(&self, slot: u32, entity: u64) {
        (self.set_player_entity_fn)(self.ctx, slot, entity);
    }

    /// Send a 64-byte UserCmd payload to the server (CLC::UserCmd).
    ///
    /// `Sent` = written to the outgoing CLC::UserCmd batch. `Throttled` = `cl_cmdrate`
    /// held the send this frame (not an error): the timed command is retained in the
    /// pending ring and flushed on a later frame (timed commands always sequence before
    /// the throttle check; legacy zero-duration commands keep their unmodified
    /// send-or-drop semantics). `Err` only when the pending ring is full — earlier
    /// pending commands are still flushed on that call.
    pub fn send_usercmd(&self, payload: &[u8; 64]) -> Result<UsercmdSend, String> {
        let rc = (crate::optional_fn(&self.send_usercmd_fn, "v1:net:send_usercmd"))(
            self.ctx,
            payload.as_ptr(),
            payload.len(),
        );
        match rc {
            0 => Ok(UsercmdSend::Sent),
            1 => Ok(UsercmdSend::Throttled),
            _ => Err("net.send_usercmd failed".into()),
        }
    }

    /// Client → server gamelib command (`CLC::ClientCommand`), e.g. `selectslot 3`.
    pub fn send_client_command(&self, line: &str) -> Result<(), String> {
        let bytes = line.as_bytes();
        let rc = (self.send_client_command_fn)(self.ctx, bytes.as_ptr(), bytes.len());
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("net.send_client_command failed: {line}"))
        }
    }

    /// Server: drain one queued client command (FIFO).
    pub fn pop_client_command(&self) -> Option<(u32, String)> {
        use deerpunk_engine_network::MAX_CLIENT_COMMAND_LEN;
        let mut slot = 0.0f32;
        let mut buf = [0u8; MAX_CLIENT_COMMAND_LEN];
        let n = (self.pop_client_command_fn)(self.ctx, &mut slot, buf.as_mut_ptr(), buf.len());
        if n <= 0 {
            return None;
        }
        let line = String::from_utf8_lossy(&buf[..n as usize]).into_owned();
        Some((slot as u32, line))
    }

    /// Sequence number of the latest server-acked UserCmd. Pair with
    /// [`NetApi::server_feet`] for the matching authoritative position.
    pub fn usercmd_ack(&self) -> u32 {
        (self.usercmd_ack_fn)(self.ctx)
    }

    pub fn usercmd_outgoing(&self) -> u32 {
        (self.usercmd_outgoing_fn)(self.ctx)
    }

    pub fn usercmd_lookup(&self, sequence: u32) -> Option<UserCmd> {
        let mut buf = [0u8; USERCMD_SIZE];
        let rc = (self.usercmd_lookup_fn)(self.ctx, sequence, buf.as_mut_ptr(), buf.len());
        if rc != 0 {
            return None;
        }
        UserCmd::decode(&buf)
    }

    pub fn set_simorg(&self, feet: [f32; 3]) {
        (self.set_simorg_fn)(self.ctx, feet[0], feet[1], feet[2]);
    }

    pub fn clear_simorg(&self) {
        (self.clear_simorg_fn)(self.ctx);
    }

    pub fn usercmd_sent_time(&self, sequence: u32) -> Option<f32> {
        let t = (self.usercmd_sent_time_fn)(self.ctx, sequence);
        if t >= 0.0 {
            Some(t)
        } else {
            None
        }
    }

    /// Authoritative feet position paired with [`NetApi::usercmd_ack`]: `Some` only
    /// while an ack position is available for the current ack sequence.
    pub fn server_feet(&self) -> Option<[f32; 3]> {
        let mut out = [0.0f32; 3];
        let rc = (self.server_feet_fn)(self.ctx, out.as_mut_ptr());
        if rc == 0 {
            Some(out)
        } else {
            None
        }
    }

    pub fn prediction_correction(&self, predicted: [f32; 3], authoritative: [f32; 3]) {
        (self.prediction_correction_fn)(
            self.ctx,
            predicted[0],
            predicted[1],
            predicted[2],
            authoritative[0],
            authoritative[1],
            authoritative[2],
        );
    }

    /// Read latest UserCmd for a player slot into a 64-byte buffer.
    pub fn get_usercmd(&self, slot: u32, out: &mut [u8; 64]) -> Result<(), String> {
        let rc = (self.get_usercmd_fn)(self.ctx, slot, out.as_mut_ptr(), out.len());
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("players.get_usercmd slot={slot} failed"))
        }
    }

    /// Client: consume one pending timed UserCmd for the local slot (FIFO, oldest
    /// first). Unlike [`NetApi::get_usercmd`] this pops: the command is removed from
    /// the pending ring and will not be replayed/resent by the engine. Timed commands
    /// only — legacy zero-duration commands are never held here.
    pub fn pop_usercmd(&self, slot: u32) -> Result<Option<UserCmd>, String> {
        if self.pop_usercmd_fn.is_none() {
            return Err("players.pop_usercmd not supported by this host".into());
        }
        let mut buf = [0u8; USERCMD_SIZE];
        let rc = (crate::optional_fn(&self.pop_usercmd_fn, "v1:players:pop_usercmd"))(
            self.ctx,
            slot,
            buf.as_mut_ptr(),
            buf.len(),
        );
        match rc {
            0 => UserCmd::decode(&buf)
                .map(Some)
                .ok_or_else(|| format!("players.pop_usercmd slot={slot} invalid payload")),
            1 => Ok(None),
            _ => Err(format!("players.pop_usercmd slot={slot} failed")),
        }
    }

    /// Attach an opaque payload to the timed UserCmd ACK for `slot`/`sequence`
    /// (≤ 512 bytes per the contract's `MAX_GAME_PAYLOAD`). An empty slice
    /// clears any pending payload for that sequence.
    pub fn set_usercmd_ack_payload(
        &self,
        slot: u32,
        sequence: u32,
        data: &[u8],
    ) -> Result<(), String> {
        let set = self
            .set_usercmd_ack_payload_fn
            .ok_or("players.set_usercmd_ack_payload not supported by this host")?;
        let rc = set(self.ctx, slot, sequence, data.as_ptr(), data.len());
        if rc == 0 {
            Ok(())
        } else {
            Err(format!(
                "players.set_usercmd_ack_payload slot={slot} sequence={sequence} failed (rc={rc})"
            ))
        }
    }

    /// Read the payload attached to the timed UserCmd ACK for `sequence` into
    /// `out`; returns the number of bytes written.
    pub fn usercmd_ack_payload(&self, sequence: u32, out: &mut [u8]) -> Result<usize, String> {
        let take = self
            .usercmd_ack_payload_fn
            .ok_or("players.usercmd_ack_payload not supported by this host")?;
        let rc = take(self.ctx, sequence, out.as_mut_ptr(), out.len());
        if rc < 0 || rc as usize > out.len() {
            Err(format!(
                "players.usercmd_ack_payload sequence={sequence} failed (rc={rc})"
            ))
        } else {
            Ok(rc as usize)
        }
    }

    /// Sample current `+forward`/… move state (axes + buttons).
    pub fn move_snapshot(&self, axes: &mut [f32; 4], buttons: &mut u64) -> Result<(), String> {
        let rc = (self.move_snapshot_fn)(self.ctx, axes.as_mut_ptr(), axes.len(), buttons);
        if rc == 0 {
            Ok(())
        } else {
            Err("move.snapshot failed".into())
        }
    }

    /// Local listen player's pawn entity, or `None` if unbound.
    pub fn local_entity(&self) -> Option<u64> {
        let id = (self.local_entity_fn)(self.ctx);
        if id == 0 {
            None
        } else {
            Some(id)
        }
    }

    /// Register a named UserMessage (server **and** client). Returns msgid.
    ///
    /// `size` — max payload bytes, or `-1` / `0` for variable (GoldSrc-style).
    pub fn um_register(&self, name: &str, size: i16) -> Result<u16, String> {
        let bytes = name.as_bytes();
        let rc = (self.um_register_fn)(self.ctx, bytes.as_ptr(), bytes.len(), size);
        if rc > 0 {
            Ok(rc as u16)
        } else {
            Err(format!("um.register '{name}' failed"))
        }
    }

    /// Send UserMessage. `dest = 0` broadcast; `dest > 0` → player slot.
    pub fn um_send(&self, dest: i32, name: &str, data: &[u8]) -> Result<(), String> {
        let nb = name.as_bytes();
        let rc = (self.um_send_fn)(
            self.ctx,
            dest,
            nb.as_ptr(),
            nb.len(),
            data.as_ptr(),
            data.len(),
        );
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("um.send '{name}' failed"))
        }
    }

    /// Broadcast UserMessage to all clients (and apply locally where needed).
    pub fn um_broadcast(&self, name: &str, data: &[u8]) -> Result<(), String> {
        self.um_send(0, name, data)
    }

    /// Send UserMessage to one connection slot.
    pub fn um_send_slot(&self, slot: u32, name: &str, data: &[u8]) -> Result<(), String> {
        self.um_send((slot as i32) + 1, name, data)
    }

    /// Client: hook a UserMessage by name (Xash `pfnHookUserMsg`).
    pub fn um_hook(
        &self,
        name: &str,
        callback: extern "C" fn(*const u8, usize, *const u8, usize),
    ) -> Result<(), String> {
        let nb = name.as_bytes();
        let rc = (self.um_hook_fn)(self.ctx, nb.as_ptr(), nb.len(), callback);
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("um.hook '{name}' failed"))
        }
    }

    /// Server: replication `net_id` for a slot's pawn (`0` = none).
    pub fn player_net_id(&self, slot: u32) -> Option<u16> {
        let id = (self.player_net_id_fn)(self.ctx, slot);
        if id == 0 {
            None
        } else {
            Some(id as u16)
        }
    }

    /// Client: camera follow target (`NetworkEntity` net_id).
    pub fn client_set_view_net_id(&self, net_id: u16) -> Result<(), String> {
        let rc = (self.client_set_view_net_id_fn)(self.ctx, net_id);
        if rc == 0 {
            Ok(())
        } else {
            Err("client.set_view_net_id failed".into())
        }
    }
}
