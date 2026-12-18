//! WebSocket inspector (deerpunk-inspector-protocol).
//! Polled non-blocking from [`Host::frame`] on the main thread; server-world
//! collections (`serverentities`, `players`, `signals`) are served from
//! snapshots the sim thread publishes into [`ServerInspectShare`] (request
//! flag → thread builds → later poll replies, 2s cap, latest-wins). `cliententities` reads
//! the client world synchronously — same thread.

// ARCHIVE. `--inspector-port` / `--inspector-host` never write this cvar
// (`Host::set_cli_inspector` wins at start), so a one-off flag does not
// move the saved port.
deerpunk_engine_common::cvar_def!(
    "sv_inspector_port",
    "9000",
    "WebSocket inspector port (0 = disabled).",
    deerpunk_engine_common::cvar_def::ARCHIVE
);
deerpunk_engine_common::cvar_def!(
    "sv_inspector_host",
    "127.0.0.1",
    "Bind address for inspector WS (e.g. 127.0.0.1 or 0.0.0.0)."
);

mod collection_delta;
mod facts;
mod server_share;
mod signals;
mod ws;

pub(crate) use collection_delta::{CollectionDelta, ListReply};
pub(crate) use facts::{fact_status, validate_fact_name, validate_game_fact, MAX_GAME_FACTS};
pub(crate) use server_share::{now_ms, ServerInspectShare};
pub(crate) use signals::signals_value;

pub(crate) use ws::{WsConnection, WsIncoming};

use std::collections::{HashMap, VecDeque};
use std::io::ErrorKind;
use std::net::TcpListener;
use std::sync::Arc;
use std::time::{Duration, Instant};

use deerpunk_engine_common::components::{EntityName, PrefabId, TransformComponent};
use deerpunk_engine_common::world::World;
use deerpunk_inspector_protocol as proto;
use serde_json::{json, Value};

use deerpunk_engine_common::resource::ResourceManager;

#[cfg(feature = "client")]
use deerpunk_engine_client::client_engine::ClientEngine;

use crate::system_profiler;

/// One `cliententities.list` row (same shape as the server-side row).
pub(crate) struct ClientEntityRow {
    pub(crate) id: u64,
    pub(crate) name: String,
    pub(crate) parent: Option<u64>,
    pub(crate) rev: u64,
    pub(crate) prefab_id: Option<u32>,
    pub(crate) position: Option<[f32; 3]>,
}

/// Read-only main-thread slice for inspector RPC (avoids borrowing `Host` +
/// `Inspector` together). Server-world data flows through `server` snapshots.
pub struct InspectorRpcCtx<'a> {
    pub resources: &'a ResourceManager,
    pub time_secs: f32,
    /// Cvar table (the `cvars` collection reads it on demand).
    pub cvar: &'a crate::cvar::CvarSystem,
    #[cfg(feature = "client")]
    pub client_engine: Option<&'a ClientEngine>,
    /// Server-world snapshots published by the sim thread.
    pub server: &'a ServerInspectShare,
}

const MAX_REQUESTS_PER_FRAME: usize = 64;

/// Prefab id (FNV-1a of classname) from `PrefabId` for an entity row.
pub(crate) fn entity_prefab_id(world: &World, entity: u64) -> Option<u32> {
    let comp = world.component_init::<PrefabId>();
    world.get::<PrefabId>(entity, comp).map(|p| p.id)
}

/// Local position from `TransformComponent` for an entity row.
pub(crate) fn entity_position(world: &World, entity: u64) -> Option<[f32; 3]> {
    let comp = world.component_init::<TransformComponent>();
    world
        .get::<TransformComponent>(entity, comp)
        .map(|t| t.position.to_array())
}

/// Inspector row name: `EntityName` component → native flecs name
/// (`ecs_get_name`, already resolved into `native_fallback` by
/// [`World::inspect_entities`]) → `0x{id:x}` fallback (also in
/// `native_fallback`).
pub(crate) fn entity_display_name(world: &World, entity: u64, native_fallback: &str) -> String {
    let comp = world.component_init::<EntityName>();
    match world.get::<EntityName>(entity, comp) {
        Some(name) if !name.as_str().is_empty() => name.as_str().to_string(),
        _ => native_fallback.to_string(),
    }
}

/// Audio event snapshot for `audio_events.*` RPCs.
#[derive(Clone, Debug, Default)]
pub struct AudioEventSnap {
    pub path: String,
    pub bank: String,
    pub is_3d: bool,
    pub oneshot: bool,
    pub params: Vec<String>,
}

/// `serverentities`/`players` detail request awaiting the sim thread's answer
/// (deferred share hop; same 2s cap the client rows used).
struct PendingGet {
    request_id: Value,
    seq: u64,
    since: Instant,
    /// ERR message when the reply carries `_error` (e.g. "player not found").
    not_found_msg: &'static str,
}

/// `serverentities`/`players`/`signals` list request awaiting a fresh
/// snapshot (latest-wins: a second list supersedes the queued request id).
struct PendingList {
    request_id: Value,
    /// Snapshot generation at queue time; the reply waits for a publish
    /// newer than this so it never serves a pre-request snapshot.
    wait_gen: u64,
    since: Instant,
    /// "server world did not answer …" timeout text.
    timeout_what: &'static str,
}

/// Max age of an in-flight deferred request before it errors out.
const PENDING_GET_TIMEOUT: Duration = Duration::from_secs(2);

struct ClientState {
    socket: WsConnection,
    pending_entities_list: Option<PendingList>,
    pending_players_list: Option<PendingList>,
    pending_signals_list: Option<PendingList>,
    pending_entities_get: Option<PendingGet>,
    pending_players_get: Option<PendingPlayersGet>,
}

struct PendingPlayersGet {
    request_id: Value,
    index: u64,
    wait_gen: u64,
    since: Instant,
}

struct ActiveInspector {
    listener: TcpListener,
    clients: HashMap<u64, ClientState>,
    next_client_id: u64,
    collections: Vec<proto::CollectionDescriptor>,
    /// Delta history for the synchronous `cliententities` collection.
    cliententities_delta: CollectionDelta,
}

/// Capture request attached to a `frame.step` job (`capture: true`).
#[derive(Clone, Debug)]
pub struct CaptureParams {
    /// File stem for `screenshots/<name>.png` (sanitized; timestamp fallback).
    pub name: Option<String>,
    /// Copy after the UI passes (menu + HUD in the frame), not before them.
    pub ui: bool,
    /// Attach the PNG as base64 in the reply (`png` field).
    pub inline: bool,
    /// Downscale target width (aspect preserved); 0 keeps the native size.
    pub max_width: u32,
}

/// A control request that needs the whole `Host` mutable. Parsed in
/// [`Inspector::poll`], executed by the host loop between frames
/// ([`crate::Host::run_inspector_jobs`]).
#[derive(Clone, Debug)]
pub struct InspectorJob {
    /// WS client to reply to (silently dropped when it disconnected).
    pub client: u64,
    pub request_id: Value,
    pub kind: InspectorJobKind,
}

#[derive(Clone, Debug)]
pub enum InspectorJobKind {
    /// `cmd.execute { line }` — one console command line.
    Cmd { line: String },
    /// `frame.step { frames, capture }` — manual frames at dt = 1/60.
    Step {
        frames: u32,
        capture: Option<CaptureParams>,
    },
    /// `frame.resume { }` — back to the normal frame loop.
    Resume,
}

/// Owned by [`crate::Host`].
pub struct Inspector {
    extra_collections: Vec<proto::CollectionDescriptor>,
    active: Option<ActiveInspector>,
    /// Control jobs queued by read-only [`Inspector::poll`], drained by the
    /// host loop between frames (they need the whole `Host` mutable).
    jobs: VecDeque<InspectorJob>,
}

impl Inspector {
    pub fn new() -> Self {
        let mut extra_collections = Vec::new();
        extra_collections.push(proto::CollectionDescriptor {
            id: "facts".into(),
            label: "Facts".into(),
            group: proto::CollectionGroup::Runtime,
            modes: vec![proto::CollectionMode::List, proto::CollectionMode::Get],
            id_field: "index".into(),
            nested_in: None,
        });
        extra_collections.push(proto::CollectionDescriptor {
            id: "cvars".into(),
            label: "Cvars".into(),
            group: proto::CollectionGroup::Runtime,
            modes: vec![proto::CollectionMode::List],
            id_field: "name".into(),
            nested_in: None,
        });
        extra_collections.push(proto::CollectionDescriptor {
            id: "signals".into(),
            label: "Signals".into(),
            group: proto::CollectionGroup::Runtime,
            modes: vec![proto::CollectionMode::List],
            id_field: "id".into(),
            nested_in: None,
        });
        Self {
            extra_collections,
            active: None,
            jobs: VecDeque::new(),
        }
    }

    pub fn is_running(&self) -> bool {
        self.active.is_some()
    }

    /// Pop one queued control job (host loop). Drain to the end: a job may
    /// queue more (a step's `frame()` polls the inspector).
    pub fn take_job(&mut self) -> Option<InspectorJob> {
        self.jobs.pop_front()
    }

    /// Reply `result` to a control job's client; silently dropped when it
    /// disconnected.
    pub fn reply(&mut self, job: &InspectorJob, result: Value) {
        let Some(insp) = self.active.as_mut() else {
            return;
        };
        let Some(client) = insp.clients.get_mut(&job.client) else {
            return;
        };
        let _ = client.socket.send_text(&proto::ok(&job.request_id, result));
    }

    /// Reply a JSON-RPC error to a control job's client (e.g. `frame.step`
    /// with no client engine); silently dropped when it disconnected.
    pub fn reply_err(&mut self, job: &InspectorJob, code: i64, message: impl AsRef<str>) {
        let Some(insp) = self.active.as_mut() else {
            return;
        };
        let Some(client) = insp.clients.get_mut(&job.client) else {
            return;
        };
        let _ = client
            .socket
            .send_text(&proto::err(&job.request_id, code, message));
    }

    /// Any WS client connected? Drives the host loop's auto-resume: a tool
    /// that stepped and then vanished must not leave the game frozen.
    pub fn has_clients(&self) -> bool {
        self.active
            .as_ref()
            .is_some_and(|insp| !insp.clients.is_empty())
    }

    fn merged_collections(&self) -> Vec<proto::CollectionDescriptor> {
        let mut cols = proto::default_collections();
        for c in &self.extra_collections {
            if !cols.iter().any(|e| e.id == c.id) {
                cols.push(c.clone());
            }
        }
        cols
    }

    pub fn register_collection(&mut self, desc: proto::CollectionDescriptor) {
        let id = desc.id.clone();
        if let Some(slot) = self.extra_collections.iter_mut().find(|c| c.id == id) {
            *slot = desc.clone();
        } else {
            self.extra_collections.push(desc.clone());
        }
        if let Some(insp) = self.active.as_mut() {
            if let Some(slot) = insp.collections.iter_mut().find(|c| c.id == id) {
                *slot = desc;
            } else {
                insp.collections.push(desc);
            }
        }
    }

    /// Bind WS listener. No-op if `port == 0` or already started.
    pub fn start(&mut self, host: &str, port: u16) {
        if port == 0 || self.active.is_some() {
            return;
        }

        let host = host.trim().trim_matches('"').trim_matches('\'').trim();
        let host = if host.is_empty() { "127.0.0.1" } else { host };
        let addr = format!("{host}:{port}");
        let listener = match TcpListener::bind(&addr) {
            Ok(l) => {
                let _ = l.set_nonblocking(true);
                log::info!("[inspector] listening ws://{addr}");
                l
            }
            Err(e) => {
                log::error!("[inspector] bind {addr}: {e}");
                return;
            }
        };

        self.active = Some(ActiveInspector {
            listener,
            clients: HashMap::new(),
            next_client_id: 1,
            collections: self.merged_collections(),
            cliententities_delta: CollectionDelta::new(),
        });
    }

    pub fn stop(&mut self) {
        if self.active.is_some() {
            self.active = None;
            log::info!("[inspector] stopped");
        }
    }

    pub fn poll(&mut self, ctx: Option<InspectorRpcCtx<'_>>) {
        let Some(insp) = self.active.as_mut() else {
            return;
        };

        loop {
            match insp.listener.accept() {
                Ok((stream, addr)) => match WsConnection::accept(stream) {
                    Ok(ws) => {
                        log::info!("[inspector] client {addr}");
                        let id = insp.next_client_id;
                        insp.next_client_id += 1;
                        insp.clients.insert(
                            id,
                            ClientState {
                                socket: ws,
                                pending_entities_list: None,
                                pending_players_list: None,
                                pending_signals_list: None,
                                pending_entities_get: None,
                                pending_players_get: None,
                            },
                        );
                    }
                    Err(e) => log::warn!("[inspector] handshake {addr}: {e}"),
                },
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) => {
                    log::warn!("[inspector] accept: {e}");
                    break;
                }
            }
        }

        // Server snapshots come from the sim thread share (request-driven).
        let server_share = ctx.as_ref().map(|c| c.server);

        let mut disconnected = Vec::new();
        let mut responses: Vec<(u64, String)> = Vec::new();
        let mut budget = MAX_REQUESTS_PER_FRAME;

        for (&id, client) in insp.clients.iter_mut() {
            loop {
                if budget == 0 {
                    break;
                }
                match client.socket.read_incoming() {
                    Ok(WsIncoming::Text(text)) => {
                        budget -= 1;
                        match handle_message(
                            text.trim(),
                            ctx.as_ref(),
                            &insp.collections,
                            client,
                            &mut insp.cliententities_delta,
                            id,
                            &mut self.jobs,
                        ) {
                            Ok(msgs) => {
                                for m in msgs {
                                    responses.push((id, m));
                                }
                            }
                            Err(e) => log::warn!("[inspector] client {id}: {e}"),
                        }
                    }
                    Ok(WsIncoming::Ping(p)) => {
                        let _ = client.socket.send_pong(&p);
                    }
                    Ok(WsIncoming::Close) => {
                        disconnected.push(id);
                        break;
                    }
                    Ok(WsIncoming::WouldBlock) => break,
                    Err(e) => {
                        log::warn!("[inspector] read {id}: {e}");
                        disconnected.push(id);
                        break;
                    }
                }
            }
        }

        for (id, msg) in responses {
            if let Some(c) = insp.clients.get_mut(&id) {
                if c.socket.send_text(&msg).is_err() {
                    disconnected.push(id);
                }
            }
        }

        let Some(share) = server_share else {
            for id in disconnected {
                insp.clients.remove(&id);
            }
            return;
        };

        // Deliver deferred list replies (`serverentities` / `players` /
        // `signals`) once the sim thread published a snapshot newer than the
        // request (latest-wins, 2s cap). Note: two clients queueing list
        // requests in the same tick share one request slot per collection —
        // the later request wins (pre-existing latest-wins behavior).
        for (&id, client) in insp.clients.iter_mut() {
            if let Some(msg) = take_list_reply(
                &mut client.pending_entities_list,
                share.entities_list_reply(),
            ) {
                if client.socket.send_text(&msg).is_err() {
                    disconnected.push(id);
                }
            }
            if let Some(msg) =
                take_list_reply(&mut client.pending_players_list, share.players_list_reply())
            {
                if client.socket.send_text(&msg).is_err() {
                    disconnected.push(id);
                }
            }
            if let Some(msg) =
                take_list_reply(&mut client.pending_signals_list, share.signals_list_reply())
            {
                if client.socket.send_text(&msg).is_err() {
                    disconnected.push(id);
                }
            }
        }

        // Deferred `serverentities` detail replies (single in-flight request).
        for (&id, client) in insp.clients.iter_mut() {
            let Some(pending) = client.pending_entities_get.as_ref() else {
                continue;
            };
            let detail = share.poll_detail(pending.seq);
            match detail {
                Some(Value::Object(o)) if o.contains_key("_error") => {
                    let msg = o
                        .get("_error")
                        .and_then(|v| v.as_str())
                        .unwrap_or(pending.not_found_msg);
                    if client
                        .socket
                        .send_text(&proto::err(
                            &pending.request_id,
                            proto::ERR_ENTITY_NOT_FOUND,
                            msg,
                        ))
                        .is_err()
                    {
                        disconnected.push(id);
                    }
                    client.pending_entities_get = None;
                }
                Some(value) => {
                    if client
                        .socket
                        .send_text(&proto::ok(&pending.request_id, value))
                        .is_err()
                    {
                        disconnected.push(id);
                    }
                    client.pending_entities_get = None;
                }
                None if pending.since.elapsed() >= PENDING_GET_TIMEOUT => {
                    if client
                        .socket
                        .send_text(&proto::err(
                            &pending.request_id,
                            proto::ERR_INTERNAL,
                            "server world did not answer detail request",
                        ))
                        .is_err()
                    {
                        disconnected.push(id);
                    }
                    client.pending_entities_get = None;
                }
                None => {}
            }
        }

        // Deferred `players` get: find the slot in a fresh players snapshot.
        for (&id, client) in insp.clients.iter_mut() {
            let Some(pending) = client.pending_players_get.as_ref() else {
                continue;
            };
            let fresh = share.players_snapshot().map(|(g, _)| g > pending.wait_gen);
            let reply = match (fresh, share.players_snapshot()) {
                (Some(true), Some((_, value))) => {
                    let found = value
                        .get("players")
                        .and_then(|v| v.as_array())
                        .and_then(|arr| {
                            arr.iter().find(|v| {
                                v.get("index").and_then(|i| i.as_u64()) == Some(pending.index)
                            })
                        })
                        .cloned();
                    Some(match found {
                        Some(p) => proto::ok(&pending.request_id, p),
                        None => proto::err(
                            &pending.request_id,
                            proto::ERR_ENTITY_NOT_FOUND,
                            "player not found",
                        ),
                    })
                }
                _ if pending.since.elapsed() >= PENDING_GET_TIMEOUT => Some(proto::err(
                    &pending.request_id,
                    proto::ERR_INTERNAL,
                    "server world did not answer players request",
                )),
                _ => None,
            };
            if let Some(msg) = reply {
                if client.socket.send_text(&msg).is_err() {
                    disconnected.push(id);
                }
                client.pending_players_get = None;
            }
        }

        for id in disconnected {
            insp.clients.remove(&id);
        }
    }
}

/// Resolve one deferred `{col}.list` reply: `Some(message)` when the sim
/// thread published a snapshot newer than the queued request (or the 2s cap
/// expired), with the pending slot consumed; `None` while still waiting.
fn take_list_reply(
    pending: &mut Option<PendingList>,
    reply: Option<(u64, Arc<Value>)>,
) -> Option<String> {
    let p = pending.as_ref()?;
    let fresh = reply.as_ref().is_some_and(|(gen, _)| *gen > p.wait_gen);
    let msg = match (fresh, reply) {
        (true, Some((_, value))) => proto::ok(&p.request_id, (*value).clone()),
        (false, _) if p.since.elapsed() >= PENDING_GET_TIMEOUT => {
            proto::err(&p.request_id, proto::ERR_INTERNAL, p.timeout_what)
        }
        _ => return None,
    };
    *pending = None;
    Some(msg)
}

/// `serverentities.*` / `players.*` / `signals.*` — deferred through
/// [`ServerInspectShare`] (the server world and the signal bus live on the
/// sim thread). Reply JSON shapes unchanged.
fn server_collection_rpc(
    col_id: &str,
    action: &str,
    id: &Value,
    params: &Value,
    share: &ServerInspectShare,
    client: &mut ClientState,
) -> Result<Vec<String>, String> {
    match action {
        "list" => {
            let since = params.get("since").and_then(Value::as_u64).unwrap_or(0);
            if col_id == "serverentities" {
                share.request_entities(since);
                client.pending_entities_list = Some(PendingList {
                    request_id: id.clone(),
                    wait_gen: share.gen_now(),
                    since: Instant::now(),
                    timeout_what: "server world did not answer entities list",
                });
            } else if col_id == "players" {
                share.request_players(since);
                client.pending_players_list = Some(PendingList {
                    request_id: id.clone(),
                    wait_gen: share.gen_now(),
                    since: Instant::now(),
                    timeout_what: "server world did not answer players list",
                });
            } else {
                // "signals" — full snapshots only, `since` ignored (counters
                // are cumulative; see [`ServerInspectShare::request_signals`]).
                share.request_signals();
                client.pending_signals_list = Some(PendingList {
                    request_id: id.clone(),
                    wait_gen: share.gen_now(),
                    since: Instant::now(),
                    timeout_what: "server world did not answer signals list",
                });
            }
            // Reply is sent from a later poll once the sim thread publishes.
            Ok(Vec::new())
        }
        "get" => {
            let Some(index) = params.get("index").and_then(|v| v.as_u64()) else {
                return Ok(vec![proto::err(
                    id,
                    proto::ERR_INVALID_PARAMS,
                    "missing index",
                )]);
            };
            if col_id == "serverentities" {
                // Ask for a fresh rows snapshot first so repeated gets stay
                // current; the detail itself is a single in-flight request.
                share.request_entities(0);
                let seq = share.request_detail(index);
                client.pending_entities_get = Some(PendingGet {
                    request_id: id.clone(),
                    seq,
                    since: Instant::now(),
                    not_found_msg: "entity not found",
                });
            } else if col_id == "players" {
                share.request_players(0);
                client.pending_players_get = Some(PendingPlayersGet {
                    request_id: id.clone(),
                    index,
                    wait_gen: share.gen_now(),
                    since: Instant::now(),
                });
            } else {
                // List-only collection (e.g. `signals`): no per-row get.
                return Ok(vec![proto::err(
                    id,
                    proto::ERR_METHOD_NOT_FOUND,
                    format!("unknown method: {col_id}.get"),
                )]);
            }
            Ok(Vec::new())
        }
        _ => Ok(vec![proto::err(
            id,
            proto::ERR_METHOD_NOT_FOUND,
            format!("unknown method: {col_id}.{action}"),
        )]),
    }
}

fn handle_message(
    line: &str,
    ctx: Option<&InspectorRpcCtx<'_>>,
    collections: &[proto::CollectionDescriptor],
    client: &mut ClientState,
    client_delta: &mut CollectionDelta,
    client_id: u64,
    jobs: &mut VecDeque<InspectorJob>,
) -> Result<Vec<String>, String> {
    if line.is_empty() {
        return Ok(Vec::new());
    }
    let msg: Value = serde_json::from_str(line).map_err(|e| format!("json: {e}"))?;
    let method = msg
        .get("method")
        .and_then(|v| v.as_str())
        .ok_or("missing method")?;
    let id = msg.get("id").cloned();
    let params = msg.get("params").cloned().unwrap_or(json!({}));

    if let Some(resp) = proto::handle_session_rpc(
        method,
        id.as_ref(),
        &params,
        "deerpunk",
        env!("CARGO_PKG_VERSION"),
        collections,
    ) {
        return Ok(vec![resp]);
    }

    if method == proto::RPC_INITIALIZED {
        return Ok(Vec::new());
    }

    let Some(id) = id else {
        return Ok(Vec::new());
    };

    // Control methods carry no `<collection>.` prefix: they need the whole
    // `Host` mutable, so (except `log.tail`, answered from the log ring)
    // they are queued as jobs for the host loop between frames.
    match method {
        "cmd.execute" => {
            return match parse_cmd_params(&params) {
                Ok(line) => {
                    jobs.push_back(InspectorJob {
                        client: client_id,
                        request_id: id,
                        kind: InspectorJobKind::Cmd { line },
                    });
                    Ok(Vec::new())
                }
                Err(msg) => Ok(vec![proto::err(&id, proto::ERR_INVALID_PARAMS, msg)]),
            };
        }
        "frame.step" => {
            return match parse_step_params(&params) {
                Ok((frames, capture)) => {
                    jobs.push_back(InspectorJob {
                        client: client_id,
                        request_id: id,
                        kind: InspectorJobKind::Step { frames, capture },
                    });
                    Ok(Vec::new())
                }
                Err(msg) => Ok(vec![proto::err(&id, proto::ERR_INVALID_PARAMS, msg)]),
            };
        }
        "frame.resume" => {
            jobs.push_back(InspectorJob {
                client: client_id,
                request_id: id,
                kind: InspectorJobKind::Resume,
            });
            return Ok(Vec::new());
        }
        "log.tail" => {
            return match parse_log_tail_params(&params) {
                Ok((since, max_lines)) => {
                    Ok(vec![proto::ok(&id, log_tail_value(since, max_lines))])
                }
                Err(msg) => Ok(vec![proto::err(&id, proto::ERR_INVALID_PARAMS, msg)]),
            };
        }
        _ => {}
    }

    let Some((col_id, action)) = method.rsplit_once('.') else {
        return Ok(vec![proto::err(
            &id,
            proto::ERR_METHOD_NOT_FOUND,
            format!("unknown method: {method}"),
        )]);
    };

    // `cliententities` reads the client world through the RPC ctx, so it also
    // works at the main menu (world off). Server-world collections defer
    // through the share (sim thread); they need a ctx to carry the share.
    if col_id == "cliententities" {
        return client_entities_rpc(action, &id, &params, ctx, client_delta);
    }
    if col_id == "serverentities" || col_id == "players" || col_id == "signals" {
        let Some(ctx) = ctx else {
            return Ok(vec![proto::err(
                &id,
                proto::ERR_INTERNAL,
                "world not running (load a map first)",
            )]);
        };
        return server_collection_rpc(col_id, action, &id, &params, ctx.server, client);
    }

    // World-independent RPCs work at the main menu; world-dependent ones
    // reply with an error until a map is loaded.
    let Some(ctx) = ctx else {
        return Ok(vec![proto::err(
            &id,
            proto::ERR_INTERNAL,
            "world not running (load a map first)",
        )]);
    };

    let known = collections.iter().any(|c| c.id == col_id);
    if known {
        return match action {
            // Main-thread collections (prefabs/assets/systems/audio_events/
            // methoddb) have no delta history: `since` is ignored and every
            // list is a full snapshot. Entity collections carry revisions
            // (see `CollectionDelta`).
            "list" => Ok(vec![proto::ok(&id, collection_list(col_id, ctx))]),
            "get" => Ok(vec![collection_get(col_id, &id, &params, ctx)]),
            _ => Ok(vec![proto::err(
                &id,
                proto::ERR_METHOD_NOT_FOUND,
                format!("unknown method: {method}"),
            )]),
        };
    }

    Ok(vec![proto::err(
        &id,
        proto::ERR_METHOD_NOT_FOUND,
        format!("unknown method: {method}"),
    )])
}

/// `cmd.execute { line }` — the console command line (string, required).
fn parse_cmd_params(params: &Value) -> Result<String, String> {
    match params.get("line") {
        Some(Value::String(line)) => Ok(line.clone()),
        Some(_) => Err("field 'line' must be a string".into()),
        None => Err("missing field 'line'".into()),
    }
}

/// `frame.step` params: `frames` (default 1, clamped to 0..=600) and, when
/// `capture` is set, the capture request (`ui` default true, `inline`
/// default true, `max_width` default 0 = native size).
fn parse_step_params(params: &Value) -> Result<(u32, Option<CaptureParams>), String> {
    let frames = match params.get("frames") {
        None | Some(Value::Null) => 1,
        Some(v) => match v.as_u64() {
            Some(n) => n.clamp(0, MAX_STEP_FRAMES) as u32,
            None => return Err("field 'frames' must be an integer".into()),
        },
    };
    let capture = match params.get("capture") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(on)) => *on,
        Some(_) => return Err("field 'capture' must be a boolean".into()),
    };
    if !capture {
        return Ok((frames, None));
    }
    let name = match params.get("name") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err("field 'name' must be a string".into()),
    };
    let ui = match params.get("ui") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(on)) => *on,
        Some(_) => return Err("field 'ui' must be a boolean".into()),
    };
    let inline = match params.get("inline") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(on)) => *on,
        Some(_) => return Err("field 'inline' must be a boolean".into()),
    };
    let max_width = match params.get("max_width") {
        None | Some(Value::Null) => 0,
        Some(v) => match v.as_u64() {
            Some(n) => n.min(u32::MAX as u64) as u32,
            None => return Err("field 'max_width' must be an integer".into()),
        },
    };
    Ok((
        frames,
        Some(CaptureParams {
            name,
            ui,
            inline,
            max_width,
        }),
    ))
}

/// Upper bound on one `frame.step` request (per the protocol contract).
const MAX_STEP_FRAMES: u64 = 600;

/// `log.tail` params: `since` mark (default 0) and `max_lines` (default 128,
/// clamped to 512 — the log ring's capacity).
fn parse_log_tail_params(params: &Value) -> Result<(u64, usize), String> {
    let since = match params.get("since") {
        None | Some(Value::Null) => 0,
        Some(v) => v.as_u64().ok_or("field 'since' must be an integer")?,
    };
    let max_lines = match params.get("max_lines") {
        None | Some(Value::Null) => 128,
        Some(v) => match v.as_u64() {
            Some(n) => n.min(MAX_TAIL_LINES as u64) as usize,
            None => return Err("field 'max_lines' must be an integer".into()),
        },
    };
    Ok((since, max_lines))
}

/// The log ring keeps the last 512 lines ([`deerpunk_engine_common::logger::LOG_RING_CAP`]).
const MAX_TAIL_LINES: usize = 512;

/// `log.tail` reply: the newest `max_lines` log lines pushed after `since`,
/// plus the ring mark to hand back as `since` next time.
fn log_tail_value(since: u64, max_lines: usize) -> Value {
    let mut lines: VecDeque<String> = VecDeque::new();
    let mark = deerpunk_engine_common::logger::lines_since(since, |raw| {
        if max_lines == 0 {
            return;
        }
        if lines.len() == max_lines {
            lines.pop_front();
        }
        lines.push_back(String::from_utf8_lossy(raw).into_owned());
    });
    json!({ "lines": lines.into_iter().collect::<Vec<_>>(), "mark": mark })
}

fn audio_events(ctx: &InspectorRpcCtx<'_>) -> Vec<AudioEventSnap> {
    #[cfg(feature = "client")]
    {
        return ctx
            .client_engine
            .map(|client| {
                client
                    .audio_list_events()
                    .into_iter()
                    .map(|e| AudioEventSnap {
                        path: e.path,
                        bank: e.bank,
                        is_3d: e.is_3d,
                        oneshot: e.oneshot,
                        params: e.params,
                    })
                    .collect()
            })
            .unwrap_or_default();
    }
    #[cfg(not(feature = "client"))]
    {
        let _ = ctx;
        Vec::new()
    }
}

/// Entity rows as JSON (same shape the server-side list reply uses).
fn rows_value(rows: &[ClientEntityRow]) -> Vec<Value> {
    rows.iter()
        .map(|e| {
            let mut row = json!({
                "index": e.id,
                "name": e.name,
                "parent": e.parent.map(|p| json!(p)).unwrap_or(Value::Null),
                "rev": e.rev,
            });
            let obj = row.as_object_mut().expect("entity row object");
            if let Some(prefab_id) = e.prefab_id {
                obj.insert("prefabId".into(), json!(prefab_id));
            }
            if let Some(position) = e.position {
                obj.insert("position".into(), json!(position));
            }
            row
        })
        .collect::<Vec<Value>>()
}

/// `cliententities.list` / `cliententities.get`, served synchronously from
/// the client world in the RPC ctx (single host — no deferred hop anymore).
/// JSON reply shapes are unchanged.
fn client_entities_rpc(
    action: &str,
    id: &Value,
    params: &Value,
    ctx: Option<&InspectorRpcCtx<'_>>,
    delta: &mut CollectionDelta,
) -> Result<Vec<String>, String> {
    #[cfg(feature = "client")]
    {
        let client = ctx.and_then(|c| c.client_engine);
        match action {
            "list" => {
                let Some(client) = client else {
                    // No client world (client features disabled): immediate
                    // empty list, same shape as before.
                    return Ok(vec![proto::ok(
                        id,
                        json!({ "time": 0.0, "count": 0, "entities": [] }),
                    )]);
                };
                let world = &client.world;
                let rows: Vec<ClientEntityRow> = world
                    .inspect_entities()
                    .into_iter()
                    .map(|e| ClientEntityRow {
                        id: e.id,
                        parent: world.get_parent(e.id),
                        rev: world.entity_rev(e.id),
                        prefab_id: entity_prefab_id(world, e.id),
                        position: entity_position(world, e.id),
                        name: entity_display_name(world, e.id, &e.name),
                    })
                    .collect();
                let entities = rows_value(&rows);
                let time = ctx.map(|c| c.time_secs).unwrap_or(0.0);
                let fresh = json!({
                    "time": time,
                    "count": entities.len(),
                    "entities": entities,
                });
                let _revision = delta.publish(&fresh, "entities");
                let since = params.get("since").and_then(Value::as_u64).unwrap_or(0);
                let reply = match delta.list_reply(since, &fresh, "entities") {
                    ListReply::Full(v) | ListReply::Unchanged(v) | ListReply::Delta(v) => v,
                };
                Ok(vec![proto::ok(id, reply)])
            }
            "get" => {
                let Some(client) = client else {
                    return Ok(vec![proto::err(
                        id,
                        proto::ERR_INTERNAL,
                        "no client world (client features disabled)",
                    )]);
                };
                let Some(index) = params.get("index").and_then(|v| v.as_u64()) else {
                    return Ok(vec![proto::err(
                        id,
                        proto::ERR_INVALID_PARAMS,
                        "missing index",
                    )]);
                };
                // Fetch the single entity by id instead of scanning the world.
                let world = &client.world;
                let Some(ent) = world.inspect_entity(index) else {
                    return Ok(vec![proto::err(
                        id,
                        proto::ERR_ENTITY_NOT_FOUND,
                        "entity not found",
                    )]);
                };
                // Every component on the entity; unregistered ones surface as
                // `_unregistered` (same shape as the server detail).
                let components: Vec<Value> = world
                    .inspect_entity_all_components(ent.id)
                    .iter()
                    .map(|slug| {
                        serde_json::to_value(component_snapshot(world, ent.id, slug))
                            .unwrap_or(Value::Null)
                    })
                    .collect();
                Ok(vec![proto::ok(
                    id,
                    json!({
                        "index": ent.id,
                        "name": ent.name,
                        "rev": world.entity_rev(ent.id),
                        "components": components,
                    }),
                )])
            }
            _ => Ok(vec![proto::err(
                id,
                proto::ERR_METHOD_NOT_FOUND,
                format!("unknown method: cliententities.{action}"),
            )]),
        }
    }
    #[cfg(not(feature = "client"))]
    {
        let _ = (params, ctx, delta);
        match action {
            // No client world without client features: immediate empty list.
            "list" => Ok(vec![proto::ok(
                id,
                json!({ "time": 0.0, "count": 0, "entities": [] }),
            )]),
            "get" => Ok(vec![proto::err(
                id,
                proto::ERR_INTERNAL,
                "no client world (client features disabled)",
            )]),
            _ => Ok(vec![proto::err(
                id,
                proto::ERR_METHOD_NOT_FOUND,
                format!("unknown method: cliententities.{action}"),
            )]),
        }
    }
}

fn collection_list(col_id: &str, ctx: &InspectorRpcCtx<'_>) -> Value {
    let time = ctx.time_secs;
    match col_id {
        "prefabs" => {
            let classnames = deerpunk_engine_common::scene::PrefabManager::list_disk_classnames(
                &ctx.resources.base_dir(),
            );
            let mut seen: HashMap<u32, String> = HashMap::new();
            let mut items: Vec<Value> = Vec::new();
            for classname in classnames {
                let id = deerpunk_engine_common::components::prefab_id_for(&classname).id;
                if let Some(prev) = seen.get(&id) {
                    log::warn!(
                        "[inspector] prefab id collision: '{classname}' and '{prev}' share id {id}"
                    );
                }
                seen.insert(id, classname.clone());
                items.push(json!({ "id": id, "classname": classname }));
            }
            items.sort_by_key(|v| v.get("id").and_then(Value::as_u64).unwrap_or(0));
            json!({
                "time": time,
                "count": items.len(),
                "items": items,
            })
        }
        "assets" => {
            let assets: Vec<Value> = ctx
                .resources
                .list_assets()
                .into_iter()
                .map(|a| {
                    json!({
                        "index": a.id.0,
                        "name": a.uri,
                        "type": a.type_name,
                        "size": a.size,
                        "aliases": a.aliases,
                        "loaded": a.loaded,
                    })
                })
                .collect();
            json!({
                "time": time,
                "count": assets.len(),
                "assets": assets,
            })
        }
        "systems" => {
            let snap = system_profiler::snapshot_for_inspector();
            if snap.get("time").is_none() {
                let mut o = snap.as_object().cloned().unwrap_or_default();
                o.insert("time".into(), json!(time));
                Value::Object(o)
            } else {
                snap
            }
        }
        "facts" => facts::facts_collection(ctx),
        "cvars" => {
            // All cvars, values verbatim strings, already sorted by name.
            let items: Vec<Value> = ctx
                .cvar
                .dump()
                .into_iter()
                .map(|(name, value)| json!({ "name": name, "value": value }))
                .collect();
            json!({
                "time": time,
                "count": items.len(),
                "items": items,
            })
        }
        "audio_events" => {
            let events_raw = audio_events(ctx);
            let events: Vec<Value> = events_raw
                .iter()
                .enumerate()
                .map(|(i, e)| {
                    json!({
                        "index": i,
                        "name": e.path,
                        "bank": e.bank,
                        "is_3d": e.is_3d,
                        "oneshot": e.oneshot,
                        "params": e.params,
                    })
                })
                .collect();
            json!({
                "time": time,
                "count": events.len(),
                "events": events,
            })
        }
        "methoddb" => {
            let methods: Vec<Value> = crate::engine_api::engine_api::MethodDB::inventory_entries()
                .into_iter()
                .enumerate()
                .map(|(i, m)| {
                    json!({
                        "index": i,
                        "name": m.name,
                        "flags": m.flags,
                    })
                })
                .collect();
            json!({
                "time": time,
                "count": methods.len(),
                "methods": methods,
            })
        }
        _ => json!({
            "time": time,
            "count": 0,
            "items": [],
        }),
    }
}

pub(crate) fn component_snapshot(
    world: &World,
    entity: u64,
    slug: &str,
) -> proto::ComponentSnapshot {
    if let Some((schema, data)) = world.inspect_component_fields(entity, slug) {
        let schema = if schema.is_null() { None } else { Some(schema) };
        return proto::component_data(slug, schema, data);
    }
    // No registered inspect dump: still surface the component on the entity.
    proto::ComponentSnapshot::Data {
        slug: slug.to_string(),
        schema: None,
        data: json!({ "_unregistered": true }),
    }
}

fn collection_get(col_id: &str, id: &Value, params: &Value, ctx: &InspectorRpcCtx<'_>) -> String {
    let index = match params.get("index").and_then(|v| v.as_u64()) {
        Some(i) => i,
        None => {
            return proto::err(id, proto::ERR_INVALID_PARAMS, "missing index");
        }
    };
    match col_id {
        "audio_events" => {
            let events_raw = audio_events(ctx);
            let Some(e) = events_raw.get(index as usize) else {
                return proto::err(id, proto::ERR_ENTITY_NOT_FOUND, "audio event not found");
            };
            proto::ok(
                id,
                json!({
                    "index": index,
                    "name": e.path,
                    "bank": e.bank,
                    "is_3d": e.is_3d,
                    "oneshot": e.oneshot,
                    "params": e.params,
                }),
            )
        }
        "assets" => {
            let Some(a) = ctx
                .resources
                .list_assets()
                .into_iter()
                .find(|e| e.id.0 == index)
            else {
                return proto::err(id, proto::ERR_ENTITY_NOT_FOUND, "asset not found");
            };
            proto::ok(
                id,
                json!({
                    "index": a.id.0,
                    "name": a.uri,
                    "type": a.type_name,
                    "size": a.size,
                    "aliases": a.aliases,
                    "loaded": a.loaded,
                }),
            )
        }
        "facts" => match facts::facts_get(ctx, index) {
            Some(value) => proto::ok(id, value),
            None => proto::err(id, proto::ERR_ENTITY_NOT_FOUND, "fact entity not found"),
        },
        "methoddb" => {
            let entries = crate::engine_api::engine_api::MethodDB::inventory_entries();
            let Some(m) = entries.get(index as usize) else {
                return proto::err(id, proto::ERR_ENTITY_NOT_FOUND, "method not found");
            };
            proto::ok(
                id,
                json!({
                    "index": index,
                    "name": m.name,
                    "flags": m.flags,
                }),
            )
        }
        _ => proto::err(
            id,
            proto::ERR_METHOD_NOT_FOUND,
            format!("unknown collection: {col_id}"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmd_execute_requires_a_string_line() {
        assert_eq!(
            parse_cmd_params(&json!({ "line": "r_speeds 3" })),
            Ok("r_speeds 3".to_string())
        );
        assert_eq!(
            parse_cmd_params(&json!({})).unwrap_err(),
            "missing field 'line'"
        );
        let err = parse_cmd_params(&json!({ "line": 3 })).unwrap_err();
        assert!(err.contains("'line'"), "error must name the field: {err}");
    }

    #[test]
    fn step_defaults_to_one_frame_without_capture() {
        let (frames, capture) = parse_step_params(&json!({})).unwrap();
        assert_eq!(frames, 1);
        assert!(capture.is_none());
    }

    #[test]
    fn step_clamps_frames_and_names_wrong_types() {
        let (frames, _) = parse_step_params(&json!({ "frames": 100_000 })).unwrap();
        assert_eq!(frames, 600);
        let (frames, _) = parse_step_params(&json!({ "frames": 0 })).unwrap();
        assert_eq!(frames, 0);
        let err = parse_step_params(&json!({ "frames": "three" })).unwrap_err();
        assert!(err.contains("'frames'"), "error must name the field: {err}");
        let err = parse_step_params(&json!({ "capture": "yes" })).unwrap_err();
        assert!(
            err.contains("'capture'"),
            "error must name the field: {err}"
        );
    }

    #[test]
    fn step_capture_defaults_ui_and_inline_on() {
        let (_, capture) = parse_step_params(&json!({ "capture": true })).unwrap();
        let cap = capture.expect("capture requested");
        assert!(cap.ui);
        assert!(cap.inline);
        assert_eq!(cap.max_width, 0);
        assert_eq!(cap.name, None);

        let (_, capture) = parse_step_params(&json!({
            "capture": true,
            "name": "shot",
            "ui": false,
            "inline": false,
            "max_width": 640,
        }))
        .unwrap();
        let cap = capture.expect("capture requested");
        assert!(!cap.ui);
        assert!(!cap.inline);
        assert_eq!(cap.max_width, 640);
        assert_eq!(cap.name.as_deref(), Some("shot"));
    }

    #[test]
    fn log_tail_defaults_and_clamps() {
        let (since, max_lines) = parse_log_tail_params(&json!({})).unwrap();
        assert_eq!((since, max_lines), (0, 128));
        let (since, _) = parse_log_tail_params(&json!({ "since": 42 })).unwrap();
        assert_eq!(since, 42);
        let (_, max_lines) = parse_log_tail_params(&json!({ "max_lines": 10_000 })).unwrap();
        assert_eq!(max_lines, 512);
        let err = parse_log_tail_params(&json!({ "since": -1 })).unwrap_err();
        assert!(err.contains("'since'"), "error must name the field: {err}");
        let err = parse_log_tail_params(&json!({ "max_lines": true })).unwrap_err();
        assert!(
            err.contains("'max_lines'"),
            "error must name the field: {err}"
        );
    }

    #[test]
    fn log_tail_keeps_only_the_newest_lines() {
        deerpunk_engine_common::logger::push_line_bytes(b"tail-old");
        let mark = deerpunk_engine_common::logger::mark();
        for i in 0..5 {
            deerpunk_engine_common::logger::push_line_bytes(format!("tail-{i}").as_bytes());
        }
        let value = log_tail_value(mark, 3);
        let lines = value.get("lines").and_then(Value::as_array).unwrap();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], json!("tail-2"));
        assert_eq!(lines[2], json!("tail-4"));
        assert_eq!(value.get("mark").and_then(Value::as_u64), Some(mark + 5));

        // `max_lines: 0` means no lines, but the mark still advances.
        let value = log_tail_value(mark, 0);
        assert_eq!(
            value.get("lines").and_then(Value::as_array).map(Vec::len),
            Some(0)
        );
        assert_eq!(value.get("mark").and_then(Value::as_u64), Some(mark + 5));
    }
}
