//! deerpunk showcase server — an honest empty map.
//!
//! The host drives the whole listen-server flow (see `engine-host`):
//! `start_listen_map` → this gamelib's `server_start_map` (sim thread) →
//! `server_activated` → host connects the local client → `finish_client_join`
//! → `server_player_connected` → join init bundle (prefab defs + snapshot +
//! `SVC::InitDone`) → client play phase. The gamelib spawns a predicted player
//! pawn plus the two replication test balls (red `Copy`, blue `InterpolatedCopy`).

#[path = "../../maze.rs"]
mod maze;

use deerpunk_engine_common::components::TransformComponent;
use deerpunk_engine_sdk::{install_engine, install_gamelib_logger, try_engine, EngineApi};
use glam::Vec3;

/// Server-only component on a copy entity: the pawn whose pose it mirrors.
/// Registered server-side only, so it is never replicated to clients.
#[derive(Clone, Copy)]
#[repr(C)]
struct PlayerCopy {
    player: u64,
}

/// Server-only component on the pawn: its player slot.
#[derive(Clone, Copy)]
#[repr(C)]
struct PlayerSlot {
    slot: u32,
}

/// Spawn one entity of `name` at `pos`, returning its id (0 on failure).
fn spawn_at(api: &EngineApi, id: u64, name: &str, pos: [f32; 3]) -> u64 {
    match api.world.spawn_prefab(name) {
        Ok(entity) => {
            set_position(api, entity, id, pos);
            entity
        }
        Err(e) => {
            log::error!("[showcase-sv] spawn {name}: {e}");
            0
        }
    }
}

/// Idempotent registration of the engine transform in the server world.
fn transform_id(api: &EngineApi) -> Option<u64> {
    api.world
        .register_component(
            "TransformComponent",
            std::mem::size_of::<TransformComponent>(),
            std::mem::align_of::<TransformComponent>(),
        )
        .ok()
}

/// Idempotent registration of the server-only pawn slot component.
fn player_slot_id(api: &EngineApi) -> Option<u64> {
    api.world
        .register_component(
            "PlayerSlot",
            std::mem::size_of::<PlayerSlot>(),
            std::mem::align_of::<PlayerSlot>(),
        )
        .ok()
}

/// Idempotent registration of the server-only copy component.
fn player_copy_id(api: &EngineApi) -> Option<u64> {
    api.world
        .register_component(
            "PlayerCopy",
            std::mem::size_of::<PlayerCopy>(),
            std::mem::align_of::<PlayerCopy>(),
        )
        .ok()
}

/// Write `position` into an entity's transform.
fn set_position(api: &EngineApi, entity: u64, id: u64, position: [f32; 3]) {
    if let Some(mut t) = api.world.get::<TransformComponent>(entity, id) {
        t.position = Vec3::from_array(position);
        api.world.set(entity, id, t);
    }
}

/// Empty map start: drop everything, then flip the server on. The enable →
/// `server_activated` order mirrors the ohmyblock server (`gamelib_start_map`):
/// activation is what makes the host connect the local client in-process.
fn start_empty_map(api: &EngineApi) {
    api.net.set_server_enabled(false);
    api.world.clear();
    api.net.set_server_enabled(true);
    api.net.server_activated();
    log::info!("[showcase-sv] maze map live");
}

#[no_mangle]
pub extern "C" fn server_init(data: deerpunk_engine_ffi::ServerInitData) {
    let api = install_engine(data.ctx, data.resolver);
    let _ = install_gamelib_logger(api);
    log::info!("[showcase-sv] init OK");
}

/// Called on the server simulation thread (`StartMap` from the main thread).
#[no_mangle]
pub extern "C" fn server_start_map(_world_ptr: *const u8, _world_len: usize, _seed: i64) {
    match try_engine() {
        Some(api) => start_empty_map(api),
        None => log::info!("[showcase-sv] server_start_map: no engine api"),
    }
}

/// Engine join-init phases (0 = after prefab defs, 1 = after snapshot).
/// The engine itself sends the join bundle and `SVC::InitDone`; an empty map
/// has no extra game state to hand the client, so this stays empty.
#[no_mangle]
pub extern "C" fn server_join_init(_slot: u32, _phase: u32) {}

/// Spawn the player's three replicated entities — green predicted pawn
/// (native prediction via `set_player_entity`), blue `InterpolatedCopy`
/// (native snapshot interp) and red `Copy` (direct snap) — all at `START`.
/// Transactional: if any spawn fails, everything is destroyed again and the
/// slot stays unbound.
#[no_mangle]
pub extern "C" fn server_player_connected(slot: u32) {
    let Some(api) = try_engine() else { return };
    if !api.net.server_enabled() {
        return;
    }
    // Register before spawning so despawn queries never miss a component.
    let (Some(id), Some(slot_comp), Some(copy_comp)) =
        (transform_id(api), player_slot_id(api), player_copy_id(api))
    else {
        return;
    };
    let entities = [
        spawn_at(api, id, "Player", maze::START),
        spawn_at(api, id, "InterpolatedCopy", maze::START),
        spawn_at(api, id, "Copy", maze::START),
    ];
    if entities.contains(&0) {
        log::error!("[showcase-sv] slot {slot}: partial spawn, rolling back");
        for entity in entities {
            if entity != 0 {
                api.world.destroy(entity);
            }
        }
        return;
    }
    api.world.set(entities[0], slot_comp, PlayerSlot { slot });
    api.world.set(
        entities[1],
        copy_comp,
        PlayerCopy {
            player: entities[0],
        },
    );
    api.world.set(
        entities[2],
        copy_comp,
        PlayerCopy {
            player: entities[0],
        },
    );
    api.net.set_player_entity(slot, entities[0]);
    log::info!("[showcase-sv] slot {slot} spawned {entities:?}");
}

#[no_mangle]
pub extern "C" fn server_player_disconnected(slot: u32) {
    let Some(api) = try_engine() else { return };
    let (Some(id), Some(slot_comp), Some(copy_comp)) =
        (transform_id(api), player_slot_id(api), player_copy_id(api))
    else {
        return;
    };
    // Find this slot's pawn and despawn it plus its copies.
    for entity in api.world.query(&[id, slot_comp], &[]) {
        let Some(s) = api.world.get::<PlayerSlot>(entity, slot_comp) else {
            continue;
        };
        if s.slot != slot {
            continue;
        }
        api.net.set_player_entity(slot, 0);
        for copy in api.world.query(&[copy_comp], &[]) {
            let Some(c) = api.world.get::<PlayerCopy>(copy, copy_comp) else {
                continue;
            };
            if c.player == entity {
                api.world.destroy(copy);
            }
        }
        api.world.destroy(entity);
        log::info!("[showcase-sv] slot {slot} despawned");
        return;
    }
}

/// Authoritative movement: every server tick drains each pawn's pending timed
/// usercmds oldest first (`pop_usercmd`), advancing through the shared
/// `maze::advance_cmd` with each cmd's own axes and duration — the exact
/// values the client predicted with. An empty queue (or sim-time budget
/// stop) leaves the pawn as-is. Then every copy is set to its player's pose.
#[no_mangle]
pub extern "C" fn server_frame(_delta_time: f32) {
    let Some(api) = try_engine() else { return };
    if !api.net.server_enabled() {
        return;
    }
    let (Some(id), Some(slot_comp), Some(copy_comp)) =
        (transform_id(api), player_slot_id(api), player_copy_id(api))
    else {
        return;
    };
    // Move pawns first, then copy poses in one pass over all copies.
    for entity in api.world.query(&[id, slot_comp], &[]) {
        let Some(s) = api.world.get::<PlayerSlot>(entity, slot_comp) else {
            continue;
        };
        let Some(t) = api.world.get::<TransformComponent>(entity, id) else {
            continue;
        };
        let mut pos = t.position.to_array();
        loop {
            match api.net.pop_usercmd(s.slot) {
                Ok(Some(cmd)) => {
                    pos = maze::advance_cmd(pos, &cmd);
                }
                Ok(None) => break,
                Err(e) => {
                    log::warn!("[showcase-sv] pop_usercmd slot {}: {e}", s.slot);
                    break;
                }
            }
        }
        set_position(api, entity, id, pos);
    }
    for entity in api.world.query(&[id, copy_comp], &[]) {
        let Some(c) = api.world.get::<PlayerCopy>(entity, copy_comp) else {
            continue;
        };
        if let Some(t) = api.world.get::<TransformComponent>(c.player, id) {
            set_position(api, entity, id, t.position.to_array());
        }
    }
}

#[no_mangle]
pub extern "C" fn server_shutdown() {
    if let Some(api) = try_engine() {
        api.net.set_server_enabled(false);
        api.world.clear();
    }
    log::info!("[showcase-sv] shutdown");
}
