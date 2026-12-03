//! Wire protocol for `deerpunk-inspector` (JSON-RPC 2.0 over WebSocket).
//!
//! Component fields: JSON Schema + instance data via `component_register` (schema/dump as CBOR).
//!
//! # Control methods
//!
//! Besides the read-only collections, the host executes control requests on
//! its main thread between frames and replies when the work is done (the
//! `capabilities` of `inspector.initialize` list them):
//!
//! - `cmd.execute { line }` → `{ line, output: [string] }`: run one console
//!   command line; `output` holds the log lines appended while it ran.
//! - `frame.step { frames?: u32 = 1 (0..=600), capture?: bool = false,
//!   ui?: bool = true, name?: string, inline?: bool = true,
//!   max_width?: u32 = 0 }` → `{ frames, paused: true, capture }`: advance
//!   `frames` frames at dt = 1/60, rendered offscreen — the swapchain is
//!   neither acquired nor presented, so stepping works with the window
//!   hidden, minimized or behind a locked screen. The loop stays paused
//!   (no frames of its own) until `frame.resume`. `capture` is `null` or
//!   `{ width, height, path, png? }` (`png`: base64, present when `inline`;
//!   `max_width` downscales, 0 keeps the native size); with `ui` the frame
//!   includes the menu and HUD, without it the scene alone.
//! - `frame.resume { }` → `{ paused: false }`: back to the normal frame loop.
//! - `log.tail { since?: u64 = 0, max_lines?: u32 = 128 (≤ 512) }` →
//!   `{ lines: [string], mark }`: the newest log lines after `since`
//!   (a previous `mark`); the engine log ring keeps the last 512 lines.

pub mod jsonrpc;
pub mod types;

pub use jsonrpc::{
    err, notify, ok, ERR_ENTITY_NOT_FOUND, ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND, PROTO_VERSION,
};
pub use types::*;

use serde_json::{json, Value};

/// Built-in collections for a minimal engine stub (entities per world).
pub fn default_collections() -> Vec<CollectionDescriptor> {
    vec![
        CollectionDescriptor {
            id: "serverentities".into(),
            label: "Server Entities".into(),
            group: CollectionGroup::Runtime,
            modes: vec![CollectionMode::List, CollectionMode::Get],
            id_field: "index".into(),
            nested_in: None,
        },
        CollectionDescriptor {
            id: "cliententities".into(),
            label: "Client Entities".into(),
            group: CollectionGroup::Runtime,
            modes: vec![CollectionMode::List, CollectionMode::Get],
            id_field: "index".into(),
            nested_in: None,
        },
        CollectionDescriptor {
            id: "prefabs".into(),
            label: "Prefabs".into(),
            group: CollectionGroup::Definitions,
            modes: vec![CollectionMode::List],
            id_field: "id".into(),
            nested_in: None,
        },
    ]
}

pub fn initialize_result(
    server: &str,
    server_version: &str,
    collections: &[CollectionDescriptor],
) -> InitializeResult {
    let collections = if collections.is_empty() {
        default_collections()
    } else {
        collections.to_vec()
    };
    InitializeResult {
        proto: PROTO_VERSION,
        server: server.into(),
        server_version: Some(server_version.into()),
        collections,
        capabilities: Some(json!({
            "componentFields": true,
            "eventsStream": false,
            "deltas": true,
            "cmd": true,
            "frameControl": true,
            "logTail": true,
        })),
    }
}

/// Fallback when no inspect bridge is registered for this component.
pub fn stub_component(slug: &str) -> ComponentSnapshot {
    ComponentSnapshot::Data {
        slug: slug.to_string(),
        schema: None,
        data: json!({
            "_stub": true,
            "_note": "no inspect dump for this component",
        }),
    }
}

pub fn component_data(slug: &str, schema: Option<Value>, data: Value) -> ComponentSnapshot {
    ComponentSnapshot::Data {
        slug: slug.to_string(),
        schema,
        data,
    }
}

/// Handle `inspector.initialize` / `inspector.initialized` and unknown methods.
/// Collection methods (`entities.*`) are left to the host.
pub fn handle_session_rpc(
    method: &str,
    id: Option<&Value>,
    params: &Value,
    server: &str,
    server_version: &str,
    collections: &[CollectionDescriptor],
) -> Option<String> {
    match method {
        "inspector.initialize" => {
            let Some(id) = id else {
                return Some(err(
                    &Value::Null,
                    ERR_INVALID_REQUEST,
                    "initialize needs id",
                ));
            };
            let proto = params.get("proto").and_then(|v| v.as_i64()).unwrap_or(0);
            if proto < 1 {
                return Some(err(id, ERR_INVALID_PARAMS, "unsupported protocol version"));
            }
            let result = initialize_result(server, server_version, collections);
            Some(ok(id, serde_json::to_value(result).unwrap_or(Value::Null)))
        }
        "inspector.initialized" => None, // notification ack: nothing to send
        _ => None,
    }
}
