# Networking

Client and server exchange binary **packets** over UDP (or loopback in a listen server). The first byte selects the message kind: **SVC** (server → client) or **CLC** (client → server).

## Connection phases

```mermaid
stateDiagram-v2
    [*] --> Disconnected
    Disconnected --> Connecting: connect / listen
    Connecting --> Init: prefabs + stream setup
    Init --> InGame: SVC InitDone
    InGame --> InGame: UserCmd + replication
    InGame --> Disconnected: disconnect
```

During **Init**, the server sends prefab definitions and spawns baseline entities. **`SVC::InitDone`** tells the client that `in_game` is true and user commands will be processed.

---

## Server → client (`SVC`)

Defined in `crates/engine-network/src/protocol.rs`.

| Value | Name | Role |
|------:|------|------|
| 0 | `Nop` | Padding |
| 2 | `SoundPlay` | Start one-shot or looping sound (see below) |
| 3 | `SpawnPrefab` | **Legacy** — decode-compatible, no longer sent; client ignores with a warning |
| 4 | `NetDelta` | **Legacy** — decode-compatible, no longer sent (stream updates replace it) |
| 5 | `NetDestroy` | Remove replicated entity |
| 6 | `UserMessage` | Game-specific payload (see user messages) |
| 7 | `PrefabDef` | JSON prefab schema during join |
| 8 | `InitDone` | End join; client may play |
| 9 | `SoundStop` | Stop sound by server `sound_id` |
| 10 | `StreamIn` | Entity enters interest set |
| 11 | `StreamOut` | Entity leaves interest set |
| 12 | `StreamUpdate` | Batched field updates |
| 13 | `UserCmdAck` | Last processed client cmd sequence |

```mermaid
flowchart LR
    subgraph authoritative [Server]
        SIM[Simulation]
        Q[Outbound queue]
    end
    subgraph transport [UDP / loopback]
        P[Packets]
    end
    subgraph remote [Client]
        A[Apply SVC]
        R[Replica world]
    end
    SIM --> Q --> P --> A --> R
```

---

## Client → server (`CLC`)

Primary payload: **`UserCmd`** — movement buttons, view angles, weapon buttons, sequence number. The server reads cmds per **player slot** via `v1:players:get_usercmd`.

Input on the client does not go straight into server physics; it is always cmd-shaped for prediction and anti-cheat headroom.

---

## User messages

Game-specific binary messages use **`SVC::UserMessage`**: a registered `msg_id` plus payload.

MethodDB wrappers (`v1:net`):

| Method | Side | Purpose |
|--------|------|---------|
| `msg_register` | Both | Name → id; the `size` argument is advisory (logged, not enforced) |
| `msg_send` | Server | Send to one client (slot) or all (`dest <= 0`) |
| `msg_hook` | Client | Callback when message arrives |

Typical uses: chunk data, inventory, HUD, custom events. Keep payloads fixed-size or length-prefixed; the engine does not parse game semantics.

```mermaid
sequenceDiagram
    participant S as Server game code
    participant Host
    participant C as Client game code

    S->>Host: msg_send(slot, "MyMsg", bytes)
    Host->>C: SVC UserMessage
    C->>C: msg_hook callback
```

---

## Sound over the network

Gameplay sounds are **server-driven**:

1. Server calls `v1:audio:play_3d` (or `play_2d` / `start_attached`).
2. Host assigns a **`sound_id`** and enqueues **`SVC::SoundPlay`**.
3. Client audio backend plays the named **sound event** from the datapack.
4. **`SVC::SoundStop`** ends looping instances.

**Today the packet only reaches the loopback.** Both `queue_sound_packet` implementations hand the packet to the loopback channel alone (`crates/engine-host/lib.rs`, `crates/engine-host/server_ctx.rs`), so a listen server's local client hears the sound; remote UDP clients do not. The plumbing (`sound_id`, `SoundStop`, datapack events) is in place; broadcasting to all clients is not wired yet. Client-only feedback (UI clicks) calls audio directly without network.

Sound RPC layout: `crates/engine-network/src/sound_event.rs`.

---

## Replication model

Entities that must appear on clients carry **`NetworkEntity`**. The live path is **`PrefabDef`** once per classname at join, then **`StreamIn` / `StreamOut` / `StreamUpdate`** per entity.

`SpawnPrefab` and `NetDelta` remain in the protocol as decode-compatible legacy: the engine no longer sends them, and the client ignores `SpawnPrefab` with a warning (`crates/engine-client/network/prefab_rep.rs`).

| Concept | Meaning |
|---------|---------|
| `net_id` | Stable id on the wire |
| Static spawn | `net_id == 0` scene entities (e.g. world root) |
| Stream in/out | Interest management for large worlds |

At connect, the server sends one [`PrefabDef`](../crates/engine-common/network/prefab_rep.rs) per classname (sorted catalog from map entities + `gamedir/prefabs/*.prefab`). Each packet carries a stable **`prefab_id` (u16)** and the full prefab JSON body. Client builds `prefab_id → classname` and caches defs locally.

[`StreamIn`](../crates/engine-common/network/stream_rep.rs) then references **`prefab_id` only** (no UTF-8 classname, no component JSON blob). Payload is **`cold` + `hot` net fields** (`NetFieldId` + typed values), same encoding as spawn cold/hot. Client flow: spawn filtered prefab from cache → apply cold → apply hot; **one** `World::simulate` per frame in host update (after net apply, before gamelib `frame` / `pre_render`).

**Component roles (DPK1 v2):** each registered layout carries `ComponentRole` — `ServerOnly` (sim, skip on client spawn), `ClientOnly` (local view), `Replicated` (both worlds + net fields). Gamelib `#[game_component(both|client|…)]` sets the role on register. Client `StreamIn` allow-list uses [`LayoutMetaRegistry::client_receives_prefab_component`](../crates/engine-common/layout_meta.rs), not hardcoded name lists.

---

## Listen server vs dedicated

```mermaid
flowchart TB
    subgraph listen [Listen server single process]
        H[Host]
        S[ServerEngine]
        C[ClientEngine]
        H --> S
        H --> C
        S <-->|loopback| C
    end
    subgraph dedicated [Dedicated server]
        DS[Host + ServerEngine only]
        DC[Remote client Host + ClientEngine]
        DS <-->|UDP| DC
    end
```

---

## MethodDB cross-reference

| Task | API |
|------|-----|
| Register message | `v1:net:msg_register` |
| Send to client | `v1:net:msg_send` |
| Hook on client | `v1:net:msg_hook` |
| Send input | `v1:net:send_usercmd` |
| In game? | `v1:net:in_game` |
| Server-driven sound (loopback today) | `v1:audio:play_3d` (server) |

Full list: [api.md](api.md). The manual covers this in depth: [replication](guide/networking/replication.mdx), [prediction and interpolation](guide/networking/prediction-and-interpolation.mdx), [user messages](guide/networking/user-messages.mdx).
