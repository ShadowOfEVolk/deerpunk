//! Proc-macros for deerpunk gamelib (`#[game_component]`, `#[game_system]`).

mod game_component;
mod game_system;
mod user_message;

use proc_macro::TokenStream;

/// Define a typed server-to-client UserMessage, named after the type by default.
///
/// With no options, the payload contains the struct's fields in declaration order with no
/// padding. Use fixed-width integer primitives (`u8` through `u128`, `i8` through `i128`),
/// `f32`, `f64`, or fixed-size arrays of these types (including nested arrays). Numbers are
/// encoded in little-endian order; floating-point bit patterns are preserved. Both sides
/// must use the same schema.
///
/// The derived codec provides `encode(&self) -> [u8; N]` and `decode(&[u8]) -> Option<Self>`.
/// `name = "WireName"` overrides the name. `size = -1` registers a variable-size
/// message without relaxing the derived codec's exact-length validation.
///
/// Use `#[user_message(custom, size = -1)]` for a struct or enum with a hand-written
/// codec, including a type borrowing from its payload. Supply `decode(&[u8]) -> Option<Self>`
/// (tying the slice lifetime to `Self` for borrowed messages) and `encode(&self)`
/// returning bytes implementing `AsRef<[u8]>`. With `fallible`, wrap the encoded bytes
/// in `Option`; a failed encode returns an error without sending. A nonnegative `size`
/// can be used for fixed registration metadata; the custom decoder owns validation.
///
/// Both forms provide `register(api)`, `send_to(api, slot)` and `broadcast(api)`.
/// Custom messages also provide `send_encoded_to(api, slot, bytes)` and
/// `broadcast_encoded(api, bytes)` for already-encoded slices. Register on the server
/// before sending. On the client, use `hook_user_message!`.
///
/// ```ignore
/// use deerpunk_engine_sdk::{user_message, EngineApi};
///
/// #[user_message]
/// pub struct Ping {
///     pub origin: [f32; 3],
/// }
///
/// fn send_ping(api: &EngineApi) -> Result<(), String> {
///     Ping::register(api)?;
///     Ping { origin: [1.0, 2.0, 3.0] }.broadcast(api)
/// }
/// ```
#[proc_macro_attribute]
pub fn user_message(attr: TokenStream, item: TokenStream) -> TokenStream {
    let options = syn::parse_macro_input!(attr as user_message::Options);
    let item = syn::parse_macro_input!(item as syn::Item);
    match user_message::expand(options, item) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Register an ECS component type on the server or client world.
///
/// ```ignore
/// #[game_component]
/// #[repr(C)]
/// struct Usable { _m: u8 }
///
/// #[game_component(client, name = "BspWorldDebug")]
/// struct BspWorldDebug { ... }
/// ```
///
/// - Default: `api.world.register_component(...)`.
/// - `client`: `api.client_world.register_component(...)`.
/// - `name = "..."`: override ECS type name (default: struct ident).
/// - `layout`: describe this struct from its own `#[layout(...)]` fields — generates the
///   `LayoutDescribe` impl. `layout = T` takes a hand-written `T: LayoutDescribe` instead.
/// - `prefab`: generate CBOR prefab applier + `component_register` (no inspect).
/// - `inspect`: override the layout-driven inspect view with `InspectDump` + JSON Schema
///   from `#[derive(JsonSchema)]` (or `schema = …` override).
#[proc_macro_attribute]
pub fn game_component(attr: TokenStream, item: TokenStream) -> TokenStream {
    match game_component::expand(attr.into(), item.into()) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Register an ECS system (`api.world` / `api.client_world.system_register`) with an FFI glue.
///
/// ```ignore
/// #[game_system(client, name = "client.chunk_scene", stage = "renderer.prepare")]
/// fn chunk_scene(
///     api: &EngineApi,                 // optional special parameter
///     chunks: &[ChunkRenderer],        // SLICES mode: one `&[C]` per query term, in order
///     xforms: &[WorldTransformComponent],
///     entities: &[EntityId],           // optional special parameter
///     dt: f32,                         // optional special parameter
/// ) { ... }
///
/// // ROWS mode: exactly one rows parameter instead of component slices.
/// #[game_system(server, name = "sim.gravity")]
/// fn gravity(dt: f32, rows: impl Iterator<Item = (EntityId, &Velocity, &Transform)>) { ... }
///
/// #[game_system(server, name = "sim.gravity")]
/// fn gravity(dt: f32, rows: Rows<'_, (EntityId, &Velocity, &Transform)>) { ... }
/// ```
///
/// - First argument: `client` or `server` (which `WorldApi` the system runs on).
/// - `name = "..."`: system name (required).
/// - `stage = "..."`: move the system onto a named phase via `system_set_stage`
///   (`renderer.prepare` runs after scene extract).
/// - `interval = 0.0`: Flecs `ecs_system_desc_t::interval` seconds (0 = every progress step).
/// - `without(A, B)`: `!A, !B` query filters (components are registered too, names only).
/// - The query and the `fields[]` order come from the component parameters in declaration
///   order (without the `without` types); component names are the last path segments.
/// - Generates `pub fn register(api: &EngineApi)` (idempotent via `Once`) next to the
///   annotated function; component columns are read-only.
#[proc_macro_attribute]
pub fn game_system(attr: TokenStream, item: TokenStream) -> TokenStream {
    match game_system::expand(attr.into(), item.into()) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}
