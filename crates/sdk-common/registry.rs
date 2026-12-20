//! `inventory` collection of `#[game_component]` registrars (linked into gamelib DLL).

use crate::{ComponentId, EngineApi};

inventory::collect!(GameComponentRegistrar);

/// Which world(s) a `#[game_component]` type targets (`client` / default server / `both`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameComponentWorlds {
    Server,
    Client,
    Both,
}

/// Submitted by `#[game_component]` from each gamelib crate in the same `.so`.
pub struct GameComponentRegistrar {
    pub name: &'static str,
    pub register: fn(&EngineApi) -> ComponentId,
    pub worlds: GameComponentWorlds,
}

fn register_matching(api: &EngineApi, include: impl Fn(GameComponentWorlds) -> bool) {
    // Link order is unspecified, even for two builds of the same gamelib.
    // Flecs ids remain world-local: replication never relies on this order.
    let mut entries: Vec<_> = inventory::iter::<GameComponentRegistrar>
        .into_iter()
        .filter(|entry| include(entry.worlds))
        .collect();
    entries.sort_unstable_by_key(|entry| entry.name);
    for entry in entries {
        (entry.register)(api);
    }
}

/// Register every submitted component (safe to call more than once if `register` is idempotent).
pub fn register_inventory_components(api: &EngineApi) {
    register_matching(api, |_| true);
}

/// Register server + `both` components (typical server gamelib `init_server_components`).
pub fn register_server_inventory_components(api: &EngineApi) {
    register_matching(api, |worlds| !matches!(worlds, GameComponentWorlds::Client));
}

/// Register client + `both` components (typical client gamelib init).
pub fn register_client_inventory_components(api: &EngineApi) {
    register_matching(api, |worlds| !matches!(worlds, GameComponentWorlds::Server));
}
