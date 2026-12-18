use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Map-entity prefab (`prefabs/{classname}.prefab`).
/// Same shape as scene prefabs (`components`); optional `id`/`meta` for tooling.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EntityDef {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub icon: Option<String>,
    #[serde(default)]
    pub icon_color: Option<String>,
    #[serde(default)]
    pub meta: Option<Value>,
    #[serde(default)]
    pub components: HashMap<String, Value>,
}

impl EntityDef {
    /// `NetworkEntity` section `"interpolate": false` — the replica's pose
    /// fields apply directly instead of being captured for snapshot
    /// interpolation. Defaults to interpolated.
    pub fn interp_opt_out(&self) -> bool {
        self.components
            .get("NetworkEntity")
            .and_then(|v| v.get("interpolate"))
            .and_then(|v| v.as_bool())
            == Some(false)
    }
}
