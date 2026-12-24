//! deerpunk-ui — RmlUi documents as first-class UI units (Panorama-style).
//!
//! One ECS entity ≈ one `UiDocument` (`.rml` root). Buttons live inside the
//! document tree, not as separate Flecs entities.
//!
//! Assets are resolved relative to a UI base path (typically `{gamedir}/ui/`).

mod assets;
mod draw_list;
mod ffi;
mod runtime;
mod surface;

pub use assets::{register_ui_loaders, set_locale, UiAssetSource, UiDirAssets};
pub use deerpunk_engine_common::ui_draw::{UiFrame, UiVertex};
pub use runtime::{
    alloc_texture_id, drain_commands, lua_eval, set_client_in_game, set_content_root,
    set_lan_servers_json, DataModelApplyError, DataModelOp, DataModelOpValue, DataModelValue,
    UiDocument, UiRuntime,
};

pub mod paths {
    pub const WIDGETS: &str = "widgets/";
    pub const STYLES: &str = "styles/";
    pub const FONTS: &str = "fonts/";
}
