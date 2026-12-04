//! Console `fp_*` — build the client's fastpanel from configs (`fp_clear` +
//! a list of `fp_add …`). Parsing lives in
//! [`deerpunk_engine_client::fastpanel`]; this module only registers the
//! commands and routes them at the client engine.

use crate::cmd::{CmdSystem, CommandRegistration};
use deerpunk_engine_client::fastpanel::{self, Fastpanel};

pub fn register_commands(cmd: &mut CmdSystem) {
    cmd.register(CommandRegistration::new("fp_clear").execute(|ctx| {
        let Some(client) = ctx.cmd.client_engine_mut() else {
            log::warn!("[fastpanel] no client engine");
            return;
        };
        client.fastpanel.clear();
        log::info!("[fastpanel] panel cleared");
    }));

    cmd.register(CommandRegistration::new("fp_add").execute(|ctx| {
        let item = match fastpanel::parse_add(&ctx.args, ctx.cmd.cvar_sys()) {
            Ok(item) => item,
            Err(err) => {
                log::warn!("[fastpanel] refused: {err}");
                return;
            }
        };
        let Some(client) = ctx.cmd.client_engine_mut() else {
            log::warn!("[fastpanel] no client engine");
            return;
        };
        client.fastpanel.add(item.clone());
        log::info!("[fastpanel] added {}", item.describe());
    }));

    cmd.register(CommandRegistration::new("fp_toggle").execute(|ctx| {
        let cvar = ctx.cmd.cvar_sys();
        let on = !Fastpanel::visible(cvar);
        Fastpanel::set_visible(cvar, on);
        log::info!("[fastpanel] panel {}", if on { "shown" } else { "hidden" });
    }));
}
