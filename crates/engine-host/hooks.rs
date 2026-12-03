//! Console event hooks — non-blocking triggers that enqueue command
//! sequences as ordinary console commands.
//!
//! Two kinds:
//! - `hook log "<substring>" "<command>" [-once]` runs `<command>` whenever an
//!   engine log line contains `<substring>`. Without `-once` the hook stays
//!   armed: a persistent hook whose fired command itself logs a matching line
//!   re-fires every frame. The hook table's own log lines never trigger it.
//! - `hook after <frames> "<command>"` fires once after N game frames.
//!
//! Fired commands go through the normal command buffer, so `;` statements,
//! `wait` and aliases inside them behave as usual. One shared log cursor is
//! advanced by [`HookSystem::tick`], called every host loop iteration; lines
//! logged after the scan point — including by fired commands — are only seen
//! by the next pass (no same-frame self-trigger). Game frames are counted by
//! [`HookSystem::advance_frame`], called once per `Host::frame`.
//!
//! Built-ins (`hook`, `unhook`) register like `binds.rs`; the table is
//! session-only and never archived.
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use deerpunk_engine_common::logger;

use crate::cmd::{CmdSystem, CommandRegistration};

/// Start of every line this module logs. Those lines may quote hook commands
/// (`hook list`), so the log scan skips them: a hook must not trigger on the
/// hook table talking about itself.
const OWN_LOG_TAG: &str = "[hook] ";

/// Maximum simultaneously armed hooks (a runaway script must not grow the
/// table without bound).
const MAX_HOOKS: usize = 64;

#[derive(Debug)]
enum HookKind {
    /// Fire on every new log line containing the substring; `once` removes
    /// the hook after its first firing.
    Log { substring: String, once: bool },
    /// One shot; counts game frames down in [`HookSystem::advance_frame`].
    After { frames_left: u32 },
}

#[derive(Debug)]
struct Hook {
    kind: HookKind,
    command: String,
}

impl Hook {
    /// One `hook list` row.
    fn describe(&self, id: u64) -> String {
        match &self.kind {
            HookKind::Log { substring, once } => {
                format!(
                    "#{id} log \"{substring}\" → \"{}\"{}",
                    self.command,
                    if *once { " (once)" } else { "" }
                )
            }
            HookKind::After { frames_left } => {
                format!("#{id} after {frames_left} → \"{}\"", self.command)
            }
        }
    }
}

#[derive(Debug, Default)]
struct HookState {
    hooks: HashMap<u64, Hook>,
    next_id: u64,
    /// Log ring position the next scan starts from; advanced once per frame.
    log_cursor: u64,
}

/// Shared hook table + log cursor (host console owns it).
pub struct HookSystem {
    state: Mutex<HookState>,
}

/// Process-wide hook table (`hooks` built-in owns it).
pub fn global() -> &'static HookSystem {
    static HOOKS: LazyLock<HookSystem> = LazyLock::new(|| HookSystem::new(logger::mark()));
    &HOOKS
}

impl HookSystem {
    pub fn new(log_cursor: u64) -> Self {
        Self {
            state: Mutex::new(HookState {
                hooks: HashMap::new(),
                next_id: 0,
                log_cursor,
            }),
        }
    }

    /// Arms a log hook; `None` = refused (bad arguments or table full).
    pub fn register_log_hook(&self, substring: String, command: String, once: bool) -> Option<u64> {
        if substring.is_empty() || command.is_empty() {
            return None;
        }
        self.register(HookKind::Log { substring, once }, command)
    }

    /// Arms a one-shot `after` hook; `None` = refused (`frames` must be ≥ 1).
    pub fn register_after_hook(&self, frames: u32, command: String) -> Option<u64> {
        if frames == 0 || command.is_empty() {
            return None;
        }
        self.register(
            HookKind::After {
                frames_left: frames,
            },
            command,
        )
    }

    fn register(&self, kind: HookKind, command: String) -> Option<u64> {
        let mut state = self.state.lock().ok()?;
        if state.hooks.len() >= MAX_HOOKS {
            return None;
        }
        state.next_id += 1;
        let id = state.next_id;
        state.hooks.insert(id, Hook { kind, command });
        Some(id)
    }

    /// Removes one hook; `false` = unknown id.
    pub fn remove(&self, id: u64) -> bool {
        self.state
            .lock()
            .ok()
            .is_some_and(|mut state| state.hooks.remove(&id).is_some())
    }

    /// Removes every hook; returns how many were armed.
    pub fn unhook_all(&self) -> usize {
        let mut state = self.state.lock().expect("hooks mutex poisoned");
        let removed = state.hooks.len();
        state.hooks.clear();
        removed
    }

    /// `hook list` rows, oldest id first.
    pub fn describe_all(&self) -> Vec<String> {
        let state = self.state.lock().expect("hooks mutex poisoned");
        let mut ids: Vec<u64> = state.hooks.keys().copied().collect();
        ids.sort_unstable();
        ids.iter().map(|id| state.hooks[id].describe(*id)).collect()
    }

    /// Service pass, every host loop iteration: scan the log lines pushed
    /// since the previous pass and enqueue the commands of the log hooks
    /// they trigger.
    pub fn tick(&self, cmd: &CmdSystem) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        let mut fired: Vec<(u64, String)> = Vec::new();
        // The cursor moves past the scanned lines, so anything logged later
        // — including by fired commands — is seen on the next pass.
        let cursor = state.log_cursor;
        let mut fired_once: Vec<u64> = Vec::new();
        state.log_cursor = logger::lines_since(cursor, |raw| {
            let line = String::from_utf8_lossy(raw);
            if line.contains(OWN_LOG_TAG) {
                return;
            }
            for (id, hook) in &state.hooks {
                if let HookKind::Log { substring, once } = &hook.kind {
                    if line.contains(substring.as_str()) && !fired_once.contains(id) {
                        if *once {
                            fired_once.push(*id);
                        }
                        fired.push((*id, hook.command.clone()));
                    }
                }
            }
        });
        for id in fired_once {
            state.hooks.remove(&id);
        }
        drop(state);
        self.fire(cmd, fired);
    }

    /// One game frame: count the `after` hooks down and enqueue the commands
    /// of those that ran out.
    pub fn advance_frame(&self, cmd: &CmdSystem) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        let mut due = Vec::new();
        for (id, hook) in state.hooks.iter_mut() {
            if let HookKind::After { frames_left } = &mut hook.kind {
                *frames_left = frames_left.saturating_sub(1);
                if *frames_left == 0 {
                    due.push(*id);
                }
            }
        }
        let fired: Vec<(u64, String)> = due
            .into_iter()
            .filter_map(|id| state.hooks.remove(&id).map(|hook| (id, hook.command)))
            .collect();
        drop(state);
        self.fire(cmd, fired);
    }

    /// Log and enqueue outside the log scan, without the table locked.
    fn fire(&self, cmd: &CmdSystem, fired: Vec<(u64, String)>) {
        for (id, command) in fired {
            log::info!("{OWN_LOG_TAG}#{id} fired");
            cmd.add_command(command);
        }
    }
}

/// Parsed `hook log` arguments.
#[derive(Debug, PartialEq)]
struct HookLogSpec {
    substring: String,
    command: String,
    once: bool,
}

/// Parse `hook log` args (after the subcommand word). `-once` is accepted
/// before or after the command token. Errors carry the usage message.
fn parse_hook_log_args(args: &[&str]) -> Result<HookLogSpec, &'static str> {
    const USAGE: &str = "[hook] Usage: hook log \"<substring>\" \"<command>\" [-once]";
    match args {
        [substring, flag, command] if *flag == "-once" => Ok(HookLogSpec {
            substring: (*substring).to_string(),
            command: (*command).to_string(),
            once: true,
        }),
        [substring, command, flag] if *flag == "-once" => Ok(HookLogSpec {
            substring: (*substring).to_string(),
            command: (*command).to_string(),
            once: true,
        }),
        [substring, command] => Ok(HookLogSpec {
            substring: (*substring).to_string(),
            command: (*command).to_string(),
            once: false,
        }),
        _ => Err(USAGE),
    }
}

/// Parse `hook after` args (after the subcommand word).
fn parse_hook_after_args(args: &[&str]) -> Result<(u32, String), &'static str> {
    const USAGE: &str = "[hook] Usage: hook after <frames> \"<command>\"";
    match args {
        [frames, command] => {
            let Ok(frames) = frames.parse::<u32>() else {
                return Err(USAGE);
            };
            Ok((frames, (*command).to_string()))
        }
        _ => Err(USAGE),
    }
}

fn hook_cmd(ctx: crate::cmd::CommandExecutionContext<'_>) {
    match ctx.args.first().copied() {
        Some("log") => hook_log_cmd(&ctx.args[1..]),
        Some("after") => hook_after_cmd(&ctx.args[1..]),
        Some("list") => {
            let rows = global().describe_all();
            if rows.is_empty() {
                log::info!("[hook] no hooks armed");
                return;
            }
            for row in rows {
                log::info!("[hook] {row}");
            }
        }
        _ => {
            log::info!(
                "[hook] Usage: hook log \"<substring>\" \"<command>\" [-once] | hook after <frames> \
                 \"<command>\" | hook list"
            );
        }
    }
}

fn hook_log_cmd(args: &[&str]) {
    match parse_hook_log_args(args) {
        Ok(spec) => {
            let Some(id) =
                global().register_log_hook(spec.substring.clone(), spec.command.clone(), spec.once)
            else {
                if global().describe_all().len() >= MAX_HOOKS {
                    log::error!("[hook] hook table full ({MAX_HOOKS})");
                } else {
                    log::error!("[hook] log hook needs a non-empty substring and command");
                }
                return;
            };
            log::info!(
                "{OWN_LOG_TAG}#{id} armed: log hook{}",
                if spec.once { " (once)" } else { "" }
            );
        }
        Err(usage) => log::info!("{usage}"),
    }
}

fn hook_after_cmd(args: &[&str]) {
    match parse_hook_after_args(args) {
        Ok((frames, command)) => {
            let Some(id) = global().register_after_hook(frames, command.clone()) else {
                log::error!("[hook] after needs frames ≥ 1 and a non-empty command");
                return;
            };
            log::info!("{OWN_LOG_TAG}#{id} armed: after {frames}");
        }
        Err(usage) => log::info!("{usage}"),
    }
}

fn unhook_cmd(ctx: crate::cmd::CommandExecutionContext<'_>) {
    let Some(target) = ctx.args.first() else {
        log::info!("[hook] Usage: unhook <id|all>");
        return;
    };
    if *target == "all" {
        let removed = global().unhook_all();
        log::info!("[hook] removed all hooks ({removed})");
        return;
    }
    let Ok(id) = target.parse::<u64>() else {
        log::info!("[hook] Usage: unhook <id|all>");
        return;
    };
    if global().remove(id) {
        log::info!("[hook] removed #{id}");
    } else {
        log::info!("[hook] #{id} is unknown");
    }
}

/// Register `hook` / `unhook` on the host console (like `binds.rs`).
pub fn register_commands(cmd: &mut CmdSystem) {
    cmd.register(CommandRegistration::new("hook").execute(hook_cmd));
    cmd.register(CommandRegistration::new("unhook").execute(unhook_cmd));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::{CmdSystem, CommandExecutionContext};
    use std::sync::{Arc, Mutex};

    /// `mark <tag>` recorder on a fresh command system (buffer processing
    /// only — no cvar dispatch).
    fn test_cmd_with_mark() -> (CmdSystem, Arc<Mutex<Vec<String>>>) {
        let mut cmd = CmdSystem::new();
        let log = Arc::new(Mutex::new(Vec::new()));
        let log_for_cmd = Arc::clone(&log);
        cmd.register(CommandRegistration::new("mark").execute(
            move |ctx: CommandExecutionContext<'_>| {
                log_for_cmd.lock().unwrap().push(ctx.args.join(" "));
            },
        ));
        (cmd, log)
    }

    fn tick_and_process(hooks: &HookSystem, cmd: &CmdSystem) {
        hooks.tick(cmd);
        cmd.process_buffer();
    }

    /// One game frame followed by the service pass (what `Host::frame` does).
    fn frame_and_process(hooks: &HookSystem, cmd: &CmdSystem) {
        hooks.advance_frame(cmd);
        tick_and_process(hooks, cmd);
    }

    #[test]
    fn hook_table_log_lines_never_trigger_hooks() {
        let (mut cmd, log) = test_cmd_with_mark();
        let hooks = HookSystem::new(logger::mark());
        hooks
            .register_log_hook("HOOKTEST_OWN".into(), "mark hit".into(), true)
            .expect("valid hook arguments");
        // What `hook list` prints: the hook's own command quotes the substring.
        logger::push_line_bytes(b"[hook] #1 log \"HOOKTEST_OWN\" -> \"mark HOOKTEST_OWN done\"");
        logger::push_line_bytes(b"20:00:00 INFO deerpunk_engine_host::hooks: [hook] #1 fired");
        tick_and_process(&hooks, &cmd);
        assert!(log.lock().unwrap().is_empty(), "own lines are ignored");
        // An engine line still fires it.
        logger::push_line_bytes(b"scene HOOKTEST_OWN ready");
        tick_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["hit"]);
    }

    #[test]
    fn log_hook_once_fires_a_single_time() {
        let (mut cmd, log) = test_cmd_with_mark();
        let hooks = HookSystem::new(logger::mark());
        let id = hooks
            .register_log_hook("HOOKTEST_ONCE_MARKER".into(), "mark hit".into(), true)
            .expect("valid hook arguments");
        logger::push_line_bytes(b"something HOOKTEST_ONCE_MARKER happened");
        tick_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["hit"]);
        // The once-hook removed itself: a second matching line stays silent.
        logger::push_line_bytes(b"HOOKTEST_ONCE_MARKER again");
        tick_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["hit"]);
        assert!(!hooks.remove(id));
    }

    #[test]
    fn persistent_log_hook_refires_until_unhook_all() {
        let (mut cmd, log) = test_cmd_with_mark();
        let hooks = HookSystem::new(logger::mark());
        hooks
            .register_log_hook("HOOKTEST_PERSIST".into(), "mark hit".into(), false)
            .expect("valid hook arguments");
        logger::push_line_bytes(b"HOOKTEST_PERSIST one");
        tick_and_process(&hooks, &cmd);
        logger::push_line_bytes(b"HOOKTEST_PERSIST two");
        tick_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["hit", "hit"]);
        // Non-matching lines do not fire.
        logger::push_line_bytes(b"unrelated");
        tick_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["hit", "hit"]);
        assert_eq!(hooks.unhook_all(), 1);
        logger::push_line_bytes(b"HOOKTEST_PERSIST three");
        tick_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["hit", "hit"]);
    }

    #[test]
    fn after_hook_fires_exactly_once_after_n_frames() {
        let (mut cmd, log) = test_cmd_with_mark();
        let hooks = HookSystem::new(logger::mark());
        hooks
            .register_after_hook(3, "mark late".into())
            .expect("valid hook arguments");
        for _ in 0..2 {
            frame_and_process(&hooks, &cmd);
        }
        assert!(log.lock().unwrap().is_empty());
        frame_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["late"]);
        // One shot: no further firings.
        frame_and_process(&hooks, &cmd);
        frame_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["late"]);
    }

    #[test]
    fn fired_command_logging_a_match_refires_next_tick() {
        let mut cmd = CmdSystem::new();
        let runs = Arc::new(Mutex::new(0usize));
        let runs_for_cmd = Arc::clone(&runs);
        // The fired command "logs" a matching line the way engine code would.
        cmd.register(CommandRegistration::new("hooknoise").execute(
            move |_: CommandExecutionContext<'_>| {
                *runs_for_cmd.lock().unwrap() += 1;
                logger::push_line_bytes(b"HOOKTEST_LOOP_MARKER relogged");
            },
        ));
        let hooks = HookSystem::new(logger::mark());
        hooks
            .register_log_hook("HOOKTEST_LOOP_MARKER".into(), "hooknoise".into(), false)
            .expect("valid hook arguments");
        logger::push_line_bytes(b"HOOKTEST_LOOP_MARKER start");
        // Round 1: scan fires the hook, process_buffer runs the fired
        // command — its own relogged line must NOT re-fire in the same tick.
        tick_and_process(&hooks, &cmd);
        assert_eq!(*runs.lock().unwrap(), 1);
        // Round 2: the relogged line is now visible → fires again. A
        // persistent hook whose command logs a match fires every frame
        // (documented behavior) — one firing per tick here.
        tick_and_process(&hooks, &cmd);
        assert_eq!(*runs.lock().unwrap(), 2);
        tick_and_process(&hooks, &cmd);
        assert_eq!(*runs.lock().unwrap(), 3);
    }

    #[test]
    fn registration_validates_arguments() {
        let hooks = HookSystem::new(logger::mark());
        assert!(hooks
            .register_log_hook(String::new(), "echo x".into(), false)
            .is_none());
        assert!(hooks
            .register_log_hook("s".into(), String::new(), false)
            .is_none());
        assert!(hooks.register_after_hook(0, "echo x".into()).is_none());
        assert!(hooks.register_after_hook(1, String::new()).is_none());
        assert!(hooks.register_after_hook(1, "echo x".into()).is_some());
    }

    #[test]
    fn parse_hook_arguments() {
        assert_eq!(
            parse_hook_log_args(&["sub str", "echo a; echo b", "-once"]),
            Ok(HookLogSpec {
                substring: "sub str".into(),
                command: "echo a; echo b".into(),
                once: true,
            })
        );
        assert_eq!(
            parse_hook_log_args(&["sub str", "-once", "echo a; echo b"]),
            Ok(HookLogSpec {
                substring: "sub str".into(),
                command: "echo a; echo b".into(),
                once: true,
            })
        );
        assert_eq!(
            parse_hook_log_args(&["sub", "cmd"]),
            Ok(HookLogSpec {
                substring: "sub".into(),
                command: "cmd".into(),
                once: false,
            })
        );
        assert!(parse_hook_log_args(&["sub", "cmd", "-bogus"]).is_err());
        assert!(parse_hook_log_args(&["sub"]).is_err());
        assert!(parse_hook_log_args(&[]).is_err());
        assert_eq!(
            parse_hook_after_args(&["30", "echo hi"]),
            Ok((30, "echo hi".into()))
        );
        assert!(parse_hook_after_args(&["x", "echo hi"]).is_err());
        assert!(parse_hook_after_args(&["30"]).is_err());
        assert!(parse_hook_after_args(&[]).is_err());
    }
}
