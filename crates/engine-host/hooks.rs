//! Console event hooks — non-blocking triggers that enqueue command
//! sequences as ordinary console commands.
//!
//! Two kinds:
//! - `hook log "<substring>" "<command>" [-once] [-timeout <frames> "<command on timeout>"]`
//!   runs `<command>` whenever an engine log line contains `<substring>`.
//!   Without `-once` the hook stays armed: a persistent hook whose fired
//!   command itself logs a matching line re-fires every frame. The hook
//!   table's own log lines never trigger it.
//! - `hook after <frames> "<command>"` fires once after N game frames.
//!
//! With `-timeout`, the log hook stands for at most `<frames>` game frames
//! (the same clock `hook after` runs on). If the budget runs out without a
//! match, the hook is removed and `<command on timeout>` is queued — so
//! `-once -timeout` is "wait for the line at most N frames: one command if
//! it arrived, another if it did not".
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

/// Maximum simultaneously armed hooks (a runaway hook chain must not grow
/// the table without bound).
const MAX_HOOKS: usize = 64;

/// `-timeout` budget of a log hook.
#[derive(Debug)]
struct LogTimeout {
    /// Armed budget as given on the command line (printed on timeout).
    frames: u32,
    /// Countdown, one game frame per [`HookSystem::advance_frame`] — the
    /// same clock `hook after` runs on.
    frames_left: u32,
    /// Queued when the budget runs out while the hook is still armed.
    command: String,
}

#[derive(Debug)]
enum HookKind {
    /// Fire on every new log line containing the substring; `once` removes
    /// the hook after its first firing.
    Log {
        substring: String,
        once: bool,
        timeout: Option<LogTimeout>,
    },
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
            HookKind::Log {
                substring,
                once,
                timeout,
            } => {
                let once = if *once { " (once)" } else { "" };
                match timeout {
                    Some(t) => format!(
                        "#{id} log \"{substring}\" → \"{}\"{once} [timeout {} → \"{}\"]",
                        self.command, t.frames_left, t.command
                    ),
                    None => format!("#{id} log \"{substring}\" → \"{}\"{once}", self.command),
                }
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
    /// `timeout` is `(frames, command on timeout)`.
    pub fn register_log_hook(
        &self,
        substring: String,
        command: String,
        once: bool,
        timeout: Option<(u32, String)>,
    ) -> Option<u64> {
        if substring.is_empty() || command.is_empty() {
            return None;
        }
        let timeout = timeout.map(|(frames, timeout_command)| LogTimeout {
            frames,
            frames_left: frames,
            command: timeout_command,
        });
        self.register(
            HookKind::Log {
                substring,
                once,
                timeout,
            },
            command,
        )
    }

    /// Whether at least one hook is armed (`--headless` keeps rendering
    /// frames while hooks stand).
    pub fn has_armed_hooks(&self) -> bool {
        self.state
            .lock()
            .map(|state| !state.hooks.is_empty())
            .unwrap_or(false)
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
                if let HookKind::Log {
                    substring,
                    once,
                    timeout: _,
                } = &hook.kind
                {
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
        // Give up on log hooks whose timeout budget ran out — after the
        // scan, so a matching line logged in the same frame still fires the
        // hook: the timeout command is the "no match within the budget"
        // branch, not a race winner. (A persistent hook that fired this scan
        // and is also expired runs both commands, fired one first.)
        let mut expired: Vec<(u64, u32, String, String)> = Vec::new();
        for (id, hook) in &state.hooks {
            if let HookKind::Log {
                substring,
                once: _,
                timeout:
                    Some(LogTimeout {
                        frames,
                        frames_left: 0,
                        command,
                    }),
            } = &hook.kind
            {
                expired.push((*id, *frames, substring.clone(), command.clone()));
            }
        }
        for (id, _, _, _) in &expired {
            state.hooks.remove(id);
        }
        drop(state);
        self.fire(cmd, fired);
        for (id, frames, substring, timeout_command) in expired {
            log::info!(
                "{OWN_LOG_TAG}#{id} timed out after {frames} frames waiting for \"{substring}\""
            );
            cmd.add_command(timeout_command);
        }
    }

    /// One game frame: count the `after` hooks and the log-hook timeout
    /// budgets down; enqueue the commands of the `after` hooks that ran out.
    /// Expired log hooks are retired by [`HookSystem::tick`] (after its log
    /// scan, so a same-frame match still wins).
    pub fn advance_frame(&self, cmd: &CmdSystem) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        let mut due = Vec::new();
        for (id, hook) in state.hooks.iter_mut() {
            match &mut hook.kind {
                HookKind::After { frames_left } => {
                    *frames_left = frames_left.saturating_sub(1);
                    if *frames_left == 0 {
                        due.push(*id);
                    }
                }
                HookKind::Log {
                    timeout: Some(LogTimeout { frames_left, .. }),
                    ..
                } => {
                    *frames_left = frames_left.saturating_sub(1);
                }
                HookKind::Log { timeout: None, .. } => {}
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
    /// `(frames, command on timeout)`.
    timeout: Option<(u32, String)>,
}

/// Usage line for `hook log` (parse errors carry it verbatim).
const HOOK_LOG_USAGE: &str =
    "[hook] Usage: hook log \"<substring>\" \"<command>\" [-once] [-timeout <frames> \"<command>\"]";

/// Parse `hook log` args (after the subcommand word):
/// `"<substring>" "<command>" [-once] [-timeout <frames> "<command on timeout>"]`.
/// `-once` is accepted before or after the command token; `-timeout`
/// consumes the next two tokens. An unknown flag, a missing value, a
/// repeated flag or a budget below 1 is an error carrying the usage message.
fn parse_hook_log_args(args: &[&str]) -> Result<HookLogSpec, &'static str> {
    const USAGE: &str = HOOK_LOG_USAGE;
    let (substring, command, once, rest) = match args {
        [substring, "-once", command, rest @ ..] => (*substring, *command, true, rest),
        [substring, command, rest @ ..] => (*substring, *command, false, rest),
        _ => return Err(USAGE),
    };
    let mut spec = HookLogSpec {
        substring: substring.to_string(),
        command: command.to_string(),
        once,
        timeout: None,
    };
    let mut i = 0;
    while i < rest.len() {
        match rest[i] {
            "-once" => {
                if spec.once {
                    return Err(USAGE);
                }
                spec.once = true;
                i += 1;
            }
            "-timeout" => {
                if spec.timeout.is_some() {
                    return Err(USAGE);
                }
                let frames = match rest.get(i + 1).and_then(|f| f.parse::<u32>().ok()) {
                    Some(frames) if frames >= 1 => frames,
                    _ => return Err(USAGE),
                };
                let Some(timeout_command) = rest.get(i + 2) else {
                    return Err(USAGE);
                };
                spec.timeout = Some((frames, (*timeout_command).to_string()));
                i += 3;
            }
            _ => return Err(USAGE),
        }
    }
    Ok(spec)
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
                "[hook] Usage: hook log \"<substring>\" \"<command>\" [-once] [-timeout <frames> \
                 \"<command>\"] | hook after <frames> \"<command>\" | hook list"
            );
        }
    }
}

fn hook_log_cmd(args: &[&str]) {
    match parse_hook_log_args(args) {
        Ok(spec) => {
            let Some(id) = global().register_log_hook(
                spec.substring.clone(),
                spec.command.clone(),
                spec.once,
                spec.timeout.clone(),
            ) else {
                if global().describe_all().len() >= MAX_HOOKS {
                    log::error!("[hook] hook table full ({MAX_HOOKS})");
                } else {
                    log::error!("[hook] log hook needs a non-empty substring and command");
                }
                return;
            };
            let mut armed = format!("log hook{}", if spec.once { " (once)" } else { "" });
            if let Some((frames, _)) = spec.timeout {
                armed.push_str(&format!(" [timeout {frames}]"));
            }
            log::info!("{OWN_LOG_TAG}#{id} armed: {armed}");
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
            .register_log_hook("HOOKTEST_OWN".into(), "mark hit".into(), true, None)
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
            .register_log_hook("HOOKTEST_ONCE_MARKER".into(), "mark hit".into(), true, None)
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
            .register_log_hook("HOOKTEST_PERSIST".into(), "mark hit".into(), false, None)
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
            .register_log_hook(
                "HOOKTEST_LOOP_MARKER".into(),
                "hooknoise".into(),
                false,
                None,
            )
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
            .register_log_hook(String::new(), "echo x".into(), false, None)
            .is_none());
        assert!(hooks
            .register_log_hook("s".into(), String::new(), false, None)
            .is_none());
        assert!(hooks.register_after_hook(0, "echo x".into()).is_none());
        assert!(hooks.register_after_hook(1, String::new()).is_none());
        assert!(hooks.register_after_hook(1, "echo x".into()).is_some());
    }

    #[test]
    fn armed_hook_counts_as_work() {
        let hooks = HookSystem::new(logger::mark());
        assert!(!hooks.has_armed_hooks());
        hooks
            .register_log_hook("HOOKTEST_WORK_MARKER".into(), "echo x".into(), false, None)
            .expect("valid hook arguments");
        assert!(hooks.has_armed_hooks());
        hooks.unhook_all();
        assert!(!hooks.has_armed_hooks());
    }

    #[test]
    fn parse_hook_arguments() {
        assert_eq!(
            parse_hook_log_args(&["sub str", "echo a; echo b", "-once"]),
            Ok(HookLogSpec {
                substring: "sub str".into(),
                command: "echo a; echo b".into(),
                once: true,
                timeout: None,
            })
        );
        assert_eq!(
            parse_hook_log_args(&["sub str", "-once", "echo a; echo b"]),
            Ok(HookLogSpec {
                substring: "sub str".into(),
                command: "echo a; echo b".into(),
                once: true,
                timeout: None,
            })
        );
        assert_eq!(
            parse_hook_log_args(&["sub", "cmd"]),
            Ok(HookLogSpec {
                substring: "sub".into(),
                command: "cmd".into(),
                once: false,
                timeout: None,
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

    #[test]
    fn parse_hook_log_timeout_arguments() {
        let spec = |substring: &str,
                    command: &str,
                    once: bool,
                    timeout: Option<(u32, String)>|
         -> Result<HookLogSpec, &'static str> {
            Ok(HookLogSpec {
                substring: substring.into(),
                command: command.into(),
                once,
                timeout,
            })
        };
        // `-timeout` takes the next two tokens (frames, command).
        assert_eq!(
            parse_hook_log_args(&["sub", "cmd", "-timeout", "6000", "quit 1"]),
            spec("sub", "cmd", false, Some((6000, "quit 1".into())))
        );
        // Combined with `-once`, in either flag order.
        assert_eq!(
            parse_hook_log_args(&["sub", "-once", "cmd", "-timeout", "10", "alt"]),
            spec("sub", "cmd", true, Some((10, "alt".into())))
        );
        assert_eq!(
            parse_hook_log_args(&["sub", "cmd", "-timeout", "10", "alt", "-once"]),
            spec("sub", "cmd", true, Some((10, "alt".into())))
        );
        // Errors: budget below 1, non-numeric budget, unknown flag, missing
        // values, repeated flags — all carry the exact usage line.
        for bad in [
            &["sub", "cmd", "-timeout", "0", "alt"][..],
            &["sub", "cmd", "-timeout", "x", "alt"][..],
            &["sub", "cmd", "-timeout", "-5", "alt"][..],
            &["sub", "cmd", "-timeout", "5"][..],
            &["sub", "cmd", "-timeout"][..],
            &["sub", "cmd", "-once", "-once"][..],
            &["sub", "cmd", "-timeout", "5", "a", "-timeout", "6", "b"][..],
        ] {
            assert_eq!(
                parse_hook_log_args(bad),
                Err(HOOK_LOG_USAGE),
                "expected usage for {bad:?}"
            );
        }
    }

    #[test]
    fn log_hook_timeout_fires_command_after_n_frames() {
        let (mut cmd, log) = test_cmd_with_mark();
        let hooks = HookSystem::new(logger::mark());
        hooks
            .register_log_hook(
                "HOOKTEST_TIMEOUT_SUB".into(),
                "mark hit".into(),
                true,
                Some((3, "mark gave up".into())),
            )
            .expect("valid hook arguments");
        for _ in 0..2 {
            frame_and_process(&hooks, &cmd);
        }
        assert!(
            log.lock().unwrap().is_empty(),
            "no match yet and the budget is not spent"
        );
        // The third frame without a match: the timeout command runs and the
        // hook is gone (the `[hook] #1 timed out …` log line is checked in
        // the runtime acceptance — the `log` facade is inert in unit tests).
        frame_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["gave up"]);
        assert!(hooks.describe_all().is_empty());
        // The removed hook does not fire on a late line either.
        logger::push_line_bytes(b"HOOKTEST_TIMEOUT_SUB too late");
        tick_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["gave up"]);
    }

    #[test]
    fn fired_once_hook_never_runs_the_timeout_command() {
        let (mut cmd, log) = test_cmd_with_mark();
        let hooks = HookSystem::new(logger::mark());
        hooks
            .register_log_hook(
                "HOOKTEST_ONCE_T_SUB".into(),
                "mark hit".into(),
                true,
                Some((2, "mark gave up".into())),
            )
            .expect("valid hook arguments");
        logger::push_line_bytes(b"HOOKTEST_ONCE_T_SUB arrived in time");
        tick_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["hit"]);
        // The once-hook removed itself at the firing: frames passing without
        // a match must not queue the timeout command.
        for _ in 0..4 {
            frame_and_process(&hooks, &cmd);
        }
        assert_eq!(*log.lock().unwrap(), vec!["hit"]);
    }

    #[test]
    fn persistent_hook_fires_until_budget_then_times_out() {
        let (mut cmd, log) = test_cmd_with_mark();
        let hooks = HookSystem::new(logger::mark());
        hooks
            .register_log_hook(
                "HOOKTEST_BUDGET_SUB".into(),
                "mark hit".into(),
                false,
                Some((3, "mark gave up".into())),
            )
            .expect("valid hook arguments");
        logger::push_line_bytes(b"HOOKTEST_BUDGET_SUB one");
        frame_and_process(&hooks, &cmd);
        logger::push_line_bytes(b"HOOKTEST_BUDGET_SUB two");
        frame_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["hit", "hit"]);
        // A frame without a match spends the rest of the budget; the hook is
        // removed and the timeout command runs.
        logger::push_line_bytes(b"unrelated");
        frame_and_process(&hooks, &cmd);
        assert_eq!(*log.lock().unwrap(), vec!["hit", "hit", "gave up"]);
        assert!(hooks.describe_all().is_empty());
    }

    #[test]
    fn hook_list_shows_remaining_frames_and_timeout_command() {
        let hooks = HookSystem::new(logger::mark());
        let (mut cmd, _log) = test_cmd_with_mark();
        hooks
            .register_log_hook(
                "HOOKTEST_LIST_SUB".into(),
                "mark hit".into(),
                true,
                Some((5, "mark gave up".into())),
            )
            .expect("valid hook arguments");
        assert_eq!(
            hooks.describe_all(),
            vec![
                "#1 log \"HOOKTEST_LIST_SUB\" → \"mark hit\" (once) [timeout 5 → \"mark gave up\"]"
                    .to_string()
            ]
        );
        frame_and_process(&hooks, &cmd);
        frame_and_process(&hooks, &cmd);
        assert_eq!(
            hooks.describe_all(),
            vec![
                "#1 log \"HOOKTEST_LIST_SUB\" → \"mark hit\" (once) [timeout 3 → \"mark gave up\"]"
                    .to_string()
            ]
        );
    }
}
