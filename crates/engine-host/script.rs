//! Headless script mode (`--script` / `--script-file`): run a whole check in
//! one process invocation — console commands and waits, screenshots, exit.
//!
//! Statements execute in order, at most one transition per frame boundary:
//! the loop keeps running frames (offscreen, fixed dt = 1/60) while a
//! `wait_*` statement holds its condition, so nothing blocks the frame loop
//! and staged loads (map loads, gamelib scene loading) progress normally.
//! The script arms in [`Host::start_script`], starts once `gamedir.rc` has
//! executed (server gamelib up), and ends the process when the last statement
//! finishes or fails.
//!
//! Screenshots reuse the inspector `frame.step` capture path (renderer
//! readback, [`crate::screenshot`] helpers); `shot` copies before the UI
//! passes, `shot_ui` after them (HUD/menu included).

use std::path::{Path, PathBuf};
use std::time::Instant;

use deerpunk_engine_client::client_engine::ClientEngine;

use crate::cmd::CmdSystem;
use crate::screenshot;

/// Frame budget when a statement does not name one: `wait_log` without a
/// count, and the startup gate. 6000 frames ≈ 100 s at 60 fps; script frames
/// run as fast as the GPU allows, so this bounds a stuck wait, not wall time.
pub const DEFAULT_WAIT_BUDGET_FRAMES: u32 = 6000;

/// Frames the script may spend waiting for `gamedir.rc` to execute before
/// failing (the server gamelib never sent its started message).
const STARTUP_BUDGET_FRAMES: u32 = DEFAULT_WAIT_BUDGET_FRAMES;

/// One parsed statement. `source` is the statement text as written (used in
/// progress prints and failure reasons).
#[derive(Clone)]
pub struct Statement {
    source: String,
    kind: StatementKind,
}

#[derive(Clone)]
enum StatementKind {
    /// `wait_frames N`
    WaitFrames { frames: u32 },
    /// `wait_log "<substring>" [budget]` — succeed on the first log line
    /// containing `substring` after the script (or the previous statement)
    /// logged it.
    WaitLog { substring: String, budget: u32 },
    /// `shot <file.png>` / `shot_ui <file.png>` — capture the next rendered
    /// frame; `ui` picks the post-UI copy (HUD/menu in).
    Shot { path: String, ui: bool },
    /// Anything else — a console command line, executed verbatim.
    Command,
}

/// Terminal state of a finished script.
pub(crate) enum ScriptOutcome {
    Done,
    /// Full `script: FAILED …` line, ready to print.
    Failed(String),
}

/// Statement currently running across frame boundaries.
enum ActiveStatement {
    WaitFrames {
        frames: u32,
        remaining: u32,
    },
    WaitLog {
        substring: String,
        budget: u32,
        frames_waited: u32,
        frames_left: u32,
        /// Log-ring position this statement scans from.
        mark: u64,
    },
    Shot {
        path: PathBuf,
        ui: bool,
        deadline: Instant,
    },
}

impl ActiveStatement {
    /// Poll once at a frame boundary. `Ok(true)` = statement finished
    /// (progress line printed); `Ok(false)` = keep waiting across frames;
    /// `Err` = failure reason. `log_mark` receives the consumed ring position
    /// so later `wait_log`s never rescan old lines.
    fn poll(&mut self, log_mark: &mut u64, client: &mut ClientEngine) -> Result<bool, String> {
        match self {
            Self::WaitFrames { frames, remaining } => {
                if *remaining > 0 {
                    *remaining -= 1;
                    Ok(false)
                } else {
                    println!("script: wait_frames {frames}");
                    Ok(true)
                }
            }
            Self::WaitLog {
                substring,
                budget,
                frames_waited,
                frames_left,
                mark,
            } => {
                let mut found = false;
                *mark = deerpunk_engine_common::logger::lines_since(*mark, |raw| {
                    if String::from_utf8_lossy(raw).contains(substring.as_str()) {
                        found = true;
                    }
                });
                if found {
                    println!("script: wait_log \"{substring}\" {frames_waited} frames");
                    *log_mark = *mark;
                    return Ok(true);
                }
                *frames_waited += 1;
                *frames_left = frames_left.saturating_sub(1);
                if *frames_left == 0 {
                    Err(format!(
                        "no log line matching \"{substring}\" within {budget} frames"
                    ))
                } else {
                    Ok(false)
                }
            }
            Self::Shot { path, ui, deadline } => {
                // With the pipelined submit the capture copy rides the
                // deferred submit; flush it before settling the readback
                // (same as inspector `frame.step`, else the settle blocks on
                // work that was never queued).
                client.pipelined_submit_wait();
                if let Some((rgba, width, height)) =
                    screenshot::settle_frame_capture(client.renderer_mut())
                {
                    return match screenshot::write_png_file(path, &rgba, width, height) {
                        Ok(()) => {
                            let verb = if *ui { "shot_ui" } else { "shot" };
                            println!("script: {verb} {} {width}x{height}", path.display());
                            Ok(true)
                        }
                        Err(e) => Err(e),
                    };
                }
                if Instant::now() >= *deadline {
                    Err(format!(
                        "screenshot readback did not land within {} s",
                        screenshot::CAPTURE_TIMEOUT.as_secs()
                    ))
                } else {
                    Ok(false)
                }
            }
        }
    }
}

/// State machine driving the armed script across frame boundaries.
pub struct ScriptRunner {
    statements: Vec<Statement>,
    next: usize,
    active: Option<ActiveStatement>,
    /// Ring position the next `wait_log` scans from: set when the script
    /// starts, advanced only by `wait_log` — a substring logged while a
    /// previous statement ran is still seen by the following `wait_log`.
    log_mark: u64,
    /// `shot` paths are relative to the cwd the process was launched from
    /// (the engine chdir'd into the gamedir, which must not capture that).
    shot_base: PathBuf,
    started: Instant,
    /// Script statements start only after `gamedir.rc` executed.
    boot_done: bool,
    boot_frames_left: u32,
}

impl ScriptRunner {
    pub fn new(statements: Vec<Statement>, shot_base: &Path) -> Self {
        Self {
            statements,
            next: 0,
            active: None,
            log_mark: 0,
            shot_base: shot_base.to_path_buf(),
            started: Instant::now(),
            boot_done: false,
            boot_frames_left: STARTUP_BUDGET_FRAMES,
        }
    }

    /// Advance one transition at this frame boundary. `Some` ends the script
    /// (`Done` after the last statement, `Failed` with the printed reason).
    pub(crate) fn step(
        &mut self,
        configs_ready: bool,
        cmd: &CmdSystem,
        client: &mut ClientEngine,
    ) -> Option<ScriptOutcome> {
        if !self.boot_done {
            if configs_ready {
                self.boot_done = true;
                self.log_mark = deerpunk_engine_common::logger::mark();
            } else {
                self.boot_frames_left -= 1;
                if self.boot_frames_left == 0 {
                    return Some(ScriptOutcome::Failed(self.failed(format!(
                        "gamedir.rc did not run within {STARTUP_BUDGET_FRAMES} frames \
                         — server gamelib did not start"
                    ))));
                }
                return None;
            }
        }

        // Finish the active statement — one transition per boundary; the
        // loop keeps running frames meanwhile.
        if self.active.is_some() {
            match self
                .active
                .as_mut()
                .unwrap()
                .poll(&mut self.log_mark, client)
            {
                Ok(true) => self.active = None,
                Ok(false) => return None,
                Err(reason) => return Some(ScriptOutcome::Failed(self.failed(reason))),
            }
            return None;
        }

        // Start the next one.
        let Some(stmt) = self.statements.get(self.next).cloned() else {
            println!(
                "script: done in {:.1}s",
                self.started.elapsed().as_secs_f32()
            );
            return Some(ScriptOutcome::Done);
        };
        self.next += 1;
        if let Err(reason) = self.start(&stmt, cmd, client) {
            return Some(ScriptOutcome::Failed(self.failed(reason)));
        }
        None
    }

    /// Start the next statement. Instant statements (console commands, and a
    /// satisfied `wait_log` / `wait_frames 0`) finish here; the others arm
    /// [`Self::active`].
    fn start(
        &mut self,
        stmt: &Statement,
        cmd: &CmdSystem,
        client: &mut ClientEngine,
    ) -> Result<(), String> {
        match &stmt.kind {
            StatementKind::WaitFrames { frames } => {
                if *frames == 0 {
                    println!("script: wait_frames 0");
                    return Ok(());
                }
                // The frame at this boundary is frame 1: the remaining count
                // starts one below the requested total.
                self.active = Some(ActiveStatement::WaitFrames {
                    frames: *frames,
                    remaining: *frames - 1,
                });
                Ok(())
            }
            StatementKind::WaitLog { substring, budget } => {
                let mut active = ActiveStatement::WaitLog {
                    substring: substring.clone(),
                    budget: *budget,
                    frames_waited: 0,
                    frames_left: *budget,
                    mark: self.log_mark,
                };
                // Scan right away: a previous statement's command may have
                // logged the substring synchronously.
                if active.poll(&mut self.log_mark, client)? {
                    return Ok(());
                }
                self.active = Some(active);
                Ok(())
            }
            StatementKind::Shot { path, ui } => {
                let path = resolve_shot_path(&self.shot_base, path);
                let renderer = client.renderer_mut();
                let mut queued = screenshot::queue_frame_capture(renderer, *ui);
                if !queued {
                    // Same retry as inspector `frame.step`: a stale capture
                    // in flight is settled + consumed, then the request is
                    // queued again.
                    screenshot::drain_frame_capture(renderer);
                    queued = screenshot::queue_frame_capture(renderer, *ui);
                }
                if !queued {
                    return Err("capture refused (renderer busy or no surface)".into());
                }
                self.active = Some(ActiveStatement::Shot {
                    path,
                    ui: *ui,
                    deadline: Instant::now() + screenshot::CAPTURE_TIMEOUT,
                });
                Ok(())
            }
            StatementKind::Command => {
                // The console has no status return; its only generic error
                // reply is the `Unknown command:` log line for a nonexistent
                // command name. Ring lines carry a log prefix, so search for
                // the marker instead of matching a prefix.
                let mark = deerpunk_engine_common::logger::mark();
                cmd.execute_command(&stmt.source);
                const UNKNOWN_MARKER: &str = "Unknown command: ";
                let mut unknown: Option<String> = None;
                deerpunk_engine_common::logger::lines_since(mark, |raw| {
                    if unknown.is_none() {
                        let line = String::from_utf8_lossy(raw);
                        if let Some(idx) = line.find(UNKNOWN_MARKER) {
                            unknown = Some(line[idx + UNKNOWN_MARKER.len()..].trim().to_string());
                        }
                    }
                });
                match unknown {
                    Some(name) => Err(format!("unknown command '{name}'")),
                    None => {
                        println!("script: cmd \"{}\"", stmt.source);
                        Ok(())
                    }
                }
            }
        }
    }

    /// Full `script: FAILED …` line for a failure `reason` in the current
    /// (or last started) statement; before the first statement that is the
    /// startup gate.
    fn failed(&self, reason: String) -> String {
        let source = if self.next == 0 {
            "startup"
        } else {
            self.statements[self.next - 1].source.as_str()
        };
        format!("script: FAILED at {source}: {reason}")
    }
}

/// Absolute paths pass through; relative paths resolve against the cwd the
/// process was launched from (the engine chdir'd into the gamedir).
fn resolve_shot_path(base: &Path, raw: &str) -> PathBuf {
    let path = Path::new(raw);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

/// Split the script text into statements: `;` separates (outside quotes),
/// `//` comments out the rest of a line (outside quotes).
fn split_statements(text: &str) -> Result<Vec<String>, String> {
    let mut statements = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                in_quotes = !in_quotes;
                current.push(ch);
            }
            ';' if !in_quotes => {
                statements.push(current.trim().to_string());
                current.clear();
            }
            '/' if !in_quotes && chars.peek() == Some(&'/') => {
                chars.next();
                for c in chars.by_ref() {
                    if c == '\n' {
                        current.push('\n');
                        break;
                    }
                }
            }
            _ => current.push(ch),
        }
    }
    if in_quotes {
        return Err(format!("unterminated quote in: {}", current.trim()));
    }
    statements.push(current.trim().to_string());
    Ok(statements.into_iter().filter(|s| !s.is_empty()).collect())
}

/// Whitespace-separated tokens; double quotes group one token (quotes
/// stripped). `quoted` marks tokens that came out of quotes so an explicitly
/// empty `"…"` stays a token. Unterminated quotes are an error.
fn tokenize_statement(statement: &str) -> Result<Vec<(String, bool)>, String> {
    let mut tokens: Vec<(String, bool)> = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut token_quoted = false;
    let mut open = false;
    for ch in statement.chars() {
        match ch {
            '"' => {
                if in_quotes {
                    in_quotes = false;
                } else {
                    in_quotes = true;
                    token_quoted = true;
                    // An explicit `""` still forms one (empty) token.
                    open = true;
                }
            }
            ' ' | '\t' | '\n' | '\r' if !in_quotes => {
                if open {
                    tokens.push((std::mem::take(&mut current), token_quoted));
                    token_quoted = false;
                    open = false;
                }
            }
            _ => {
                current.push(ch);
                open = true;
            }
        }
    }
    if in_quotes {
        return Err(format!("unterminated quote in: {statement}"));
    }
    if open {
        tokens.push((current, token_quoted));
    }
    Ok(tokens)
}

/// Parse a `;`-separated script into statements. Unknown leading words are
/// console commands (executed verbatim); only the `wait_*` / `shot*`
/// keywords are script statements and validated here.
pub fn parse_script(text: &str) -> Result<Vec<Statement>, String> {
    let mut statements = Vec::new();
    for raw in split_statements(text)? {
        let tokens = tokenize_statement(&raw)?;
        let Some((name, _)) = tokens.first() else {
            continue;
        };
        let kind = match name.as_str() {
            "wait_frames" => {
                let [(_, false), (arg, false)] = tokens.as_slice() else {
                    return Err(format!("wait_frames expects one number: {raw}"));
                };
                let frames: u32 = arg
                    .parse()
                    .map_err(|_| format!("wait_frames expects a frame count, got '{arg}'"))?;
                StatementKind::WaitFrames { frames }
            }
            "wait_log" => {
                if tokens.len() < 2 {
                    return Err(format!("wait_log expects a substring: {raw}"));
                }
                let (substring, _) = tokens[1].clone();
                if substring.is_empty() {
                    return Err(format!("wait_log substring is empty: {raw}"));
                }
                let budget = match tokens.get(2) {
                    None => DEFAULT_WAIT_BUDGET_FRAMES,
                    Some((arg, false)) => arg.parse::<u32>().map_err(|_| {
                        format!("wait_log budget must be a frame count, got '{arg}'")
                    })?,
                    Some((_, true)) => {
                        return Err(format!("wait_log budget must be a bare number: {raw}"))
                    }
                };
                if tokens.len() > 3 {
                    return Err(format!("wait_log takes at most 2 arguments: {raw}"));
                }
                StatementKind::WaitLog { substring, budget }
            }
            "shot" | "shot_ui" => {
                let [_, (path, false)] = tokens.as_slice() else {
                    return Err(format!("{name} expects one file path: {raw}"));
                };
                StatementKind::Shot {
                    path: path.clone(),
                    ui: name == "shot_ui",
                }
            }
            _ => StatementKind::Command,
        };
        statements.push(Statement { source: raw, kind });
    }
    Ok(statements)
}

/// Parse statements from a script file (same syntax as `--script`).
pub fn parse_script_file(path: &Path) -> Result<Vec<Statement>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    parse_script(&text)
}

/// Per-frame script hook for [`crate::Host::run`], called at the frame
/// boundary where inspector jobs run. Returns `true` when the loop should
/// stop (script done or failed); the outcome lands in `Host::script_result`.
pub(crate) fn script_step(host: &mut crate::Host) -> bool {
    // Same rebind the top of `frame` does: the console holds raw pointers
    // into Host fields, and statements execute console commands.
    host.rebind_cmd_refs();
    let Some(runner) = host.script.as_mut() else {
        return false;
    };
    // Statement execution needs the console and the client engine — disjoint
    // field borrows of the same host.
    let configs_ready = host.game_configs_executed;
    let outcome = {
        let cmd = &host.cmd;
        let Some(client) = host.client_engine.as_mut() else {
            return false;
        };
        runner.step(configs_ready, cmd, client)
    };
    match outcome {
        None => false,
        Some(ScriptOutcome::Done) => {
            host.script = None;
            host.script_result = Some(Ok(()));
            true
        }
        Some(ScriptOutcome::Failed(msg)) => {
            println!("{msg}");
            log::error!("{msg}");
            host.script = None;
            host.script_result = Some(Err(msg));
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Vec<Statement> {
        parse_script(text).expect("parse error")
    }

    fn kinds(text: &str) -> Vec<&'static str> {
        parse(text)
            .iter()
            .map(|s| match s.kind {
                StatementKind::WaitFrames { .. } => "wait_frames",
                StatementKind::WaitLog { .. } => "wait_log",
                StatementKind::Shot { .. } => "shot",
                StatementKind::Command => "command",
            })
            .collect()
    }

    #[test]
    fn splits_on_semicolons_and_skips_empties() {
        let statements = parse("wait_frames 3;;; shot /tmp/a.png ;");
        assert_eq!(statements.len(), 2);
        assert_eq!(
            kinds("wait_frames 3;;; shot /tmp/a.png ;"),
            ["wait_frames", "shot"]
        );
    }

    #[test]
    fn quoted_semicolon_stays_inside_one_statement() {
        let statements = parse("wait_log \"a;b\"; wait_frames 1");
        assert_eq!(statements.len(), 2);
        match statements[0].kind {
            StatementKind::WaitLog {
                ref substring,
                budget,
            } => {
                assert_eq!(substring, "a;b");
                assert_eq!(budget, DEFAULT_WAIT_BUDGET_FRAMES);
            }
            _ => panic!("expected wait_log"),
        }
    }

    #[test]
    fn comments_are_stripped_outside_quotes() {
        let text =
            "// lead\nwait_frames 1; // trailing ; comment\n// only a comment;\nwait_frames 2";
        assert_eq!(kinds(text), ["wait_frames", "wait_frames"]);
        // A `//` inside quotes is part of the substring, not a comment.
        let statements = parse("wait_log \"see //docs\"");
        match statements[0].kind {
            StatementKind::WaitLog { ref substring, .. } => {
                assert_eq!(substring, "see //docs");
            }
            _ => panic!("expected wait_log"),
        }
    }

    #[test]
    fn wait_log_accepts_bare_and_quoted_substrings_with_budget() {
        let statements = parse("wait_log loaded; wait_log \"two words\" 42");
        match statements[0].kind {
            StatementKind::WaitLog {
                ref substring,
                budget,
            } => {
                assert_eq!(substring, "loaded");
                assert_eq!(budget, DEFAULT_WAIT_BUDGET_FRAMES);
            }
            _ => panic!("expected wait_log"),
        }
        match statements[1].kind {
            StatementKind::WaitLog {
                ref substring,
                budget,
            } => {
                assert_eq!(substring, "two words");
                assert_eq!(budget, 42);
            }
            _ => panic!("expected wait_log"),
        }
    }

    #[test]
    fn shot_and_shot_ui_take_a_path() {
        let statements = parse("shot out.png; shot_ui /abs/dir/out.png");
        match statements[0].kind {
            StatementKind::Shot { ref path, ui } => {
                assert_eq!(path, "out.png");
                assert!(!ui);
            }
            _ => panic!("expected shot"),
        }
        match statements[1].kind {
            StatementKind::Shot { ref path, ui } => {
                assert_eq!(path, "/abs/dir/out.png");
                assert!(ui);
            }
            _ => panic!("expected shot_ui"),
        }
    }

    #[test]
    fn unknown_statements_become_console_commands_verbatim() {
        let statements = parse("test bistro; cam -3.7 -1 1.7 0 0; r_occlusion 0; togglemenu");
        assert!(statements
            .iter()
            .all(|s| matches!(s.kind, StatementKind::Command)));
        assert_eq!(statements[1].source, "cam -3.7 -1 1.7 0 0");
    }

    #[test]
    fn parse_errors() {
        // Unterminated quotes, at statement level and across statements.
        assert!(parse_script("wait_log \"open").is_err());
        assert!(parse_script("shot \"a.png; wait_frames 1").is_err());
        // Keyword statements validate their arguments; commands stay free-form.
        assert!(parse_script("wait_frames").is_err());
        assert!(parse_script("wait_frames x").is_err());
        assert!(parse_script("wait_frames 3 4").is_err());
        assert!(parse_script("wait_log").is_err());
        assert!(parse_script("wait_log \"\"").is_err());
        assert!(parse_script("wait_log a b").is_err());
        assert!(parse_script("wait_log a 1 2").is_err());
        assert!(parse_script("shot").is_err());
        // Empty scripts are rejected by the caller; parse yields no statements.
        assert!(parse_script("").unwrap().is_empty());
    }

    #[test]
    fn shot_paths_resolve_relative_to_the_launch_cwd() {
        let base = Path::new("/launch/dir");
        assert_eq!(
            resolve_shot_path(base, "/tmp/a.png"),
            PathBuf::from("/tmp/a.png")
        );
        assert_eq!(
            resolve_shot_path(base, "shots/a.png"),
            PathBuf::from("/launch/dir/shots/a.png")
        );
    }
}
