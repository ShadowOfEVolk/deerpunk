use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use crate::cmd_completion::{
    filter_name_prefix, split_for_completion, suggest_cvar_assignment, suggest_cvar_names_at_arg,
    MAX_COMPLETIONS,
};
use crate::config_io::unescape_cfg;
use crate::cvar::CvarSystem;
use crate::fs::FileSystem;

use deerpunk_engine_macro as methoddb;

/// Nesting limit for `exec`: the lines of an exec'd file run at the point of
/// the `exec`, so a file that execs itself would otherwise recurse without end.
const MAX_EXEC_DEPTH: u32 = 16;

/// Alias expansions allowed per executed line — recursion guard (`alias a "b"`,
/// `alias b "a"` must log an error instead of hanging the console).
const ALIAS_MAX_EXPANSIONS: u32 = 16;

pub struct CommandExecutionContext<'a> {
    pub cmd: &'a CmdSystem,
    pub args: Vec<&'a str>,
}

/// What the `quit` command decided: exit with this code, or reject the
/// input with the usage line and keep running. Returned so tests can pin
/// the decision — the usage line itself goes to the log.
#[derive(Debug, PartialEq, Eq)]
enum QuitDecision {
    Exit(u8),
    Usage,
}

type CommandCallback = Box<dyn Fn(CommandExecutionContext) + Send + Sync>;

/// Brigadier-style: given the full console input line, return full-line tab candidates.
pub type CommandSuggestFn =
    Box<dyn for<'a> Fn(&str, &'a SuggestContext<'a>) -> Vec<String> + Send + Sync>;

pub struct SuggestContext<'a> {
    pub cvar: &'a CvarSystem,
    pub names: &'a [String],
}

struct CommandEntry {
    execute: CommandCallback,
    suggest: CommandSuggestFn,
}

/// Console command registration (`execute` required, `suggest` optional).
pub struct CommandRegistration {
    name: String,
    execute: Option<CommandCallback>,
    suggest: Option<CommandSuggestFn>,
}

impl CommandRegistration {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            execute: None,
            suggest: None,
        }
    }

    pub fn execute<F>(mut self, f: F) -> Self
    where
        F: Fn(CommandExecutionContext) + Send + Sync + 'static,
    {
        self.execute = Some(Box::new(f));
        self
    }

    pub fn suggest<S>(mut self, f: S) -> Self
    where
        S: for<'a> Fn(&str, &'a SuggestContext<'a>) -> Vec<String> + Send + Sync + 'static,
    {
        self.suggest = Some(Box::new(f));
        self
    }

    fn into_entry(self) -> (String, CommandEntry) {
        let name = self.name;
        let execute = self
            .execute
            .expect("CommandRegistration: call .execute() before register");
        let suggest = self.suggest.unwrap_or_else(|| Box::new(|_, _| Vec::new()));
        (name, CommandEntry { execute, suggest })
    }
}

/// Gamelib console callback (`v1:cmd:register`).
pub type CmdCallback = extern "C" fn(i32, *const *const u8, *const usize, *mut c_void);

struct DllCmd {
    callback: CmdCallback,
    user: *mut c_void,
}

unsafe impl Send for DllCmd {}
unsafe impl Sync for DllCmd {}

fn invoke_dll_cmd(dll: &DllCmd, args: &[&str]) {
    let argc = args.len() as i32;
    let ptrs: Vec<*const u8> = args.iter().map(|s| s.as_ptr()).collect();
    let lens: Vec<usize> = args.iter().map(|s| s.len()).collect();
    (dll.callback)(argc, ptrs.as_ptr(), lens.as_ptr(), dll.user);
}

/// Console command queue: FIFO, unbounded. A `wait` (or a pending capture)
/// puts the rest of its line back at the front, so the queue holds whole
/// command chains — a headless check easily queues several hundred
/// statements. An older 256-line ring dropped the tail of such a chain
/// silently, `quit` included; runaway producers are bounded where they
/// originate (alias expansions, `exec` depth, armed hooks each have a limit).
pub struct CmdBuffer {
    commands: VecDeque<String>,
}

impl CmdBuffer {
    pub fn new() -> Self {
        Self {
            commands: VecDeque::new(),
        }
    }

    fn push_back(&mut self, line: String) {
        self.commands.push_back(line);
    }

    /// Requeue at the front (the `wait` builtin putting the rest of its line
    /// back ahead of the queued commands).
    fn push_front(&mut self, line: String) {
        self.commands.push_front(line);
    }
}

pub struct CmdSystem {
    initialized: bool,
    buffer: RefCell<CmdBuffer>,
    commands: HashMap<String, CommandEntry>,
    /// Session-only console macros (`alias name "cmds"`), never archived.
    aliases: RefCell<HashMap<String, String>>,
    /// Game frames the buffer stays frozen (`wait` builtin); counts down in
    /// [`CmdSystem::advance_frame`].
    wait_frames_left: Cell<u32>,
    /// A one-shot capture (`screenshot` / `shot` / `shot_ui`) is pending:
    /// like `wait`, the rest of the line and the queue stay frozen — until
    /// the host reports the capture gone ([`CmdSystem::set_capture_hold`]).
    capture_hold: Cell<bool>,
    /// Alias expansions left for the line being executed (recursion guard).
    alias_expansions: Cell<u32>,
    /// `exec` nesting depth (recursion guard, see [`MAX_EXEC_DEPTH`]).
    exec_depth: Cell<u32>,
    cvar: *const CvarSystem,
    fs: *const FileSystem,
    /// Process argv (`+map foo` …), consumed once by `stuffcmds`.
    cmdline: Vec<String>,
    stuffcmds_done: Cell<bool>,
    /// Hold `stuffcmds` until cleared: the host defers it past the client
    /// engine build so `+map` finds the client gamelib's commands.
    defer_stuffcmds: Cell<bool>,
    /// Set by built-in `quit` (main loop polls [`Self::quit_requested`]).
    quit_requested: AtomicBool,
    /// Exit code stored by `quit [code]` (0 without an argument); `Host`
    /// hands it to the process after the loop ends.
    quit_exit_code: AtomicU8,
    /// In-process client (console `s_play` and similar); same thread as host.
    #[cfg(feature = "client")]
    client_engine: *mut deerpunk_engine_client::client_engine::ClientEngine,
    /// Startup configs can populate the panel before the client is built.
    #[cfg(feature = "client")]
    pub(crate) pending_fastpanel: RefCell<deerpunk_engine_client::fastpanel::Fastpanel>,
    #[cfg(feature = "client")]
    resources: *const deerpunk_engine_common::resource::ResourceManager,
}

unsafe impl Send for CmdSystem {}
unsafe impl Sync for CmdSystem {}

#[methoddb::namespace(
    name = "v1:cmd",
    host_field = "cmd",
    scope = ["server", "client"],
)]
impl CmdSystem {
    pub fn new() -> Self {
        Self {
            initialized: false,
            buffer: RefCell::new(CmdBuffer::new()),
            commands: HashMap::new(),
            cvar: std::ptr::null(),
            fs: std::ptr::null(),
            aliases: RefCell::new(HashMap::new()),
            wait_frames_left: Cell::new(0),
            capture_hold: Cell::new(false),
            alias_expansions: Cell::new(0),
            exec_depth: Cell::new(0),
            cmdline: Vec::new(),
            stuffcmds_done: Cell::new(false),
            defer_stuffcmds: Cell::new(false),
            quit_requested: AtomicBool::new(false),
            quit_exit_code: AtomicU8::new(0),
            #[cfg(feature = "client")]
            client_engine: std::ptr::null_mut(),
            #[cfg(feature = "client")]
            pending_fastpanel: RefCell::default(),
            #[cfg(feature = "client")]
            resources: std::ptr::null(),
        }
    }

    #[cfg(feature = "client")]
    pub fn set_client_ref(
        &mut self,
        client: Option<&mut deerpunk_engine_client::client_engine::ClientEngine>,
    ) {
        self.client_engine = client.map_or(std::ptr::null_mut(), |c| c as *mut _);
    }

    #[cfg(feature = "client")]
    pub fn set_resources_ref(
        &mut self,
        resources: Option<&deerpunk_engine_common::resource::ResourceManager>,
    ) {
        self.resources = resources.map_or(std::ptr::null(), |r| r as *const _);
    }

    #[cfg(feature = "client")]
    pub(crate) fn client_engine_mut(
        &self,
    ) -> Option<&mut deerpunk_engine_client::client_engine::ClientEngine> {
        if self.client_engine.is_null() {
            None
        } else {
            Some(unsafe { &mut *self.client_engine })
        }
    }

    #[cfg(feature = "client")]
    pub(crate) fn resources(&self) -> Option<&deerpunk_engine_common::resource::ResourceManager> {
        if self.resources.is_null() {
            None
        } else {
            Some(unsafe { &*self.resources })
        }
    }

    pub fn request_quit(&self) {
        self.request_quit_with_code(0);
    }

    /// Quit and exit the process with `code` (`quit <code>`); the code lives
    /// next to the flag so `Host` can apply it after the loop ends.
    pub fn request_quit_with_code(&self, code: u8) {
        self.quit_exit_code.store(code, Ordering::SeqCst);
        self.quit_requested.store(true, Ordering::SeqCst);
    }

    pub fn quit_requested(&self) -> bool {
        self.quit_requested.load(Ordering::SeqCst)
    }

    /// Exit code stored by the `quit [code]` command (0 unless a code was
    /// given and accepted).
    pub fn quit_exit_code(&self) -> u8 {
        self.quit_exit_code.load(Ordering::SeqCst)
    }

    /// Whether the console still has work to iterate (`--headless` keeps
    /// rendering full frames while this holds): queued command lines, a
    /// running `wait`, or a pending capture holding the stream.
    pub fn has_pending_work(&self) -> bool {
        !self.buffer.borrow().commands.is_empty()
            || self.wait_frames_left.get() > 0
            || self.capture_hold.get()
    }

    /// A capture was queued: freeze the rest of the line and the queue, like
    /// `wait` — the captured frame is the next rendered one, so nothing
    /// queued behind may change the scene before the file is written.
    pub(crate) fn hold_for_capture(&self) {
        self.capture_hold.set(true);
    }

    /// Host sync, once per loop iteration: the hold lasts exactly as long as
    /// a capture is pending (until the file is written or the capture is
    /// dropped).
    pub fn set_capture_hold(&self, held: bool) {
        self.capture_hold.set(held);
    }

    pub fn set_refs(&mut self, cvar: &CvarSystem, fs: &FileSystem) {
        self.cvar = cvar as *const CvarSystem;
        self.fs = fs as *const FileSystem;
    }

    /// Capture process argv for later `stuffcmds` (call before startup scripts).
    pub fn set_cmdline(&mut self, args: Vec<String>) {
        self.cmdline = args;
        self.stuffcmds_done.set(false);
    }

    fn cvar(&self) -> &CvarSystem {
        unsafe { &*self.cvar }
    }

    /// Cvar table for command handlers that read or flip cvars
    /// (e.g. `fp_toggle` on the command-pin panel's `fp_show`).
    pub fn cvar_sys(&self) -> &CvarSystem {
        self.cvar()
    }

    fn fs(&self) -> &FileSystem {
        unsafe { &*self.fs }
    }

    pub fn initialize(&mut self) {
        self.initialized = true;
        self.register_exec_command();
        self.register_echo_command();
        self.register_toggle_command();
        self.register_toggle_smart_command();
        self.register_stuffcmds_command();
        self.register_alias_commands();
        self.register_quit_command();
        #[cfg(feature = "client")]
        self.register_s_play_command();
        #[cfg(feature = "client")]
        self.register_voice_playfile_command();
        #[cfg(feature = "client")]
        self.register_reload_shaders_command();
    }

    #[cfg(feature = "client")]
    fn register_reload_shaders_command(&mut self) {
        self.register(CommandRegistration::new("reload_shaders").execute(|ctx| {
            let Some(client) = ctx.cmd.client_engine_mut() else {
                log::warn!("[reload_shaders] no client");
                return;
            };
            let Some(resources) = ctx.cmd.resources() else {
                log::warn!("[reload_shaders] no resources");
                return;
            };
            let dither = ctx
                .cmd
                .cvar()
                .get_string("r_dither")
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            match client.reload_shaders(resources, dither) {
                Ok(()) => log::info!("[reload_shaders] OK"),
                Err(e) => log::error!("[reload_shaders] {e}"),
            }
        }));
    }

    #[cfg(feature = "client")]
    fn register_s_play_command(&mut self) {
        self.register(CommandRegistration::new("s_play").execute(|ctx| {
            let event = ctx.args.join(" ");
            if event.is_empty() {
                log::info!("[s_play] usage: s_play <event_path> (e.g. event:/ambient/fan)");
                return;
            }
            let vol = ctx.cmd.cvar().get_f32_or("s_volume", 1.0);
            if let Some(client) = ctx.cmd.client_engine_mut() {
                client.set_audio_volume(vol);
                client.audio_play_2d(&event, vol, &[], 0);
            }
        }));
    }

    /// Local trusted WAV playback on this client's own voice path
    /// (`v1` outbox → server relay → local `read_pcm` consumers). The path is
    /// resolved against the process working directory (absolute paths pass
    /// through); nothing is uploaded — only Opus frames on the voice channel.
    /// Only reachable from this machine's console/stdin: there is no SVC that
    /// feeds remote text into the local command buffer.
    #[cfg(feature = "client")]
    fn register_voice_playfile_command(&mut self) {
        self.register(CommandRegistration::new("voice_playfile").execute(|ctx| {
            match ctx.args.as_slice() {
                ["stop"] => {
                    if let Some(voice) = ctx
                        .cmd
                        .client_engine_mut()
                        .and_then(|c| c.voice.as_mut())
                    {
                        voice.stop_file();
                        log::info!("[voice_playfile] stopped");
                    }
                }
                [path] => {
                    let Some(voice) = ctx
                        .cmd
                        .client_engine_mut()
                        .and_then(|c| c.voice.as_mut())
                    else {
                        log::warn!("[voice_playfile] no client audio");
                        return;
                    };
                    match voice.play_file(std::path::Path::new(path)) {
                        Ok(()) => log::info!("[voice_playfile] playing {path}"),
                        Err(e) => log::error!("[voice_playfile] {e}"),
                    }
                }
                _ => log::info!("[voice_playfile] usage: voice_playfile <path.wav|stop>"),
            }
        }));
    }

    /// `quit` exits with 0, `quit <code>` with that code (an integer from
    /// 0 to 255). Anything else prints usage and keeps the engine running.
    fn register_quit_command(&mut self) {
        self.register(CommandRegistration::new("quit").execute(|ctx| {
            ctx.cmd.quit_command(ctx.args);
        }));
    }

    fn quit_command(&self, args: Vec<&str>) -> QuitDecision {
        let decision = match args.as_slice() {
            [] => QuitDecision::Exit(0),
            [code] => match code.parse::<u8>() {
                Ok(code) => QuitDecision::Exit(code),
                Err(_) => QuitDecision::Usage,
            },
            _ => QuitDecision::Usage,
        };
        match decision {
            QuitDecision::Exit(code) => self.request_quit_with_code(code),
            QuitDecision::Usage => {
                log::warn!("[quit] usage: quit [code] — code is an integer from 0 to 255")
            }
        }
        decision
    }

    /// Quake/Xash: apply `+command args` from the process command line.
    /// Intended at the end of `.rc` / after configs; runs at most once.
    fn register_stuffcmds_command(&mut self) {
        self.register(CommandRegistration::new("stuffcmds").execute(|ctx| {
            ctx.cmd.exec_stuffcmds();
        }));
    }

    /// `alias`, `unalias`, `unaliasall` — session-only console macros.
    fn register_alias_commands(&mut self) {
        self.register(CommandRegistration::new("alias").execute(|ctx| {
            ctx.cmd.alias_command(ctx.args);
        }));
        self.register(CommandRegistration::new("unalias").execute(|ctx| {
            ctx.cmd.unalias_command(ctx.args);
        }));
        self.register(CommandRegistration::new("unaliasall").execute(|ctx| {
            let removed = ctx.cmd.aliases.borrow().len();
            ctx.cmd.aliases.borrow_mut().clear();
            log::info!("[alias] removed all aliases ({removed})");
        }));
    }

    /// `alias` lists all, `alias <name>` prints one, `alias <name> "<body>"`
    /// defines one. Bodies are stored verbatim (quotes stripped by the
    /// tokenizer) and expand inline when the name is called.
    fn alias_command(&self, args: Vec<&str>) {
        if args.is_empty() {
            let aliases = self.aliases.borrow();
            let mut names: Vec<&String> = aliases.keys().collect();
            names.sort();
            if names.is_empty() {
                log::info!("[alias] no aliases");
                return;
            }
            for name in names {
                log::info!("[alias] {} \"{}\"", name, aliases[name.as_str()]);
            }
            return;
        }
        let name = args[0];
        if args.len() == 1 {
            match self.aliases.borrow().get(name) {
                Some(body) => log::info!("[alias] \"{name}\" is \"{body}\""),
                None => log::info!("[alias] \"{name}\" is unknown"),
            }
            return;
        }
        if self.commands.contains_key(name) {
            log::error!("[alias] '{name}' is a console command — alias refused");
            return;
        }
        let body = args[1..].join(" ");
        self.aliases
            .borrow_mut()
            .insert(name.to_string(), body.clone());
        log::info!("[alias] '{name}' = \"{body}\"");
    }

    /// `unalias <name>`.
    fn unalias_command(&self, args: Vec<&str>) {
        let Some(name) = args.first() else {
            log::info!("Usage: unalias <name>");
            return;
        };
        if self.aliases.borrow_mut().remove(*name).is_some() {
            log::info!("[alias] removed \"{name}\"");
        } else {
            log::info!("[alias] \"{name}\" is unknown");
        }
    }

    /// Hold or release `stuffcmds`. While held a `stuffcmds` statement is a
    /// no-op and the argv stays queued (the host defers it past the client
    /// engine build so `+map` finds the client gamelib's commands).
    pub fn set_defer_stuffcmds(&self, defer: bool) {
        self.defer_stuffcmds.set(defer);
    }

    pub fn exec_stuffcmds(&self) {
        if self.defer_stuffcmds.get() {
            return;
        }
        if self.stuffcmds_done.get() {
            return;
        }
        self.stuffcmds_done.set(true);
        let cmds = collect_plus_commands(self.cmdline.iter().cloned());
        if cmds.is_empty() {
            return;
        }
        for c in &cmds {
            log::info!("[stuffcmds] {c}");
            self.add_command(c.clone());
        }
        self.process_buffer();
    }

    fn register_echo_command(&mut self) {
        self.register(CommandRegistration::new("echo").execute(
            |ctx: CommandExecutionContext<'_>| {
                if ctx.args.is_empty() {
                    println!();
                    log::info!("[echo]");
                } else {
                    let line = ctx.args.join(" ");
                    println!("{line}");
                    log::info!("[echo] {line}");
                }
            },
        ));
    }

    /// Flip a cvar between 0 and 1: `toggle <cvar>`.
    fn register_toggle_command(&mut self) {
        self.register(
            CommandRegistration::new("toggle")
                .execute(|ctx: CommandExecutionContext<'_>| {
                    let Some(name) = ctx.args.first().copied() else {
                        println!("Usage: toggle <cvar>");
                        return;
                    };
                    let name = strip_cfg_quotes(name);
                    if name.is_empty() {
                        println!("Usage: toggle <cvar>");
                        return;
                    }
                    let on = ctx.cmd.cvar().get_bool_or(name, false);
                    let next = if on { "0" } else { "1" };
                    if crate::cvar::set_cvar(ctx.cmd.cvar(), name, next) {
                        println!("toggle {name} = {next}");
                    }
                })
                .suggest(|line, ctx| suggest_cvar_names_at_arg(line, "toggle", 0, ctx.cvar)),
        );
    }

    /// Cycle integer cvar in `[min, max]`: `toggle_smart <min> <max> <cvar>`.
    /// Out of range / missing → `min`. Otherwise `cur+1`, wrap to `min` after `max`.
    fn register_toggle_smart_command(&mut self) {
        self.register(
            CommandRegistration::new("toggle_smart")
                .execute(|ctx: CommandExecutionContext<'_>| {
                    if ctx.args.len() < 3 {
                        println!("Usage: toggle_smart <min> <max> <cvar>");
                        return;
                    }
                    let Ok(min) = ctx.args[0].parse::<i32>() else {
                        println!("Usage: toggle_smart <min> <max> <cvar>");
                        return;
                    };
                    let Ok(max) = ctx.args[1].parse::<i32>() else {
                        println!("Usage: toggle_smart <min> <max> <cvar>");
                        return;
                    };
                    let name = strip_cfg_quotes(ctx.args[2]);
                    if name.is_empty() {
                        println!("Usage: toggle_smart <min> <max> <cvar>");
                        return;
                    }
                    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
                    let cur = ctx.cmd.cvar().get_f32(name).map(|v| v as i32);
                    let next = match cur {
                        Some(v) if (lo..=hi).contains(&v) => {
                            if v >= hi {
                                lo
                            } else {
                                v + 1
                            }
                        }
                        _ => lo,
                    };
                    let next_s = next.to_string();
                    if crate::cvar::set_cvar(ctx.cmd.cvar(), name, &next_s) {
                        println!("toggle_smart {name} = {next_s} (range {lo}..{hi})");
                    }
                })
                .suggest(|line, ctx| suggest_cvar_names_at_arg(line, "toggle_smart", 2, ctx.cvar)),
        );
    }

    fn register_exec_command(&mut self) {
        self.register(CommandRegistration::new("exec").execute(|ctx| {
            if ctx.args.is_empty() {
                println!("Usage: exec <filename>");
                return;
            }
            let filename = &ctx.args[0];
            ctx.cmd.exec_file(filename);
        }));
    }

    fn exec_file(&self, filename: &str) {
        println!("execing {}", filename);
        log::info!(target: "console", "execing {}", filename);
        self.exec_script_file(filename);
    }

    /// Run each non-comment line as a console command (binds, cvars, etc.).
    ///
    /// The lines go in front of what is already queued, so a file exec'd from
    /// a script runs at that point and the lines queued behind its `exec` —
    /// the overrides that follow `exec configs/video.cfg` in `gamedir.rc` —
    /// still run last.
    pub fn exec_script_file(&self, path: &str) {
        let resolved = if !self.fs.is_null() {
            self.fs().resolve_path(path)
        } else {
            Path::new(path).to_path_buf()
        };
        let content = match std::fs::read_to_string(&resolved) {
            Ok(c) => c,
            Err(err) => {
                println!("couldn't exec {}: {err}", resolved.display());
                log::warn!("[cmd] couldn't exec {}: {err}", resolved.display());
                return;
            }
        };
        if self.exec_depth.get() >= MAX_EXEC_DEPTH {
            log::warn!(
                "[cmd] exec {path} skipped: nested deeper than {MAX_EXEC_DEPTH} (a file exec'ing itself?)"
            );
            return;
        }
        self.exec_depth.set(self.exec_depth.get() + 1);
        {
            let mut buffer = self.buffer.borrow_mut();
            // Reversed, so pushing each line at the front keeps the file order.
            for line in content.lines().rev() {
                let line = line.trim();
                if line.is_empty() || line.starts_with("//") || line.starts_with('#') {
                    continue;
                }
                buffer.push_front(line.to_string());
            }
        }
        self.process_buffer();
        self.exec_depth.set(self.exec_depth.get() - 1);
    }

    pub fn register(&mut self, reg: CommandRegistration) {
        let (name, entry) = reg.into_entry();
        self.commands.insert(name, entry);
    }

    /// Tab-completion for the in-game console (full input lines).
    pub fn autocomplete(&self, line: &str, name_pool: &[String]) -> Vec<String> {
        let (completed, partial, _ends_ws) = split_for_completion(line);
        if completed.is_empty() {
            return filter_name_prefix(name_pool, &partial, MAX_COMPLETIONS);
        }

        let ctx = SuggestContext {
            cvar: self.cvar(),
            names: name_pool,
        };

        let cmd_name = &completed[0];
        if let Some(entry) = self.commands.get(cmd_name) {
            let from_cmd = (entry.suggest)(line, &ctx);
            if !from_cmd.is_empty() {
                return from_cmd;
            }
        }

        if completed.len() == 1 && self.cvar().contains(cmd_name) {
            let from_cvar = suggest_cvar_assignment(line, self.cvar());
            if !from_cvar.is_empty() {
                return from_cvar;
            }
        }

        Vec::new()
    }

    /// Sorted console command names (for in-game console autocomplete).
    pub fn command_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.commands.keys().cloned().collect();
        names.sort();
        names
    }

    pub fn shutdown(&mut self) {
        self.initialized = false;
        self.buffer.replace(CmdBuffer::new());
        // Aliases are session-only: never carried across sessions.
        self.aliases.replace(HashMap::new());
        self.wait_frames_left.set(0);
        self.capture_hold.set(false);
    }

    /// One game frame of the console clock, once per `Host::frame`: counts
    /// `wait` and the `after` hooks down. A frame stepped through the
    /// inspector counts exactly like a rendered one; the idle iterations of a
    /// paused loop do not count.
    pub fn advance_frame(&mut self) {
        if !self.initialized {
            return;
        }
        let left = self.wait_frames_left.get();
        self.wait_frames_left.set(left.saturating_sub(1));
        crate::hooks::global().advance_frame(self);
    }

    /// Service pass, every host loop iteration: fire the log hooks whose
    /// lines arrived, then run what the command buffer holds — unless a
    /// `wait` froze it. Idempotent per frame: running it twice changes
    /// nothing.
    pub fn tick(&mut self) {
        if !self.initialized {
            return;
        }
        crate::hooks::global().tick(self);
        self.process_buffer();
    }

    pub fn process_buffer(&self) {
        // Execute exactly the lines queued when the call started; lines
        // enqueued while they run wait for the next call (unchanged behavior).
        let budget = self.buffer.borrow().commands.len();
        for _ in 0..budget {
            // A `wait` or a pending capture froze the buffer: everything
            // behind it stays queued until the frame clock ticks the
            // countdown to zero / the host reports the capture gone.
            if self.wait_frames_left.get() > 0 || self.capture_hold.get() {
                return;
            }
            let command = self.buffer.borrow_mut().commands.pop_front();
            let Some(command) = command else {
                break;
            };
            self.execute_command(&command);
        }
    }

    pub fn add_command(&self, command: String) {
        self.buffer.borrow_mut().push_back(command);
    }

    #[methoddb::bind(name = "register")]
    pub fn api_register(&mut self, name: &str, callback: CmdCallback, user: *mut c_void) -> i32 {
        let name = name.trim();
        if name.is_empty() {
            log::error!("[cmd] register: empty name");
            return -1;
        }
        let dll = DllCmd { callback, user };
        let name_owned = name.to_string();
        log::info!("[cmd] registered gamelib command '{name_owned}'");
        self.register(CommandRegistration::new(name_owned).execute(
            move |ctx: CommandExecutionContext<'_>| {
                invoke_dll_cmd(&dll, &ctx.args);
            },
        ));
        0
    }

    #[methoddb::bind(name = "execute")]
    pub fn execute_command(&self, command_line: &str) {
        let statements = split_command_line(command_line);
        if statements.is_empty() {
            return;
        }
        self.run_statements(statements);
    }

    /// Run `;`-separated statements in order. An alias call expands its body
    /// inline into this sequence (so a `wait` inside the alias defers the
    /// caller's rest too — GoldSrc semantics); `wait` requeues everything
    /// still pending (rest of the line + buffered lines) and stops until
    /// [`CmdSystem::advance_frame`] has ticked the requested number of game frames.
    /// A command that queues a capture ([`CmdSystem::hold_for_capture`]) freezes
    /// the rest the same way, until the host reports the capture gone.
    fn run_statements(&self, statements: Vec<String>) {
        let mut queue: VecDeque<String> = statements.into_iter().collect();
        self.alias_expansions.set(ALIAS_MAX_EXPANSIONS);
        while !queue.is_empty() {
            if self.capture_hold.get() {
                self.requeue_rest(&queue);
                return;
            }
            let Some(statement) = queue.pop_front() else {
                break;
            };
            let statement = statement.trim();
            if statement.is_empty() {
                continue;
            }
            let tokens = self.tokenize(statement);
            let Some(command_name) = tokens.first().map(String::as_str) else {
                continue;
            };
            // Registered commands win over aliases (aliases cannot shadow
            // builtins or gamelib commands).
            if !self.commands.contains_key(command_name) {
                if let Some(body) = self.aliases.borrow().get(command_name).cloned() {
                    let left = self.alias_expansions.get();
                    if left == 0 {
                        log::error!(
                            "[alias] '{command_name}': expansion limit \
                             {ALIAS_MAX_EXPANSIONS} reached — stopping the \
                             sequence (recursion guard)"
                        );
                        return;
                    }
                    self.alias_expansions.set(left - 1);
                    for stmt in split_command_line(&body).into_iter().rev() {
                        queue.push_front(stmt);
                    }
                    continue;
                }
            }
            // `wait` is a statement-level builtin (it needs the rest of the
            // sequence, which command handlers cannot see). With nothing
            // pending it is a plain no-op.
            if command_name == "wait" && !self.commands.contains_key(command_name) {
                if self.begin_wait(&tokens, &queue) {
                    return;
                }
                continue;
            }
            self.execute_tokens(&tokens);
        }
    }

    /// Put the statements still pending from the current line ahead of the
    /// buffered commands (line order kept).
    fn requeue_rest(&self, rest: &VecDeque<String>) {
        let mut buffer = self.buffer.borrow_mut();
        for stmt in rest.iter().rev() {
            buffer.push_front(stmt.clone());
        }
    }

    /// The `wait` statement: requeue the rest of the current line ahead of
    /// the buffered commands and freeze the buffer for N game frames
    /// ([`CmdSystem::advance_frame`] counts down). Returns `false` when there is
    /// nothing pending (plain no-op) or N is 0.
    fn begin_wait(&self, tokens: &[String], rest: &VecDeque<String>) -> bool {
        let frames = tokens
            .get(1)
            .and_then(|f| f.parse::<u32>().ok())
            .unwrap_or(1);
        if frames == 0 {
            return false;
        }
        let pending_behind = !rest.is_empty() || {
            let buffer = self.buffer.borrow();
            !buffer.commands.is_empty()
        };
        if !pending_behind {
            return false;
        }
        self.requeue_rest(rest);
        self.wait_frames_left.set(frames);
        true
    }

    /// Dispatch one tokenized statement: registered command, else GoldSrc
    /// `name value` cvar set, else cvar query / unknown.
    fn execute_tokens(&self, tokens: &[String]) {
        let command_name = tokens[0].as_str();
        let args: Vec<&str> = tokens[1..].iter().map(|s| s.as_str()).collect();

        if let Some(entry) = self.commands.get(command_name) {
            (entry.execute)(CommandExecutionContext { cmd: self, args });
        } else if !args.is_empty() {
            // GoldSrc / Xash: `name value` sets silently (no echo).
            crate::cvar::set_cvar(self.cvar(), command_name, &args.join(" "));
        } else if args.is_empty() {
            if !self.cvar().print_query(command_name) {
                log::info!("Unknown command: {}", command_name);
            }
        }
    }

    pub fn exec_config_file(&self, path: &str) {
        let resolved = if !self.fs.is_null() {
            self.fs().resolve_path(path)
        } else {
            Path::new(path).to_path_buf()
        };
        let content = match std::fs::read_to_string(&resolved) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("[cfg] can't read {}: {err}", resolved.display());
                return;
            }
        };
        eprintln!("[cfg] executing {}", resolved.display());
        let mut executed = 0;
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with("//") || line.starts_with('#') {
                continue;
            }
            if let Some((name, value)) = line.split_once(char::is_whitespace) {
                let name = name.trim();
                let value = unescape_cfg(strip_cfg_quotes(value.trim()));
                if crate::cvar::set_cvar(self.cvar(), name, &value) {
                    executed += 1;
                }
            } else {
                eprintln!("[cfg] {path}: skipping malformed line: {line}");
            }
        }
        if executed > 0 {
            println!("[cfg] {path}: applied {executed} cvars");
        }
    }

    fn tokenize(&self, line: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut current = String::new();
        let mut in_quotes = false;
        // The current token was quoted (or escaped): an empty `""` still
        // yields an empty argument.
        let mut quoted = false;
        let mut chars = line.chars().peekable();
        while let Some(ch) = chars.next() {
            match ch {
                // `\"` / `\\` are the only escapes (written by `escape_cfg`);
                // any other backslash stays literal (Windows paths).
                '\\' if matches!(chars.peek(), Some('"') | Some('\\')) => {
                    current.push(chars.next().unwrap());
                    quoted = true;
                }
                '"' => {
                    if in_quotes {
                        if quoted {
                            tokens.push(current.clone());
                            current.clear();
                            quoted = false;
                        }
                        in_quotes = false;
                    } else {
                        in_quotes = true;
                        quoted = true;
                    }
                }
                ' ' | '\t' if !in_quotes => {
                    if !current.is_empty() || quoted {
                        tokens.push(current.clone());
                        current.clear();
                        quoted = false;
                    }
                }
                _ => {
                    current.push(ch);
                }
            }
        }
        if !current.is_empty() || quoted {
            tokens.push(current);
        }
        tokens
    }
}

impl Default for CmdSystem {
    fn default() -> Self {
        Self::new()
    }
}

/// Split a command line into `;`-separated statements. A `;` inside double
/// quotes does not separate (quotes are kept verbatim for the tokenizer).
/// Empty statements are dropped.
fn split_command_line(line: &str) -> Vec<String> {
    let mut statements = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    for ch in line.chars() {
        match ch {
            '"' => {
                in_quotes = !in_quotes;
                current.push(ch);
            }
            ';' if !in_quotes => {
                statements.push(std::mem::take(&mut current));
            }
            _ => current.push(ch),
        }
    }
    statements.push(current);
    statements
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Strip matching surrounding quotes from a cfg value (`"0.0.0.0"` → `0.0.0.0`).
fn strip_cfg_quotes(value: &str) -> &str {
    let v = value.trim();
    if v.len() >= 2 {
        let bytes = v.as_bytes();
        if (bytes[0] == b'"' && bytes[v.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[v.len() - 1] == b'\'')
        {
            return &v[1..v.len() - 1];
        }
    }
    v
}

/// Collect Quake-style `+cmd args` from argv.
/// A `+`/`-` token (not `+1` / `-1` numeric) starts/ends a statement.
pub fn collect_plus_commands<I: Iterator<Item = String>>(args: I) -> Vec<String> {
    let mut out = Vec::new();
    let mut pending: Option<Vec<String>> = None;
    for arg in args {
        if is_cmdline_switch(&arg, '+') {
            if let Some(parts) = pending.take() {
                out.push(parts.join(" "));
            }
            pending = Some(vec![arg[1..].to_string()]);
        } else if is_cmdline_switch(&arg, '-') {
            if let Some(parts) = pending.take() {
                out.push(parts.join(" "));
            }
        } else if let Some(parts) = pending.as_mut() {
            parts.push(arg);
        }
    }
    if let Some(parts) = pending.take() {
        out.push(parts.join(" "));
    }
    out
}

fn is_cmdline_switch(arg: &str, prefix: char) -> bool {
    let mut chars = arg.chars();
    if chars.next() != Some(prefix) {
        return false;
    }
    // Quake: `+1` / `-3` are not command switches.
    !matches!(chars.next(), Some('0'..='9'))
}

impl deerpunk_engine_common::console_cmd::ConsoleCmdSink for CmdSystem {
    fn cmd_names(&self) -> Vec<String> {
        self.command_names()
    }
    fn cmd_add(&self, command: String) {
        self.add_command(command);
    }
    fn cmd_process(&self) {
        self.process_buffer();
    }
    fn cmd_autocomplete(&self, line: &str, name_pool: &[String]) -> Vec<String> {
        self.autocomplete(line, name_pool)
    }
}

#[cfg(test)]
mod tests {
    use super::collect_plus_commands;
    use super::*;
    use std::sync::{Arc, Mutex};

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    /// Fresh command system with `frame()` enabled and live cvar/fs refs —
    /// unknown statements fall through to the cvar path.
    struct TestHost {
        cmd: CmdSystem,
        // `CmdSystem` holds raw pointers into these. `Box` keeps the
        // referents at a stable address while the struct moves.
        _cvar: Box<CvarSystem>,
        _fs: Box<FileSystem>,
    }

    fn test_cmd() -> TestHost {
        let cvar = Box::new(CvarSystem::new());
        let fs = Box::new(FileSystem::new());
        let mut cmd = CmdSystem::new();
        cmd.initialized = true;
        cmd.register_alias_commands();
        cmd.set_refs(&cvar, &fs);
        TestHost {
            cmd,
            _cvar: cvar,
            _fs: fs,
        }
    }

    impl std::ops::Deref for TestHost {
        type Target = CmdSystem;

        fn deref(&self) -> &CmdSystem {
            &self.cmd
        }
    }

    impl std::ops::DerefMut for TestHost {
        fn deref_mut(&mut self) -> &mut CmdSystem {
            &mut self.cmd
        }
    }

    /// `mark <tag>` — records tags in order, for sequence assertions.
    fn register_mark(cmd: &mut CmdSystem, log: &Arc<Mutex<Vec<String>>>) {
        let log = Arc::clone(log);
        cmd.register(CommandRegistration::new("mark").execute(move |ctx| {
            log.lock().unwrap().push(ctx.args.join(" "));
        }));
    }

    /// One game frame of the console: the frame clock, then the service pass.
    fn run_frame(cmd: &mut CmdSystem) {
        cmd.advance_frame();
        cmd.tick();
    }

    #[test]
    fn splits_statements_on_semicolons_outside_quotes() {
        assert_eq!(split_command_line("a; b; c"), vec!["a", "b", "c"]);
        assert_eq!(split_command_line("a;; ; b"), vec!["a", "b"]);
        assert_eq!(
            split_command_line("mark \"x; y\"; mark z"),
            vec!["mark \"x; y\"", "mark z"]
        );
        assert!(split_command_line("  ;;  ").is_empty());
        assert!(split_command_line("").is_empty());
    }

    #[test]
    fn quoted_semicolon_stays_one_command() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        cmd.execute_command("mark \"a;b\"; mark c");
        assert_eq!(*log.lock().unwrap(), vec!["a;b", "c"]);
    }
    #[test]
    fn tokenizer_keeps_quoted_args_intact() {
        assert_eq!(
            test_cmd().tokenize("mark \"Big World\" 42"),
            args(&["mark", "Big World", "42"])
        );
    }

    /// Empty quoted values survive as empty arguments, and config-written
    /// escapes (`\"`, `\\`) read back as literals.
    #[test]
    fn tokenizer_keeps_empty_and_escaped_args() {
        assert_eq!(test_cmd().tokenize("mark \"\" x"), args(&["mark", "", "x"]));
        assert_eq!(
            test_cmd().tokenize("mark \"a\\\"b\" \"c\\\\d\""),
            args(&["mark", "a\"b", "c\\d"])
        );
    }

    /// A backslash that does not start an escape pair stays literal
    /// (Windows paths typed without quoting).
    #[test]
    fn tokenizer_keeps_literal_backslashes() {
        assert_eq!(
            test_cmd().tokenize("mark C:\\maps\\x"),
            args(&["mark", "C:\\maps\\x"])
        );
    }

    #[test]
    fn wait_defers_rest_of_line_and_queued_commands() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        cmd.add_command("mark queued".to_string());
        cmd.execute_command("mark first; wait 2; mark second");
        assert_eq!(*log.lock().unwrap(), vec!["first"]);
        // One game frame per call; the countdown starts with the first frame
        // after `wait` ran.
        run_frame(&mut cmd);
        assert_eq!(*log.lock().unwrap(), vec!["first"]);
        run_frame(&mut cmd);
        // Rest of the line first, then the command queued behind it.
        assert_eq!(*log.lock().unwrap(), vec!["first", "second", "queued"]);
    }

    #[test]
    fn wait_from_direct_execute_command_resumes_on_frame() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        cmd.execute_command("mark a; wait; mark b");
        assert_eq!(*log.lock().unwrap(), vec!["a"]);
        run_frame(&mut cmd);
        assert_eq!(*log.lock().unwrap(), vec!["a", "b"]);
    }

    #[test]
    fn wait_without_pending_is_a_noop() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        cmd.execute_command("wait");
        cmd.execute_command("wait 5");
        // Nothing was frozen: queued lines still run on the next process call.
        cmd.add_command("mark x".to_string());
        cmd.process_buffer();
        assert_eq!(*log.lock().unwrap(), vec!["x"]);
    }

    /// `snap` stands in for `shot` / `screenshot`: it queues nothing, only
    /// raises the capture hold the real commands raise once queued.
    fn register_snap(cmd: &mut CmdSystem, log: &Arc<Mutex<Vec<String>>>) {
        let log = Arc::clone(log);
        cmd.register(CommandRegistration::new("snap").execute(move |ctx| {
            log.lock().unwrap().push("snap".to_string());
            ctx.cmd.hold_for_capture();
        }));
    }

    #[test]
    fn capture_hold_freezes_rest_of_line_and_queue() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        register_snap(&mut cmd, &log);
        cmd.add_command("mark queued".to_string());
        cmd.execute_command("mark first; snap; mark second");
        assert_eq!(*log.lock().unwrap(), vec!["first", "snap"]);
        // Frames tick, the hold stays: nothing behind the capture runs, and
        // the hold alone is console work.
        run_frame(&mut cmd);
        run_frame(&mut cmd);
        assert_eq!(*log.lock().unwrap(), vec!["first", "snap"]);
        assert!(cmd.has_pending_work());
        // The host reports the file written: the rest resumes in order.
        cmd.set_capture_hold(false);
        cmd.process_buffer();
        assert_eq!(
            *log.lock().unwrap(),
            vec!["first", "snap", "second", "queued"]
        );
        assert!(!cmd.has_pending_work());
    }

    #[test]
    fn capture_hold_requeues_a_whole_line() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        cmd.set_capture_hold(true);
        cmd.execute_command("mark a; mark b");
        assert!(log.lock().unwrap().is_empty());
        assert!(cmd.has_pending_work(), "a held line is console work");
        cmd.set_capture_hold(false);
        cmd.process_buffer();
        assert_eq!(*log.lock().unwrap(), vec!["a", "b"]);
    }

    #[test]
    fn long_chains_are_never_truncated() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        // A headless check queues hundreds of statements behind a `wait`;
        // the old 256-line ring dropped the tail of such a chain silently.
        let mut line = String::from("mark first; wait");
        for i in 0..600 {
            line.push_str(&format!("; mark s{i}"));
        }
        line.push_str("; mark last");
        cmd.execute_command(&line);
        assert_eq!(*log.lock().unwrap(), vec!["first"]);
        run_frame(&mut cmd);
        let log = log.lock().unwrap();
        assert_eq!(log.len(), 602);
        assert_eq!(log[1], "s0");
        assert_eq!(log[600], "s599");
        assert_eq!(log[601], "last");
    }

    #[test]
    fn alias_body_shares_callers_wait_window() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        cmd.execute_command("alias step \"mark s1; wait 1; mark s2\"");
        cmd.execute_command("mark caller; step; mark after");
        assert_eq!(*log.lock().unwrap(), vec!["caller", "s1"]);
        run_frame(&mut cmd);
        assert_eq!(*log.lock().unwrap(), vec!["caller", "s1", "s2", "after"]);
    }

    #[test]
    fn alias_recursion_is_guarded() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        cmd.execute_command("alias loop1 \"mark z; loop1\"");
        cmd.execute_command("loop1");
        assert_eq!(log.lock().unwrap().len(), ALIAS_MAX_EXPANSIONS as usize);
        // Mutual recursion terminates too, and the console stays usable.
        cmd.execute_command("alias ping \"pong\"");
        cmd.execute_command("alias pong \"ping\"");
        cmd.execute_command("ping");
        cmd.execute_command("mark done");
        assert_eq!(*log.lock().unwrap().last().unwrap(), "done");
    }

    #[test]
    fn alias_lifecycle_commands() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        cmd.execute_command("alias intro \"mark hi; mark yo\"");
        cmd.execute_command("alias");
        cmd.execute_command("alias intro");
        cmd.execute_command("intro");
        assert_eq!(*log.lock().unwrap(), vec!["hi", "yo"]);
        // After `unalias` the call no longer expands.
        cmd.execute_command("unalias intro");
        cmd.execute_command("intro");
        assert_eq!(*log.lock().unwrap(), vec!["hi", "yo"]);
    }

    #[test]
    fn alias_cannot_shadow_a_registered_command() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        cmd.execute_command("alias mark \"echo nope\"");
        cmd.execute_command("mark ok");
        assert_eq!(*log.lock().unwrap(), vec!["ok"]);
    }

    #[test]
    fn collects_plus_commands() {
        assert_eq!(
            collect_plus_commands(args(&["+ai_enabled", "0", "+ecs_showsystems", "1"]).into_iter()),
            vec!["ai_enabled 0".to_string(), "ecs_showsystems 1".to_string()]
        );
    }

    #[test]
    fn collects_single_arg_command() {
        assert_eq!(
            collect_plus_commands(args(&["+ai_enabled", "0"]).into_iter()),
            vec!["ai_enabled 0".to_string()]
        );
    }

    #[test]
    fn ignores_args_without_plus_prefix() {
        assert_eq!(
            collect_plus_commands(
                args(&["--features", "window", "+toggle", "show_hud"]).into_iter()
            ),
            vec!["toggle show_hud".to_string()]
        );
    }

    #[test]
    fn dash_terminates_plus_args() {
        assert_eq!(
            collect_plus_commands(
                args(&["+map", "school", "-dev", "3", "+disconnect"]).into_iter()
            ),
            vec!["map school".to_string(), "disconnect".to_string()]
        );
    }

    #[test]
    fn numeric_plus_is_not_a_command() {
        assert_eq!(
            collect_plus_commands(args(&["+map", "c1a0", "+1", "ignored"]).into_iter()),
            vec!["map c1a0 +1 ignored".to_string()]
        );
    }

    #[test]
    fn maxplayers_rejects_invalid_console_values_without_changing_the_setting() {
        let cmd = test_cmd();
        cmd.cvar().ensure_initialized();
        assert_eq!(
            cmd.cvar().get_usize("maxplayers"),
            Some(if cfg!(feature = "client") { 1 } else { 16 })
        );
        for valid in [1, 16] {
            cmd.execute_command(&format!("maxplayers {valid}"));
            assert_eq!(cmd.cvar().get_usize("maxplayers"), Some(valid));
            for invalid in ["0", "17", "-1", "2.5", "NaN", "abc", "1 2", "4294967296"] {
                cmd.execute_command(&format!("maxplayers {invalid}"));
                assert_eq!(
                    cmd.cvar().get_usize("maxplayers"),
                    Some(valid),
                    "accepted invalid maxplayers: {invalid}"
                );
            }
        }
    }

    #[test]
    fn startup_config_and_buffer_order_determine_each_map_capacity() {
        let dir = std::env::temp_dir().join(format!("deerpunk_maxplayers_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("autoexec.cfg");
        std::fs::write(&config, "maxplayers \"6\"\n").unwrap();

        let mut cmd = test_cmd();
        cmd.cvar().ensure_initialized();
        let (tx, rx) = crossbeam_channel::unbounded();
        cmd.register(CommandRegistration::new("map").execute(move |ctx| {
            let start =
                crate::server_thread::MapStart::new(ctx.cmd.cvar(), ctx.args[0], -1).unwrap();
            tx.send(start).unwrap();
        }));
        cmd.exec_script_file(config.to_str().unwrap());
        let _ = std::fs::remove_dir_all(dir);

        cmd.set_cmdline(args(&[
            "+map",
            "first",
            "+maxplayers",
            "3",
            "+map",
            "second",
        ]));
        cmd.exec_stuffcmds();
        cmd.add_command("maxplayers 1; map third; maxplayers 16".to_owned());
        cmd.process_buffer();

        let starts: Vec<_> = rx
            .try_iter()
            .map(|start| (start.world, start.max_players))
            .collect();
        assert_eq!(
            starts,
            [
                ("first".to_owned(), 6),
                ("second".to_owned(), 3),
                ("third".to_owned(), 1),
            ]
        );
        assert_eq!(cmd.cvar().get_usize("maxplayers"), Some(16));
    }

    #[test]
    fn exec_runs_the_file_at_the_point_of_the_exec() {
        // The lines queued behind an `exec` (the overrides that follow
        // `exec configs/video.cfg` in `gamedir.rc`) must run after the file.
        let dir = std::env::temp_dir().join(format!("deerpunk_cmd_exec_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let inner = dir.join("inner.cfg");
        std::fs::write(&inner, "mark inner 1\n// comment\nmark inner 2\n").unwrap();
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        cmd.register_exec_command();
        cmd.add_command(format!("exec {}", inner.display()));
        cmd.add_command("mark after".to_string());
        cmd.process_buffer();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(*log.lock().unwrap(), vec!["inner 1", "inner 2", "after"]);
    }

    #[test]
    fn exec_of_a_file_that_execs_itself_stops() {
        let dir = std::env::temp_dir().join(format!("deerpunk_cmd_loop_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("loop.cfg");
        std::fs::write(&path, format!("exec {}\n", path.display())).unwrap();
        let mut cmd = test_cmd();
        cmd.register_exec_command();
        cmd.add_command(format!("exec {}", path.display()));
        // Returns instead of recursing until the stack overflows.
        cmd.process_buffer();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deferred_stuffcmds_runs_its_argv_after_release() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        cmd.register_stuffcmds_command();
        cmd.set_cmdline(vec!["+mark".into(), "after".into()]);
        // Held: a `stuffcmds` statement must not consume the argv.
        cmd.set_defer_stuffcmds(true);
        cmd.execute_command("stuffcmds");
        assert!(log.lock().unwrap().is_empty());
        // Released: the argv still runs (the client gamelib has registered `mark`).
        cmd.set_defer_stuffcmds(false);
        cmd.exec_stuffcmds();
        assert_eq!(*log.lock().unwrap(), vec!["after"]);
    }

    #[test]
    fn quit_without_argument_exits_with_zero() {
        let mut cmd = test_cmd();
        cmd.register_quit_command();
        cmd.execute_command("quit");
        assert!(cmd.quit_requested());
        assert_eq!(cmd.quit_exit_code(), 0);
    }

    #[test]
    fn quit_stores_the_requested_exit_code() {
        let mut cmd = test_cmd();
        cmd.register_quit_command();
        cmd.execute_command("quit 3");
        assert!(cmd.quit_requested());
        assert_eq!(cmd.quit_exit_code(), 3);
    }

    #[test]
    fn quit_rejects_bad_input_and_keeps_running() {
        let mut cmd = test_cmd();
        cmd.register_quit_command();
        for args in [vec!["abc"], vec!["300"], vec!["1", "2"]] {
            assert_eq!(
                cmd.quit_command(args.clone()),
                QuitDecision::Usage,
                "`quit {:?}` (non-number, out of 0-255 range, or two arguments) prints usage",
                args
            );
            assert!(!cmd.quit_requested(), "`quit {:?}` must not quit", args);
            assert_eq!(cmd.quit_exit_code(), 0);
        }
        // The same through the real tokenizer.
        cmd.execute_command("quit abc");
        assert!(!cmd.quit_requested());
    }

    #[test]
    fn pending_work_tracks_buffer_and_wait() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cmd = test_cmd();
        register_mark(&mut cmd, &log);
        // Empty buffer without a `wait` and without hooks: no work.
        assert!(!cmd.has_pending_work());
        // Queued lines are work.
        cmd.add_command("mark queued".to_string());
        assert!(cmd.has_pending_work());
        cmd.process_buffer();
        assert!(!cmd.has_pending_work());
        // A running `wait` is work even with an empty buffer.
        cmd.execute_command("wait 2; mark later");
        assert!(cmd.has_pending_work());
        run_frame(&mut cmd);
        assert!(cmd.has_pending_work());
        run_frame(&mut cmd);
        assert!(!cmd.has_pending_work(), "wait expired after 2 frames");
        assert_eq!(*log.lock().unwrap(), vec!["queued", "later"]);
    }
}
