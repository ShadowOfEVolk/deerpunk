use std::path::{Path, PathBuf};

use log::LevelFilter;

/// Paths passed on the command line; every flag takes one value except
/// `--headless`.
struct LaunchArgs {
    gamedir: Option<PathBuf>,
    svlib: Option<PathBuf>,
    cllib: Option<PathBuf>,
    /// `--inspector-port <u16>`: forces `sv_inspector_port` (0 = disabled).
    inspector_port: Option<u16>,
    /// `--inspector-host <addr>`: forces `sv_inspector_host`.
    inspector_host: Option<String>,
    /// `--headless`: create the window hidden (`DEERPUNK_HEADLESS=1`); the
    /// frame loop starts paused — frames run while the console has work
    /// (queued lines, a `wait`, hooks) or on the inspector's `frame.step`.
    headless: bool,
}

/// Hand-rolled parser for `--gamedir`, `--svlib`, `--cllib`, `--inspector-port`,
/// `--inspector-host` and the valueless `--headless`.
///
/// Unknown flags and flags missing a following value are collected instead of
/// rejected so they can be reported once logging is initialized (parsing runs
/// before that).
///
/// Quake-style `+cmd args ...` sequences are skipped silently: the host
/// captures the raw argv itself (`CmdSystem::set_cmdline`) and replays them
/// via the `stuffcmds` console command after config exec.
fn parse_args(argv: &[String]) -> (LaunchArgs, Vec<String>) {
    let mut launch = LaunchArgs {
        gamedir: None,
        svlib: None,
        cllib: None,
        inspector_port: None,
        inspector_host: None,
        headless: false,
    };
    let mut problems: Vec<String> = Vec::new();
    let mut i = 0;
    while i < argv.len() {
        let arg = &argv[i];
        i += 1;
        if arg.starts_with('+') {
            // Consume the command's arguments; the next `+cmd` or `--flag`
            // starts a new sequence (same boundaries the host uses).
            while argv
                .get(i)
                .is_some_and(|a| !a.starts_with('+') && !a.starts_with("--"))
            {
                i += 1;
            }
            continue;
        }
        if !arg.starts_with("--") || arg.len() <= 2 {
            // Non-flag token is not part of any known invocation shape.
            problems.push(format!("unexpected argument: {}", arg));
            continue;
        }
        let name = &arg[2..];
        // `--headless` takes no value.
        if name == "headless" {
            launch.headless = true;
            continue;
        }
        // Inspector flags carry string values (not paths); port validated here.
        if name == "inspector-port" || name == "inspector-host" {
            match argv.get(i) {
                Some(v) => {
                    i += 1;
                    if name == "inspector-host" {
                        launch.inspector_host = Some(v.clone());
                    } else {
                        match v.parse::<u16>() {
                            Ok(port) => launch.inspector_port = Some(port),
                            Err(_) => problems.push(format!(
                                "invalid value for --inspector-port: {v} (expected 0-65535)"
                            )),
                        }
                    }
                }
                None => problems.push(format!("--{} requires a value", name)),
            }
            continue;
        }
        // Borrow only the field matching the flag; arms are disjoint fields.
        let flag = match name {
            "gamedir" => &mut launch.gamedir,
            "svlib" => &mut launch.svlib,
            "cllib" => &mut launch.cllib,
            _ => {
                problems.push(format!("unknown flag: --{}", name));
                continue;
            }
        };
        // Last occurrence wins if a flag repeats.
        match argv.get(i) {
            Some(v) => {
                i += 1;
                *flag = Some(PathBuf::from(v));
            }
            None => problems.push(format!("--{} requires a value", name)),
        }
    }
    (launch, problems)
}

/// Always-on per-domain allocation accounting (see `deerpunk_engine_common::mem`).
#[global_allocator]
static ALLOC: deerpunk_engine_common::mem::CountingAllocator =
    deerpunk_engine_common::mem::CountingAllocator;

fn main() {
    // Everything on this thread before the server/audio threads spawn belongs to
    // the client domain.
    deerpunk_engine_common::mem::set_thread_domain(deerpunk_engine_common::mem::Domain::Client);
    // Tag allocations the resource loaders make as assets. Installed here
    // because `engine-resource` sits below `engine-common` and cannot reach
    // `mem` directly.
    deerpunk_engine_common::resource::set_load_scope_hook(|| -> Box<dyn std::any::Any> {
        Box::new(deerpunk_engine_common::mem::domain_scope(
            deerpunk_engine_common::mem::Domain::Assets,
        ))
    });

    let argv: Vec<String> = std::env::args().skip(1).collect();
    let (cli, arg_problems) = parse_args(&argv);
    let engine_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let launch_cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let gamedir = resolve_gamedir(cli.gamedir.as_deref(), &launch_cwd, &engine_root);

    // Run from the game's own directory (Xash-style): engine-relative paths
    // such as `maps/` must resolve inside the game folder, not the engine repo.
    let gamedir = match std::path::absolute(&gamedir) {
        Ok(p) => p,
        Err(_) => gamedir,
    };
    if let Err(e) = std::env::set_current_dir(&gamedir) {
        eprintln!("[deerpunk] chdir {} failed: {e}", gamedir.display());
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    let log_dir = gamedir.join("logs");
    // Console/file log level: DEERPUNK_LOG (trace/debug/info/...), info by
    // default. Trace is for renderer/network deep-dives (update_texture,
    // replication packets).
    let console_level = std::env::var("DEERPUNK_LOG")
        .ok()
        .and_then(|v| v.parse::<LevelFilter>().ok())
        .unwrap_or(LevelFilter::Info);
    deerpunk_engine_common::logger::init(console_level, &log_dir)
        .expect("failed to init logger");

    for problem in &arg_problems {
        log::warn!("{}", problem);
    }

    log::info!(
        "main() starting, cwd={}, engine_root={}, gamedir={}, log={}",
        cwd.display(),
        engine_root.display(),
        gamedir.display(),
        log_dir.join("latest.log").display()
    );

    // Shaders live with the game (`{gamedir}/shaders`), not in the engine repo.
    if std::env::var_os("SHADER_DIR").is_none() {
        let shaders = gamedir.join("shaders");
        if shaders.is_dir() {
            std::env::set_var("SHADER_DIR", &shaders);
            log::info!("SHADER_DIR={}", shaders.display());
        } else {
            log::warn!("no shaders dir at {}", shaders.display());
        }
    }

    // `--headless`: read by the client engine's `App::new` (hidden SDL window,
    // created after the configs) and `Host::new` (starts paused; frames run
    // while the console has work or on the inspector's `frame.step`).
    if cli.headless {
        std::env::set_var("DEERPUNK_HEADLESS", "1");
        log::info!("headless: window hidden; frames run while the console has work");
    }

    let mut host = deerpunk_engine_host::Host::new();
    host.initialize(&gamedir);

    // The command line binds the inspector for this run; the `sv_inspector_*`
    // cvars stay as the configs set them (see `Host::set_cli_inspector`).
    if let Some(port) = cli.inspector_port {
        log::info!("CLI inspector port={port}");
    }
    if let Some(addr) = &cli.inspector_host {
        log::info!("CLI inspector host={addr}");
    }
    host.set_cli_inspector(cli.inspector_port, cli.inspector_host.clone());

    let client_dll = resolve_client_dll(cli.cllib.as_deref(), &cwd, &gamedir, &engine_root);
    log::info!("CLIENT_DLL={}", client_dll.display());
    // Loaded by the host once the client engine exists, i.e. after the startup
    // configs have fixed the `r_wgpu_*` instance flags.
    host.set_client_dll_path(client_dll.to_string_lossy().into_owned());

    let server_dll = resolve_server_dll(cli.svlib.as_deref(), &cwd, &gamedir, &engine_root);
    log::info!("SERVER_DLL={}", server_dll.display());
    host.load_server_dll(&server_dll.to_string_lossy());

    // The startup configs run during the server gamelib handshake; the client
    // engine is built right after them.
    host.wait_client_ready();

    host.run();

    // `quit <code>`: the process exits with the stored code; every other
    // exit path (window closed, plain `quit`) stays 0.
    let quit_code = host.quit_exit_code();
    if quit_code != 0 {
        std::process::exit(quit_code.into());
    }
}

/// Resolution priority: CLI `--gamedir` > env `GAMEDIR` > cwd heuristics
/// (configs/dlls dirs) > example gamedir > cwd.
fn resolve_gamedir(override_dir: Option<&Path>, cwd: &Path, engine_root: &Path) -> PathBuf {
    if let Some(p) = override_dir {
        return p.to_path_buf();
    }
    if let Ok(g) = std::env::var("GAMEDIR") {
        return PathBuf::from(g);
    }
    // Launch from game repo (tanks/): cwd itself is the gamedir.
    if cwd.join("configs").is_dir() || cwd.join("dlls").is_dir() {
        return cwd.to_path_buf();
    }
    // Launch from deerpunk repo: example gamedir.
    let example = engine_root.join("examples/deathmatch/gamedir");
    if example.is_dir() {
        return example;
    }
    cwd.to_path_buf()
}

/// Resolution priority: CLI `--svlib` > env `SERVER_DLL` > candidate list.
fn resolve_server_dll(
    override_path: Option<&Path>,
    cwd: &Path,
    gamedir: &Path,
    engine_root: &Path,
) -> PathBuf {
    if let Some(p) = override_path {
        return p.to_path_buf();
    }
    if let Ok(p) = std::env::var("SERVER_DLL") {
        return PathBuf::from(p);
    }
    let candidates = [
        gamedir.join("dlls/server/darkdemo_amd64.dll"),
        cwd.join("dlls/server/darkdemo_amd64.dll"),
        cwd.join("dlls/server.dll"),
        gamedir.join("dlls/server.dll"),
        engine_root.join("dlls/server.dll"),
    ];
    for c in &candidates {
        if c.is_file() {
            return c.clone();
        }
    }
    candidates[0].clone()
}

/// Resolution priority: CLI `--cllib` > env `CLIENT_DLL` > candidate list.
fn resolve_client_dll(
    override_path: Option<&Path>,
    cwd: &Path,
    gamedir: &Path,
    engine_root: &Path,
) -> PathBuf {
    if let Some(p) = override_path {
        return p.to_path_buf();
    }
    if let Ok(p) = std::env::var("CLIENT_DLL") {
        return PathBuf::from(p);
    }
    let candidates = [
        gamedir.join("dlls/client/client_amd64.dll"),
        cwd.join("dlls/client/client_amd64.dll"),
        gamedir.join("dlls/client.dll"),
        cwd.join("dlls/client.dll"),
        engine_root.join("dlls/client.dll"),
    ];
    for c in &candidates {
        if c.is_file() {
            return c.clone();
        }
    }
    candidates[0].clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn headless_flag_takes_no_value() {
        let (launch, problems) = parse_args(&args(&["--headless"]));
        assert!(problems.is_empty());
        assert!(launch.headless);
    }

    #[test]
    fn headless_does_not_eat_the_next_flag() {
        // `--headless` consumes nothing, so a following flag stays intact.
        let (launch, problems) = parse_args(&args(&[
            "--headless",
            "--inspector-port",
            "9123",
            "--gamedir",
            "/tmp/game",
        ]));
        assert!(problems.is_empty(), "unexpected problems: {problems:?}");
        assert!(launch.headless);
        assert_eq!(launch.inspector_port, Some(9123));
        assert_eq!(launch.gamedir, Some(PathBuf::from("/tmp/game")));
    }

    #[test]
    fn headless_defaults_to_false() {
        let (launch, problems) = parse_args(&args(&["--gamedir", "/tmp/game"]));
        assert!(problems.is_empty());
        assert!(!launch.headless);
    }

    #[test]
    fn unknown_flags_are_reported() {
        // A removed or misspelled flag is reported, not silently ignored —
        // a stale launch line must not look like a healthy run.
        let (launch, problems) = parse_args(&args(&["--script", "whatever"]));
        assert!(!launch.headless);
        assert_eq!(
            problems,
            vec![
                "unknown flag: --script".to_string(),
                "unexpected argument: whatever".to_string(),
            ]
        );
        let (_, problems) = parse_args(&args(&["--script"]));
        assert_eq!(problems, vec!["unknown flag: --script".to_string()]);
    }
}
