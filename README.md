# deerpunk

Modular game engine: authoritative server simulation, client-side rendering, MethodDB API for game libraries.

## Documentation

Start here: **[docs/README.md](docs/README.md)**

| Guide | Topic |
|-------|--------|
| [docs/api.md](docs/api.md) | MethodDB (`v1:*`) — methods, source files, scopes |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Host, client/server, frame loop |
| [docs/network.md](docs/network.md) | Packets, replication, user messages |
| [docs/assets.md](docs/assets.md) | gamedir, materials, meshes |
| [docs/renderer.md](docs/renderer.md) | Renderer stages, culling, mesh memory |

## Building a game

1. Create a **game library** (`cdylib`) with `server_init` / `server_frame` (and client exports if you ship a windowed client).
2. Link **`deerpunk_engine_api`** or the SDK crate — resolve engine services only through MethodDB names documented in [docs/api.md](docs/api.md).
3. Point the executable at your **`gamedir`** (configs, shaders, materials, datapacks).
4. Register console commands and cvars in init; drive simulation from `server_frame`.

## Repository layout

```text
crates/engine-host/      Host + MethodDB
crates/engine-client/    Window, extract, audio hook
crates/engine-server/    Server simulation glue
crates/engine-renderer/  wgpu render graph
crates/engine-api/       Safe API for game DLLs
crates/engine-network/   Wire protocol
```

Game projects typically live in a separate repository and depend on engine paths or published crates.

## Running

Build the `deerpunk` binary from this repo, set `gamedir` to your game content directory, and place the compiled game library where the host expects (`dlls/` or paths in your game’s launcher config).

See your game project for exact launch arguments and library names.

## Driving the engine from tools

The binary starts on its own: an `@executable_path` rpath finds the bundled
SDL2 next to it in `target/<profile>`. `--headless` keeps the window hidden
and starts with the frame loop paused — frames run only on request — which is
how agents and CI run the engine without a display.

Control goes over the inspector (WebSocket, `sv_inspector_host` /
`sv_inspector_port`, default `127.0.0.1:9000`, JSON-RPC 2.0). The methods and
their replies are specified in the `engine-inspector-protocol` crate doc:

| Method | Does |
|--------|-------|
| `cmd.execute { line }` | Runs one console command line; returns the log lines appended while it ran. |
| `frame.step { frames, capture, ui, name, inline, max_width }` | Advances `frames` frames rendered offscreen — the swapchain is neither acquired nor presented, so it works with the window hidden, minimized or behind a locked screen — and returns the last frame as PNG on request. Pauses the loop. |
| `frame.resume { }` | Back to the normal frame loop. |
| `log.tail { since, max_lines }` | Newest lines of the engine log ring. |

`deerpunk-studio`'s `deerpunk-mcp` server exposes the collections and these
methods as MCP tools (`inspector_status`, `collections_list`, `collection_items`,
`collection_item_get`, `console_cmd`, `frame_step`, `frame_resume`, `screenshot`,
`log_tail`).

### Script mode: one invocation, no inspector

For agent/CI checks that don't need an interactive session, `--script` (or
`--script-file`) runs a whole check in a single process invocation and exits —
no inspector client, no waiting on the inspector port:

```sh
deerpunk --headless --script "<statements separated by ;>" \
  --gamedir … --cllib … --svlib …
```

`--script-file <path>` reads the same statements from a file (`;`-separated,
`//` comments to end of line allowed). Script mode implies `--headless`: the
window stays hidden and frames render offscreen at a fixed dt = 1/60, as fast
as the GPU allows. Statements run in order, each finishing before the next
starts; the process exits when the last statement finishes (exit code 0; a
failed statement or an exhausted wait exits non-zero and prints
`script: FAILED at <statement>: <reason>`). `quit` is implicit after the last
statement; an explicit `quit` console command still works and stays a success.

Statements:

| Statement | Does |
|-----------|------|
| `wait_frames N` | Runs N frames. |
| `wait_log "<substring>" [N]` | Runs frames until a log line contains the substring (quotes optional for single tokens). The frame budget defaults to 6000; running out fails the script. |
| `shot <file.png>` | Offscreen capture of the next frame at native resolution, without UI. |
| `shot_ui <file.png>` | Same, with HUD/menu (post-UI copy). |
| anything else | A console command line, executed verbatim (`test bistro`, `cam 2 0 1.7 -55 8`, `r_occlusion 0`, `map test` …). An unknown command fails the script. |

Progress prints one line per statement to stdout (`script: shot /tmp/a.png
1280x720`, `script: wait_log "loaded" 42 frames`, `script: cmd "test bistro"`)
and a final `script: done in <s>s`. Capture reuses the inspector `frame.step`
readback path; file paths are absolute or relative to the cwd the process was
launched from. The script starts once `gamedir.rc` has executed and the client
gamelib is loaded, so gamelib-registered commands work immediately. Parse
errors (`--script` text, missing `--script-file`) exit with code 2 before the
engine starts.

```sh
# Example: load a scene in the showcase game and capture three frames.
deerpunk --headless --inspector-port 9555 \
  --script "wait_frames 3; shot /tmp/menu.png; test bistro; \
            wait_log \"test 'bistro' loaded\"; wait_frames 10; shot /tmp/bistro.png" \
  --gamedir examples/showcase/gamedir \
  --cllib examples/showcase/gamedir/dlls/client/client_amd64.dylib \
  --svlib examples/showcase/gamedir/dlls/server/showcase_amd64.dylib
```

### Console scripting: scenarios as cfg files

Ordinary console sessions (windowed, headless, or driven over the inspector
`cmd.execute`) support Quake-style scripting — good for scenario cfgs run with
`exec`. This is NOT a scripting language: no expressions, loops or string
operations. Real logic stays in gamelib code (Rust) and UI Lua.

- `;` separates commands on one line, quote-aware (`echo "a; b"` stays one
  command). Works everywhere a command line executes: console buffer, `exec`
  files, binds, stdin, inspector `cmd.execute`.
- `wait [N]` (default 1) pauses the rest of the current sequence — the
  remainder of the line and everything queued behind it — until N game frames
  have passed, then resumes in order. With nothing pending it is a no-op.
- `alias <name> "<cmd1; cmd2>"` registers a session-only console macro
  (never archived). `alias` lists all, `alias <name>` prints one,
  `unalias <name>`, `unaliasall`. Calling an alias expands its body inline in
  the caller's sequence, so a `wait` inside the alias defers what follows the
  alias call too. Expansion depth is capped at 16 with an error log.
- Event hooks (non-blocking; `hook list`, `unhook <id>`, `unhook all`):
  - `hook log "<substring>" "<command>" [-once]` runs `<command>` whenever an
    engine log line contains `<substring>`; the numeric hook id is printed.
    A persistent hook whose command itself logs a matching line re-fires
    every frame — use `-once` for one-shot triggers. The hook table's own log
    lines (`hook list`, armed, fired) never trigger anything.
  - `hook after <frames> "<command>"` fires once after N game frames.
  Fired commands go through the normal command sequence (`;`, `wait`, aliases
  all work). A fired command's own log lines are only seen by the next scan
  (no same-frame self-trigger).
- `shot "<file.png>"` / `shot_ui "<file.png>"` capture the next rendered frame
  to a file (absolute, or relative to the launch cwd), without / with HUD and
  UI — the same pixels as the inspector `frame.step` capture.

Example scenario (`exec /tmp/scenario.cfg` or `+exec /tmp/scenario.cfg`):

```
// console scripting scenario
alias intro "echo INTRO_A; wait 3; echo INTRO_B"
intro
wait 2
hook log "test 'occlusion' loaded" -once "echo SCENE_LOADED; shot /tmp/hook_shot.png; wait 3; echo SCENARIO_END"
test occlusion
```

Frame counting for `wait` and `hook after` is one game frame each: a frame
stepped through the inspector counts, idle time on a paused loop does not.
Log hooks are scanned and the command buffer run once per host loop iteration.
