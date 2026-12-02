#!/usr/bin/env node
// Scene benchmark: launch the engine on a fixed map, wait for the world to
// settle, then sample the inspector `facts` collection once a second and print
// the mean of every window. Long enough to tell three things apart: work that
// grows with the loaded world, work that grows on its own (a leak), and a
// machine that slows down under sustained load (thermal limit).
//
// usage (from the engine repo root):
//   node scripts/perf/scene_bench.mjs --gamedir <dir> --world <name> [options]
//
//   --seed N          map seed passed to `map`
//   --seconds S       sampling time after the settle time (default 120)
//   --settle S        seconds to wait after the world is in play (default 20)
//   --window S        seconds per reported window (default 10)
//   --benchmark       start with `+r_benchmark 1` (frames render offscreen, the
//                     swapchain is presented rarely): the uncapped rate
//   --engine PATH     engine binary (default target/debug/deerpunk)
//   --inspector PORT  inspector WebSocket port (default 9000)
//   --out FILE        also write the per-window table as CSV
//   --                everything after goes to the engine verbatim (`+cvar value`)
//
// The game window must stay open and visible for the whole run: the engine
// skips GPU frames while its window is hidden. `CLIENT_DLL` / `SERVER_DLL` are
// taken from the environment when the game needs them.
//
// The game's console cvars are saved back to the configs on exit, so the
// script snapshots `configs/video.cfg` and `configs/config.cfg` first and puts
// the originals back when the engine has quit.
//
// Needs nothing but Node 22 (global `WebSocket` is not used: the inspector's
// handshake only accepts the canonical `Sec-WebSocket-Key` spelling).

import net from 'node:net';
import crypto from 'node:crypto';
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const args = parseArgs(process.argv.slice(2));
if (!args.gamedir || !args.world) {
  console.error('usage: scene_bench.mjs --gamedir <dir> --world <name> [options]');
  process.exit(2);
}
const seconds = Number(args.seconds ?? 120);
const settle = Number(args.settle ?? 20);
const windowSeconds = Number(args.window ?? 10);
const port = Number(args.inspector ?? 9000);
const gamedir = path.resolve(args.gamedir);
const engine = path.resolve(args.engine ?? 'target/debug/deerpunk');
const extra = args._.map(String);


/// Launch, wait for the world, sample, quit, report.
async function main() {
  const consoleState = new ConsoleState(gamedir);
  const { child, exited } = launchEngine(consoleState);
  const rpc = await connectInspector(exited);

  const samples = [];
  let failure = null;
  try {
    await Promise.race([
      rpc.waitForWorld(),
      exited.then((code) => {
        throw new Error(`engine exited before the world loaded (code ${code})`);
      }),
    ]);
    await sleep(settle * 1000);
    const started = Date.now();
    while ((Date.now() - started) / 1000 < seconds) {
      const facts = await rpc.call('facts.list');
      samples.push({ t: (Date.now() - started) / 1000, facts: flatten(facts), cpuLimit: therm() });
      await sleep(1000);
    }
  } catch (error) {
    failure = error.message;
  }

  if (!exited.settled) child.stdin.end('quit\n');
  const code = await exited;
  consoleState.restore();
  if (failure) {
    console.error(`sampling stopped: ${failure}`);
    if (code !== null) console.error(`engine exit code ${code}`);
  }

  const rows = windows(samples, windowSeconds);
  if (rows.length === 0) process.exit(1);
  console.log(renderTable(rows));
  if (args.out) {
    fs.writeFileSync(args.out, toCsv(rows));
    console.log(`\ncsv: ${args.out}`);
  }
  if (failure) process.exit(1);
}

function launchEngine(consoleState) {
  consoleState.snapshot();
  const engineDir = path.dirname(engine);
  const mapArgs = args.seed ? [args.world, String(args.seed)] : [args.world];
  const child = spawn(
    engine,
    ['+map', ...mapArgs, '+r_speeds', '0', ...(args.benchmark ? ['+r_benchmark', '1'] : []), ...extra],
    {
      cwd: engineDir,
      env: {
        ...process.env,
        GAMEDIR: gamedir,
        DYLD_LIBRARY_PATH: `${engineDir}${process.env.DYLD_LIBRARY_PATH ? `:${process.env.DYLD_LIBRARY_PATH}` : ''}`,
      },
      stdio: ['pipe', 'ignore', 'pipe'],
    },
  );
  child.stderr.on('data', (chunk) => {
    const text = chunk.toString();
    if (/Panic|panicked|wgpu error/.test(text)) process.stderr.write(`[engine] ${text}`);
  });
  // Resolves with the exit code; `settled` tells whether it already did.
  const exited = new Promise((resolve) => child.on('exit', resolve));
  exited.settled = false;
  exited.then(() => {
    exited.settled = true;
  });
  return { child, exited };
}

/// `pmset -g therm` reads the CPU speed limit in percent; `null` where unavailable.
function therm() {
  try {
    const text = execFileSync('pmset', ['-g', 'therm'], { encoding: 'utf8' });
    const limit = /CPU_Speed_Limit\s+(\d+)/.exec(text);
    return limit ? Number(limit[1]) : 100;
  } catch {
    return null;
  }
}

/// One fact per row; numbers stay numbers.
function flatten(result) {
  const facts = {};
  for (const row of result?.items ?? []) {
    if (row && typeof row.name === 'string' && 'value' in row) facts[row.name] = row.value;
  }
  return facts;
}

const COLUMNS = [
  ['frame.fps_avg', 'fps', 1],
  ['frame.frame_ms_avg', 'frame ms', 2],
  ['render.extract_ms', 'extract', 2],
  ['render.prep_ms', 'prep', 2],
  ['render.encode_ms', 'encode', 2],
  ['render.node_upload_prep_ms', 'upl.prep', 2],
  ['render.node_cull_compute_ms', 'cull', 2],
  ['render.node_mesh_ms', 'mesh', 2],
  ['render.mesh_stats_indirect_batches', 'batches', 0],
  ['render.mesh_stats_indirect_commands', 'cmds', 0],
  ['render.scene_visible', 'vis', 0],
  ['render.scene_candidates', 'cand', 0],
  ['render.scene_occluded', 'hiz', 0],
  ['render.transparent_sort_gpu', 'tr gpu', 0],
  ['render.particle_upload_bytes', 'part B', 0],
  ['scene.persistent_slots', 'slots', 0],
  ['scene.geos', 'geos', 0],
  ['scene.upload_meta_bytes', 'up KB/fr', 0],
  ['scene.upload_geo_bytes', 'up geo B', 0],
  ['memory_mb', 'VRAM MB', 1],
];

/// Mean of every column per window of `windowSeconds`.
function windows(samples, windowSeconds) {
  const rows = [];
  const end = samples.length ? samples[samples.length - 1].t : 0;
  for (let start = 0; start <= end; start += windowSeconds) {
    const inWindow = samples.filter((s) => s.t >= start && s.t < start + windowSeconds);
    if (inWindow.length === 0) continue;
    const mean = (pick) => {
      const values = inWindow.map(pick).filter((v) => typeof v === 'number' && Number.isFinite(v));
      return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
    };
    const vram = (f) =>
      ['mesh', 'tex', 'mat', 'targets', 'scene'].reduce((sum, key) => sum + (f[`memory.${key}`] ?? 0), 0);
    const row = { from: start, to: start + windowSeconds, n: inWindow.length };
    for (const [fact, , digits] of COLUMNS) {
      const pick = fact === 'memory_mb' ? (s) => vram(s.facts) / 1048576 : (s) => s.facts[fact];
      const value = mean(pick);
      row[fact] = value === null ? null : Number(value.toFixed(digits));
    }
    // Meta bytes shown in KB; geo bytes stay raw in their own column.
    row.upload_kb = Number(((row['scene.upload_meta_bytes'] ?? 0) / 1024).toFixed(1));
    row.cpu_limit = mean((s) => s.cpuLimit);
    rows.push(row);
  }
  return rows;
}

function renderTable(rows) {
  const head = ['t (s)', ...COLUMNS.map(([, label]) => label), 'CPU limit %'];
  const line = (cells) => `| ${cells.join(' | ')} |`;
  const out = [line(head), line(head.map(() => '---'))];
  for (const row of rows) {
    const cells = COLUMNS.map(([fact]) => {
      const value = fact === 'scene.upload_meta_bytes' ? row.upload_kb : row[fact];
      return value === null ? '-' : String(value);
    });
    out.push(line([`${row.from}-${row.to}`, ...cells, row.cpu_limit ?? '-']));
  }
  return out.join('\n');
}

function toCsv(rows) {
  const facts = COLUMNS.map(([fact]) => fact);
  const head = ['from_s', 'to_s', 'samples', ...facts, 'cpu_limit'];
  const lines = [head.join(',')];
  for (const row of rows) {
    lines.push([row.from, row.to, row.n, ...facts.map((f) => row[f] ?? ''), row.cpu_limit ?? ''].join(','));
  }
  return `${lines.join('\n')}\n`;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/// Put the game's configs back the way the user had them.
class ConsoleState {
  constructor(gamedir) {
    this.files = ['configs/video.cfg', 'configs/config.cfg'].map((rel) => ({
      rel,
      path: path.join(gamedir, rel),
    }));
  }
  snapshot() {
    for (const file of this.files) {
      file.bytes = fs.existsSync(file.path) ? fs.readFileSync(file.path) : null;
    }
  }
  restore() {
    for (const file of this.files) {
      if (file.bytes) fs.writeFileSync(file.path, file.bytes);
    }
  }
}

/// Minimal JSON-RPC client for the inspector WebSocket.
class Rpc {
  static async connect(port) {
    const key = crypto.randomBytes(16).toString('base64');
    const socket = net.connect(port, '127.0.0.1');
    await new Promise((resolve, reject) => {
      socket.once('connect', resolve);
      socket.once('error', reject);
    });
    const rpc = new Rpc(socket);
    socket.write(
      'GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n' +
        `Sec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`,
    );
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('inspector handshake timeout')), 5000);
      rpc.onUpgraded = () => {
        clearTimeout(timer);
        resolve();
      };
    });
    return rpc;
  }

  constructor(socket) {
    this.socket = socket;
    this.nextId = 1;
    this.pending = new Map();
    this.buffer = Buffer.alloc(0);
    this.closed = false;
    socket.on('data', (chunk) => this.onData(chunk));
    const close = () => {
      this.closed = true;
      for (const waiter of this.pending.values()) waiter.reject(new Error('inspector closed'));
      this.pending.clear();
    };
    socket.on('close', close);
    socket.on('error', close);
  }

  onData(chunk) {
    this.buffer = Buffer.concat([this.buffer, chunk]);
    if (!this.upgraded) {
      const end = this.buffer.indexOf('\r\n\r\n');
      if (end < 0) return;
      this.buffer = this.buffer.subarray(end + 4);
      this.upgraded = true;
      this.onUpgraded?.();
    }
    for (;;) {
      const frame = this.readFrame();
      if (!frame) return;
      if (frame.opcode !== 0x1) continue;
      const message = JSON.parse(frame.payload.toString());
      if (message.id !== undefined) {
        const waiter = this.pending.get(message.id);
        this.pending.delete(message.id);
        if (message.error) waiter.reject(new Error(message.error.message));
        else waiter.resolve(message.result);
      }
    }
  }

  /// One unmasked server frame, or `null` when incomplete.
  readFrame() {
    const buf = this.buffer;
    if (buf.length < 2) return null;
    const opcode = buf[0] & 0x0f;
    let length = buf[1] & 0x7f;
    let offset = 2;
    if (length === 126) {
      if (buf.length < 4) return null;
      length = buf.readUInt16BE(2);
      offset = 4;
    } else if (length === 127) {
      if (buf.length < 10) return null;
      length = Number(buf.readBigUInt64BE(2));
      offset = 10;
    }
    if (buf.length < offset + length) return null;
    const payload = buf.subarray(offset, offset + length);
    this.buffer = buf.subarray(offset + length);
    return { opcode, payload };
  }

  call(method, params = {}) {
    if (this.closed) return Promise.reject(new Error('inspector closed'));
    const id = this.nextId++;
    const payload = Buffer.from(JSON.stringify({ jsonrpc: '2.0', id, method, params }));
    const mask = crypto.randomBytes(4);
    const header =
      payload.length < 126
        ? Buffer.from([0x81, 0x80 | payload.length])
        : Buffer.from([0x81, 0x80 | 126, payload.length >> 8, payload.length & 0xff]);
    const masked = Buffer.alloc(payload.length);
    for (let i = 0; i < payload.length; i++) masked[i] = payload[i] ^ mask[i & 3];
    this.socket.write(Buffer.concat([header, mask, masked]));
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`${method}: no reply in 5 s (world not rendering?)`));
      }, 5000);
      this.pending.set(id, {
        resolve: (value) => {
          clearTimeout(timer);
          resolve(value);
        },
        reject: (error) => {
          clearTimeout(timer);
          reject(error);
        },
      });
    });
  }

  /// Resolves once `facts` reports frames flowing on a loaded world: the scene
  /// group only exists once the client is in play.
  async waitForWorld() {
    const started = Date.now();
    for (;;) {
      if (this.closed) throw new Error('inspector closed');
      if (Date.now() - started > 120_000) throw new Error('world did not load within 120 s');
      try {
        const facts = flatten(await this.call('facts.list'));
        const fps = facts['frame.fps_avg'];
        const slots = facts['scene.persistent_slots'];
        if (typeof fps === 'number' && fps > 0 && typeof slots === 'number') return;
      } catch {
        // Inspector not answering yet: keep trying.
      }
      await sleep(1000);
    }
  }
}

/// Retries until the inspector accepts; gives up when the engine has exited.
async function connectInspector(exited) {
  for (let attempt = 0; attempt < 60; attempt++) {
    if (exited.settled) throw new Error('engine exited before the inspector came up');
    try {
      return await Rpc.connect(port);
    } catch {
      await sleep(1000);
    }
  }
  throw new Error(`inspector not listening on ${port}`);
}

function parseArgs(argv) {
  const parsed = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--') {
      parsed._.push(...argv.slice(i + 1));
      break;
    }
    if (!arg.startsWith('--')) {
      parsed._.push(arg);
      continue;
    }
    const [key, inline] = arg.slice(2).split('=', 2);
    if (inline !== undefined) {
      parsed[key] = inline;
    } else if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) {
      parsed[key] = argv[++i];
    } else {
      parsed[key] = true;
    }
  }
  return parsed;
}

await main();
