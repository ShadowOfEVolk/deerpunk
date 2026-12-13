//! Host keybinds: `bind <key> <command>`, `unbind <key>`.
//!
//! Fires on key press edge while the in-game console is closed.
//! Keys are USB HID scancode names (layout-independent), Quake-style.
//!
//! Analog device axes are bound separately: `bindaxis <joy_axisN> <action> [scale]`.
//! Axis actions are a namespace of their own — never console commands — so the
//! digital `+forward`/`-back`/… keys and the analog contributors stay
//! independent sources of the same named action.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use deerpunk_engine_common::input::{self, Input, VirtualKey};

use crate::cmd::{CmdSystem, CommandExecutionContext, CommandRegistration, SuggestContext};
use crate::cmd_completion::suggest_command_arg_names;

/// Named analog axis actions. Console commands (`+jump`, …) are never valid here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisAction {
    MoveForward,
    MoveSide,
    MoveUp,
    LookYaw,
    LookPitch,
}

impl AxisAction {
    pub const ALL: [AxisAction; 5] = [
        AxisAction::MoveForward,
        AxisAction::MoveSide,
        AxisAction::MoveUp,
        AxisAction::LookYaw,
        AxisAction::LookPitch,
    ];

    pub fn parse(name: &str) -> Option<AxisAction> {
        Self::ALL.into_iter().find(|a| a.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            AxisAction::MoveForward => "move_forward",
            AxisAction::MoveSide => "move_side",
            AxisAction::MoveUp => "move_up",
            AxisAction::LookYaw => "look_yaw",
            AxisAction::LookPitch => "look_pitch",
        }
    }

    /// Movement actions are deadzoned before summing; look actions stay raw.
    fn is_move(self) -> bool {
        matches!(
            self,
            AxisAction::MoveForward | AxisAction::MoveSide | AxisAction::MoveUp
        )
    }
}

/// Per-frame analog contributions from every bound device axis, one field per
/// [`AxisAction`]. Each field may be outside `[-1, 1]` when several axes feed
/// the same action; consumers clamp.
#[derive(Clone, Copy, Debug, Default)]
pub struct AxisValues {
    pub move_forward: f32,
    pub move_side: f32,
    pub move_up: f32,
    pub look_yaw: f32,
    pub look_pitch: f32,
}

/// Analog movement deadzone so a resting stick does not creep. Look stays raw:
/// the game shapes that (deadzone + exponent), since its curve is game policy.
const JOY_MOVE_DEADZONE: f32 = 0.15;

/// Number of `joy_axisN` device axes (`joy_axis0..5`).
const JOY_DEVICE_AXES: u8 = input::JOY_AXIS_COUNT as u8;

/// Process-wide bind table (host console owns it).
pub fn global() -> &'static Binds {
    static BINDS: OnceLock<Binds> = OnceLock::new();
    BINDS.get_or_init(Binds::new)
}

/// Shared bind table (host-owned; console commands mutate it).
pub struct Binds {
    map: Mutex<HashMap<VirtualKey, String>>,
    /// Previous-frame down state for bound keys (edge detect).
    prev_down: Mutex<HashMap<VirtualKey, bool>>,
    /// Device axis index → (action, scale).
    axis_map: Mutex<HashMap<u8, (AxisAction, f32)>>,
}

impl Default for Binds {
    fn default() -> Self {
        Self::new()
    }
}

impl Binds {
    pub fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
            prev_down: Mutex::new(HashMap::new()),
            axis_map: Mutex::new(HashMap::new()),
        }
    }

    pub fn set(&self, key: VirtualKey, command: String) {
        self.map.lock().unwrap().insert(key, command);
    }

    pub fn remove(&self, key: VirtualKey) -> bool {
        self.map.lock().unwrap().remove(&key).is_some()
    }

    pub fn get(&self, key: VirtualKey) -> Option<String> {
        self.map.lock().unwrap().get(&key).cloned()
    }

    /// Find the lowest virtual key for a command in the requested device class
    /// (`false` = keyboard/mouse). Match the entire command ignoring ASCII case.
    pub fn primary_bind(&self, command: &str, gamepad: bool) -> Option<VirtualKey> {
        self.map
            .lock()
            .unwrap()
            .iter()
            .filter_map(|(&key, bound)| {
                (input::joy_button_index(key).is_some() == gamepad
                    && bound.eq_ignore_ascii_case(command))
                .then_some(key)
            })
            .min()
    }

    pub fn list(&self) -> Vec<(VirtualKey, String)> {
        let mut v: Vec<_> = self
            .map
            .lock()
            .unwrap()
            .iter()
            .map(|(k, c)| (*k, c.clone()))
            .collect();
        v.sort_by_key(|(k, _)| *k);
        v
    }

    pub fn clear(&self) {
        self.map.lock().unwrap().clear();
        self.prev_down.lock().unwrap().clear();
        self.axis_map.lock().unwrap().clear();
    }

    pub fn set_axis(&self, device: u8, action: AxisAction, scale: f32) {
        self.axis_map
            .lock()
            .unwrap()
            .insert(device, (action, scale));
    }

    pub fn remove_axis(&self, device: u8) -> bool {
        self.axis_map.lock().unwrap().remove(&device).is_some()
    }

    pub fn get_axis(&self, device: u8) -> Option<(AxisAction, f32)> {
        self.axis_map.lock().unwrap().get(&device).copied()
    }

    pub fn list_axis(&self) -> Vec<(u8, AxisAction, f32)> {
        let mut v: Vec<_> = self
            .axis_map
            .lock()
            .unwrap()
            .iter()
            .map(|(d, (a, s))| (*d, *a, *s))
            .collect();
        v.sort_by_key(|(d, _, _)| *d);
        v
    }

    /// Resolve every device-axis binding against the current `input` into one
    /// [`AxisValues`]. Movement contributions are deadzoned; look is raw.
    pub fn axis_values(&self, input: &Input) -> AxisValues {
        let map = self.axis_map.lock().unwrap();
        let mut out = AxisValues::default();
        for (device, (action, scale)) in map.iter() {
            let raw = input.joy_axis(*device);
            let value = if action.is_move() {
                apply_deadzone(raw) * scale
            } else {
                raw * scale
            };
            match action {
                AxisAction::MoveForward => out.move_forward += value,
                AxisAction::MoveSide => out.move_side += value,
                AxisAction::MoveUp => out.move_up += value,
                AxisAction::LookYaw => out.look_yaw += value,
                AxisAction::LookPitch => out.look_pitch += value,
            }
        }
        out
    }

    /// Register `bind` / `unbind` / `unbindall` on the host console.
    pub fn register_commands(cmd: &mut CmdSystem) {
        cmd.register(
            CommandRegistration::new("bind")
                .execute(|ctx| bind_cmd(global(), ctx))
                .suggest(|line, ctx| suggest_bind(line, ctx)),
        );
        cmd.register(
            CommandRegistration::new("unbind")
                .execute(|ctx| unbind_cmd(global(), ctx))
                .suggest(|line, _ctx| suggest_unbind_key(line)),
        );
        cmd.register(
            CommandRegistration::new("bindaxis")
                .execute(|ctx| bindaxis_cmd(global(), ctx))
                .suggest(|line, ctx| suggest_bindaxis(line, ctx)),
        );
        cmd.register(
            CommandRegistration::new("unbindaxis")
                .execute(|ctx| unbindaxis_cmd(global(), ctx))
                .suggest(|line, _ctx| suggest_unbindaxis(line)),
        );
        cmd.register(CommandRegistration::new("unbindall").execute(|_ctx| {
            global().clear();
        }));
    }

    /// Key edges: `+cmd` on press, `-cmd` on release (if bind starts with `+`).
    /// Skip while console is open.
    pub fn tick(&self, input: &Input, cmd: &CmdSystem, console_open: bool) {
        if console_open {
            // Don't leave stale edges after console ate keys.
            if let Ok(mut prev) = self.prev_down.lock() {
                prev.clear();
            }
            crate::move_state::clear();
            return;
        }

        let map = self.map.lock().unwrap().clone();
        let mut prev = self.prev_down.lock().unwrap();
        let mut fired = Vec::new();
        for (key, command) in &map {
            let down = input.is_down(*key);
            let was = prev.get(key).copied().unwrap_or(false);
            if command.is_empty() {
                prev.insert(*key, down);
                continue;
            }
            if down && !was {
                fired.push(command.clone());
            } else if !down && was {
                if let Some(rest) = command.strip_prefix('+') {
                    fired.push(format!("-{rest}"));
                }
            }
            prev.insert(*key, down);
        }
        prev.retain(|k, _| map.contains_key(k));
        drop(prev);
        for command in fired {
            cmd.add_command(command);
        }
        cmd.process_buffer();
    }
}

fn bind_key_suggestions() -> Vec<String> {
    [
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
        "p",
        "q",
        "r",
        "s",
        "t",
        "u",
        "v",
        "w",
        "x",
        "y",
        "z",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "space",
        "tab",
        "enter",
        "escape",
        "backspace",
        "grave",
        "lshift",
        "lctrl",
        "lalt",
        "up",
        "down",
        "left",
        "right",
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
        "f6",
        "f7",
        "f8",
        "f9",
        "f10",
        "f11",
        "f12",
        "mouse1",
        "mouse2",
        "mouse3",
        "mouse4",
        "mouse5",
        "joy_a",
        "joy_b",
        "joy_x",
        "joy_y",
        "joy_back",
        "joy_start",
        "joy_l3",
        "joy_r3",
        "joy_lb",
        "joy_rb",
        "joy_up",
        "joy_down",
        "joy_left",
        "joy_right",
        "joy_lt",
        "joy_rt",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

fn suggest_bind(line: &str, ctx: &SuggestContext<'_>) -> Vec<String> {
    let keys = bind_key_suggestions();
    let from_keys = suggest_command_arg_names(line, "bind", 0, &keys);
    if !from_keys.is_empty() {
        return from_keys;
    }
    suggest_command_arg_names(line, "bind", 1, ctx.names)
}

fn suggest_unbind_key(line: &str) -> Vec<String> {
    suggest_command_arg_names(line, "unbind", 0, &bind_key_suggestions())
}

fn joy_device_axis_names() -> Vec<String> {
    (0..JOY_DEVICE_AXES)
        .map(|i| format!("joy_axis{i}"))
        .collect()
}

fn axis_action_names() -> Vec<String> {
    AxisAction::ALL
        .iter()
        .map(|a| a.name().to_string())
        .collect()
}

fn suggest_bindaxis(line: &str, _ctx: &SuggestContext<'_>) -> Vec<String> {
    let from_dev = suggest_command_arg_names(line, "bindaxis", 0, &joy_device_axis_names());
    if !from_dev.is_empty() {
        return from_dev;
    }
    suggest_command_arg_names(line, "bindaxis", 1, &axis_action_names())
}

fn suggest_unbindaxis(line: &str) -> Vec<String> {
    suggest_command_arg_names(line, "unbindaxis", 0, &joy_device_axis_names())
}

/// `joy_axis0..5` → device axis index (SDL order: LX, LY, RX, RY, LT, RT).
pub fn parse_axis_device(token: &str) -> Option<u8> {
    let n: u8 = token.trim().strip_prefix("joy_axis")?.parse().ok()?;
    (n < JOY_DEVICE_AXES).then_some(n)
}

/// Deadzone with rescale, so full deflection still reaches 1.0.
fn apply_deadzone(v: f32) -> f32 {
    let m = v.abs();
    if m <= JOY_MOVE_DEADZONE {
        0.0
    } else {
        ((m - JOY_MOVE_DEADZONE) / (1.0 - JOY_MOVE_DEADZONE)).clamp(0.0, 1.0) * v.signum()
    }
}

fn bind_cmd(binds: &Binds, ctx: CommandExecutionContext<'_>) {
    if ctx.args.is_empty() {
        let list = binds.list();
        if list.is_empty() {
            println!("bind: (none)");
            return;
        }
        for (key, command) in list {
            println!("\"{}\" = \"{}\"", key_name(key), command);
        }
        return;
    }

    let key_tok = ctx.args[0];
    let Some(key) = parse_key(key_tok) else {
        // Device axes belong to `bindaxis`, not `bind`.
        if key_tok.trim().starts_with("joy_axis") {
            println!("bind: '{key_tok}' is a device axis — use bindaxis");
        } else {
            println!("bind: unknown key '{key_tok}'");
        }
        return;
    };

    if ctx.args.len() == 1 {
        match binds.get(key) {
            Some(cmd) => println!("\"{}\" = \"{}\"", key_name(key), cmd),
            None => println!("\"{}\" is not bound", key_name(key)),
        }
        return;
    }

    let command = ctx.args[1..].join(" ");
    binds.set(key, command);
}

fn unbind_cmd(binds: &Binds, ctx: CommandExecutionContext<'_>) {
    let Some(key_tok) = ctx.args.first().copied() else {
        println!("Usage: unbind <key>");
        return;
    };
    let Some(key) = parse_key(key_tok) else {
        println!("unbind: unknown key '{key_tok}'");
        return;
    };
    if !binds.remove(key) {
        println!("\"{}\" is not bound", key_name(key));
    }
}

fn bindaxis_cmd(binds: &Binds, ctx: CommandExecutionContext<'_>) {
    if ctx.args.is_empty() {
        let list = binds.list_axis();
        if list.is_empty() {
            println!("bindaxis: (none)");
            return;
        }
        for (device, action, scale) in list {
            println!("\"joy_axis{device}\" = \"{}\" {scale}", action.name());
        }
        return;
    }

    let dev_tok = ctx.args[0];
    let Some(device) = parse_axis_device(dev_tok) else {
        println!("bindaxis: unknown device axis '{dev_tok}' (use joy_axis0..joy_axis5)");
        return;
    };

    if ctx.args.len() == 1 {
        match binds.get_axis(device) {
            Some((action, scale)) => {
                println!("\"joy_axis{device}\" = \"{}\" {scale}", action.name())
            }
            None => println!("\"joy_axis{device}\" is not bound"),
        }
        return;
    }

    let action_tok = ctx.args[1];
    let Some(action) = AxisAction::parse(action_tok) else {
        println!("bindaxis: unknown axis action '{action_tok}' (commands are not axis targets)");
        return;
    };

    let scale = match ctx.args.get(2) {
        Some(tok) => match tok.parse::<f32>() {
            Ok(v) if v.is_finite() => v,
            _ => {
                println!("bindaxis: bad scale '{tok}'");
                return;
            }
        },
        None => 1.0,
    };
    binds.set_axis(device, action, scale);
}

fn unbindaxis_cmd(binds: &Binds, ctx: CommandExecutionContext<'_>) {
    let Some(dev_tok) = ctx.args.first().copied() else {
        println!("Usage: unbindaxis <joy_axisN>");
        return;
    };
    let Some(device) = parse_axis_device(dev_tok) else {
        println!("unbindaxis: unknown device axis '{dev_tok}'");
        return;
    };
    if !binds.remove_axis(device) {
        println!("\"joy_axis{device}\" is not bound");
    }
}

/// Parse Quake-ish key token → USB HID scancode.
pub fn parse_key(name: &str) -> Option<VirtualKey> {
    let n = name.trim().to_ascii_lowercase();
    if n.len() == 1 {
        let c = n.as_bytes()[0];
        return match c {
            b'a'..=b'z' => Some(4 + (c - b'a') as VirtualKey),
            b'1'..=b'9' => Some(30 + (c - b'1') as VirtualKey),
            b'0' => Some(39),
            _ => None,
        };
    }
    if let Some(rest) = n.strip_prefix('f') {
        if let Ok(i) = rest.parse::<u16>() {
            if (1..=12).contains(&i) {
                return Some(57 + i); // F1=58
            }
        }
    }
    match n.as_str() {
        "space" => Some(44),
        "tab" => Some(43),
        "escape" | "esc" => Some(41),
        "enter" | "return" => Some(40),
        "backspace" | "back" => Some(42),
        "capslock" | "caps" => Some(57),
        "uparrow" | "up" => Some(82),
        "downarrow" | "down" => Some(81),
        "leftarrow" | "left" => Some(80),
        "rightarrow" | "right" => Some(79),
        "lctrl" | "ctrl" => Some(224),
        "lshift" | "shift" => Some(225),
        "lalt" | "alt" => Some(226),
        "rctrl" => Some(228),
        "rshift" => Some(229),
        "ralt" => Some(230),
        "grave" | "tilde" | "`" => Some(53),
        "minus" | "-" => Some(45),
        "equals" | "=" => Some(46),
        "lbracket" | "[" => Some(47),
        "rbracket" | "]" => Some(48),
        "backslash" | "\\" => Some(49),
        "semicolon" | ";" => Some(51),
        "apostrophe" | "'" => Some(52),
        "comma" | "," => Some(54),
        "period" | "." => Some(55),
        "slash" | "/" => Some(56),
        "mouse1" | "m" => Some(deerpunk_engine_common::input::VK_MOUSE1),
        "mouse2" => Some(deerpunk_engine_common::input::VK_MOUSE2),
        "mouse3" | "mousemiddle" | "middle" => Some(deerpunk_engine_common::input::VK_MOUSE3),
        "mouse4" => Some(deerpunk_engine_common::input::VK_MOUSE4),
        "mouse5" => Some(deerpunk_engine_common::input::VK_MOUSE5),
        "joy_a" => Some(input::VK_JOY_A),
        "joy_b" => Some(input::VK_JOY_B),
        "joy_x" => Some(input::VK_JOY_X),
        "joy_y" => Some(input::VK_JOY_Y),
        "joy_back" => Some(input::VK_JOY_BACK),
        "joy_start" => Some(input::VK_JOY_START),
        "joy_l3" => Some(input::VK_JOY_L3),
        "joy_r3" => Some(input::VK_JOY_R3),
        "joy_lb" => Some(input::VK_JOY_LB),
        "joy_rb" => Some(input::VK_JOY_RB),
        "joy_up" => Some(input::VK_JOY_UP),
        "joy_down" => Some(input::VK_JOY_DOWN),
        "joy_left" => Some(input::VK_JOY_LEFT),
        "joy_right" => Some(input::VK_JOY_RIGHT),
        "joy_lt" => Some(input::VK_JOY_LT),
        "joy_rt" => Some(input::VK_JOY_RT),
        _ => None,
    }
}

pub fn key_name(key: VirtualKey) -> String {
    match key {
        4..=29 => ((b'a' + (key - 4) as u8) as char).to_string(),
        30..=38 => ((b'1' + (key - 30) as u8) as char).to_string(),
        39 => "0".into(),
        40 => "enter".into(),
        41 => "escape".into(),
        42 => "backspace".into(),
        43 => "tab".into(),
        44 => "space".into(),
        45 => "minus".into(),
        46 => "equals".into(),
        47 => "lbracket".into(),
        48 => "rbracket".into(),
        49 => "backslash".into(),
        51 => "semicolon".into(),
        52 => "apostrophe".into(),
        53 => "grave".into(),
        54 => "comma".into(),
        55 => "period".into(),
        56 => "slash".into(),
        57 => "capslock".into(),
        58..=69 => format!("f{}", key - 57),
        79 => "right".into(),
        80 => "left".into(),
        81 => "down".into(),
        82 => "up".into(),
        224 => "lctrl".into(),
        225 => "lshift".into(),
        226 => "lalt".into(),
        228 => "rctrl".into(),
        229 => "rshift".into(),
        230 => "ralt".into(),
        deerpunk_engine_common::input::VK_MOUSE1 => "mouse1".into(),
        deerpunk_engine_common::input::VK_MOUSE2 => "mouse2".into(),
        deerpunk_engine_common::input::VK_MOUSE3 => "mouse3".into(),
        deerpunk_engine_common::input::VK_MOUSE4 => "mouse4".into(),
        deerpunk_engine_common::input::VK_MOUSE5 => "mouse5".into(),
        input::VK_JOY_A => "joy_a".into(),
        input::VK_JOY_B => "joy_b".into(),
        input::VK_JOY_X => "joy_x".into(),
        input::VK_JOY_Y => "joy_y".into(),
        input::VK_JOY_BACK => "joy_back".into(),
        input::VK_JOY_START => "joy_start".into(),
        input::VK_JOY_L3 => "joy_l3".into(),
        input::VK_JOY_R3 => "joy_r3".into(),
        input::VK_JOY_LB => "joy_lb".into(),
        input::VK_JOY_RB => "joy_rb".into(),
        input::VK_JOY_UP => "joy_up".into(),
        input::VK_JOY_DOWN => "joy_down".into(),
        input::VK_JOY_LEFT => "joy_left".into(),
        input::VK_JOY_RIGHT => "joy_right".into(),
        input::VK_JOY_LT => "joy_lt".into(),
        input::VK_JOY_RT => "joy_rt".into(),
        other => format!("key{other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const JOY_KEY_NAMES: [&str; 16] = [
        "joy_a",
        "joy_b",
        "joy_x",
        "joy_y",
        "joy_back",
        "joy_start",
        "joy_l3",
        "joy_r3",
        "joy_lb",
        "joy_rb",
        "joy_up",
        "joy_down",
        "joy_left",
        "joy_right",
        "joy_lt",
        "joy_rt",
    ];

    #[test]
    fn joy_key_names_round_trip() {
        for name in JOY_KEY_NAMES {
            let vk = parse_key(name).unwrap_or_else(|| panic!("{name} did not parse"));
            assert_eq!(key_name(vk), name, "{name} renamed on round trip");
            assert!(
                input::joy_button_index(vk).is_some(),
                "{name} is not a joy key"
            );
        }
    }

    #[test]
    fn primary_bind_matches_exact_command_in_requested_device_class() {
        let binds = Binds::new();
        let keyboard = parse_key("space").unwrap();
        binds.set(input::VK_MOUSE1, "+jump".into());
        binds.set(input::VK_JOY_RT, "+jump".into());
        binds.set(keyboard, "+JuMp".into());
        binds.set(input::VK_JOY_A, "+JUMP".into());
        binds.set(parse_key("a").unwrap(), "+jump extra".into());
        binds.set(parse_key("b").unwrap(), "-jump".into());

        assert_eq!(binds.primary_bind("+jump", false), Some(keyboard));
        assert_eq!(binds.primary_bind("+jump", true), Some(input::VK_JOY_A));
        assert_eq!(binds.primary_bind("jump", false), None);

        binds.remove(keyboard);
        assert_eq!(binds.primary_bind("+jump", false), Some(input::VK_MOUSE1));
        binds.remove(input::VK_MOUSE1);
        assert_eq!(binds.primary_bind("+jump", false), None);
    }
    #[test]
    fn device_axis_tokens_parse_and_bounds_check() {
        assert_eq!(parse_axis_device("joy_axis0"), Some(0));
        assert_eq!(parse_axis_device("joy_axis5"), Some(5));
        assert_eq!(parse_axis_device("joy_axis6"), None, "out of range");
        assert_eq!(parse_axis_device("joy_axis"), None);
    }

    #[test]
    fn axis_actions_exclude_console_commands() {
        assert_eq!(
            AxisAction::parse("move_forward"),
            Some(AxisAction::MoveForward)
        );
        assert_eq!(
            AxisAction::parse("+jump"),
            None,
            "commands are not axis targets"
        );
        assert_eq!(AxisAction::parse("jump"), None);
    }

    #[test]
    fn axis_values_deadzone_move_and_leave_look_raw() {
        let binds = Binds::new();
        binds.set_axis(0, AxisAction::MoveSide, 1.0);
        binds.set_axis(1, AxisAction::MoveForward, -1.0);
        binds.set_axis(2, AxisAction::LookYaw, 1.0);
        binds.set_axis(3, AxisAction::LookPitch, -1.0);

        let mut input = Input::new();
        input.set_joy_axis(0, 0.5);
        input.set_joy_axis(1, 1.0);
        input.set_joy_axis(2, -0.3);
        input.set_joy_axis(3, 0.05);

        let v = binds.axis_values(&input);
        // Deadzoned + rescaled: (0.5 - 0.15) / 0.85.
        assert!((v.move_side - 0.411_764_7).abs() < 1e-5, "{}", v.move_side);
        // Sign from the binding, full deflection passes through.
        assert!((v.move_forward + 1.0).abs() < 1e-6);
        // Look is raw: negative stays negative, and the binding sign applies.
        assert!((v.look_yaw + 0.3).abs() < 1e-6);
        assert!((v.look_pitch + 0.05).abs() < 1e-6);
    }

    #[test]
    fn axis_values_zero_inside_deadzone() {
        let binds = Binds::new();
        binds.set_axis(0, AxisAction::MoveSide, 1.0);
        let mut input = Input::new();
        input.set_joy_axis(0, 0.1);
        assert_eq!(binds.axis_values(&input).move_side, 0.0);
    }

    #[test]
    fn unbindall_clears_axes_too() {
        let binds = Binds::new();
        binds.set_axis(0, AxisAction::MoveSide, 1.0);
        binds.set(input::VK_JOY_A, "+jump".into());
        binds.clear();
        assert!(binds.list_axis().is_empty());
        assert!(binds.list().is_empty());
    }
}
