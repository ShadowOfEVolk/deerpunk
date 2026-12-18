//! fastpanel (`fp_*`): a host-Nuklear overlay listing chosen cvars
//! (checkbox / enum selector / slider) and console commands (buttons). The
//! item list is session state owned by [`crate::client_engine::ClientEngine`]
//! and rebuilt from config files: `fp_clear` + a list of `fp_add …`.
//!
//! Values are read from the cvar system every frame and written back through
//! [`CvarSystem::set`] on change, so archive / latched semantics stay the
//! cvar system's. `fp_show` and `fp_pos` are archived (visibility and anchor
//! survive a restart); the item list itself is rebuilt from config files.

deerpunk_engine_common::cvar_def!(
    "fp_show",
    "0",
    "Show the fastpanel (populate with fp_clear / fp_add; toggle with fp_toggle).",
    ARCHIVE
);
deerpunk_engine_common::cvar_def!(
    "fp_pos",
    "rt",
    "fastpanel anchor: lt|ct|rt|lb|cb|rb.",
    ARCHIVE
);

use deerpunk_engine_common::console_cmd::ConsoleCmdSink;
use deerpunk_engine_common::cvar::CvarSystem;
use deerpunk_engine_common::cvar_def::CvarDef;
use deerpunk_engine_common::cvar_def::ARCHIVE;
use deerpunk_engine_renderer::host_ui as ui;

/// Fixed panel width in pixels.
const PANEL_W: f32 = 260.0;
/// The list scrolls in a group once it outgrows this fraction of the screen height.
const MAX_HEIGHT_FRACTION: f32 = 0.6;
/// Rough Nuklear title bar height, subtracted from the window height for the scroll group.
const TITLE_BAR_H: f32 = 32.0;
const SCREEN_MARGIN: f32 = 8.0;

/// How one cvar row is edited.
#[derive(Clone, Debug, PartialEq)]
pub enum PanelItemKind {
    /// Checkbox, writes "0" / "1".
    Bool,
    /// Selector cycling through the listed values.
    Enum(Vec<String>),
    /// Slider over `[min, max]` with the given step.
    Range { min: f32, max: f32, step: f32 },
}

/// One ordered row of the panel.
#[derive(Clone, Debug, PartialEq)]
pub enum PanelItem {
    /// Non-interactive header row.
    Title(String),
    Cvar {
        name: String,
        /// Defaults to the cvar name.
        label: String,
        kind: PanelItemKind,
    },
    /// Button that runs a console command line (queued like the console does).
    Command {
        line: String,
        /// Defaults to the command text.
        label: String,
    },
}

impl PanelItem {
    /// One-line description for `fp_add` logging ("cvar r_shadows as checkbox").
    pub fn describe(&self) -> String {
        match self {
            PanelItem::Title(text) => format!("title '{text}'"),
            PanelItem::Cvar { name, kind, .. } => match kind {
                PanelItemKind::Bool => format!("cvar {name} as checkbox"),
                PanelItemKind::Enum(values) => {
                    format!("cvar {name} as enum ({})", values.join(","))
                }
                PanelItemKind::Range { min, max, step } => {
                    format!("cvar {name} as range {min}..{max} step {step}")
                }
            },
            PanelItem::Command { line, label } => {
                if label == line {
                    format!("cmd '{line}'")
                } else {
                    format!("cmd '{line}' as '{label}'")
                }
            }
        }
    }
}

#[derive(Default)]
pub struct Fastpanel {
    items: Vec<PanelItem>,
    /// The draw loop only runs with a real renderer frame; log the first one
    /// with the item count so headless runs can confirm the panel is alive.
    logged_first_draw: bool,
    /// Screen rect of the last drawn frame (`x, y, w, h`), for the pointer
    /// routing decision. Stale only while hidden — and the decision requires
    /// the panel to be open anyway.
    last_rect: Option<[f32; 4]>,
}

impl Fastpanel {
    /// Pure pointer-routing decision: `true` when an open fastpanel with a
    /// known last-drawn rect contains the pointer. Swallowed events go to
    /// Nuklear; everything outside flows to RmlUi as with the panel closed.
    pub fn swallows_pointer(open: bool, rect: Option<[f32; 4]>, mx: f32, my: f32) -> bool {
        open && Self::contains_point(rect, mx, my)
    }

    /// Top-left inclusive, bottom-right exclusive.
    fn contains_point(rect: Option<[f32; 4]>, mx: f32, my: f32) -> bool {
        match rect {
            Some([x, y, w, h]) => mx >= x && mx < x + w && my >= y && my < y + h,
            None => false,
        }
    }

    /// Screen rect of the last drawn frame, for the input routing sites.
    pub fn last_rect(&self) -> Option<[f32; 4]> {
        self.last_rect
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn add(&mut self, item: PanelItem) {
        self.items.push(item);
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn visible(cvar: &CvarSystem) -> bool {
        cvar.get_bool_or("fp_show", false)
    }

    pub fn set_visible(cvar: &CvarSystem, on: bool) {
        let _ = cvar.set("fp_show", if on { "1" } else { "0" });
    }

    /// Nuklear widgets — must run between `host_ui_begin_frame` and
    /// `host_ui_end_frame`. Draws nothing while `fp_show` is 0.
    pub fn tick_draw(&mut self, cvar: &CvarSystem, cmd: &impl ConsoleCmdSink) {
        if !Self::visible(cvar) {
            return;
        }
        self.draw(cvar, cmd);
    }

    fn draw(&mut self, cvar: &CvarSystem, cmd: &impl ConsoleCmdSink) {
        let [sw, sh] = ui::screen();
        let h = self
            .estimated_height()
            .clamp(60.0, sh * MAX_HEIGHT_FRACTION);
        let pos = cvar.get_string("fp_pos").unwrap_or_else(|| "rt".into());
        let (x, y) = anchor_rect(&pos, sw, sh, PANEL_W, h);
        self.last_rect = Some([x, y, PANEL_W, h]);
        if !ui::begin_anchored_panel("fastpanel", x, y, PANEL_W, h) {
            return;
        }
        if ui::group_begin("##fp-scroll", (h - TITLE_BAR_H).max(40.0)) {
            for item in &self.items {
                match item {
                    PanelItem::Title(text) => {
                        ui::label_colored(text, [0.55, 0.75, 0.95, 1.0]);
                    }
                    PanelItem::Cvar { name, label, kind } => match kind {
                        PanelItemKind::Bool => {
                            let mut active = cvar.get_bool_or(name, false);
                            if ui::checkbox(label, &mut active) {
                                let _ = cvar.set(name, if active { "1" } else { "0" });
                            }
                        }
                        PanelItemKind::Enum(values) => {
                            ui::label_colored(label, DIM);
                            let cur = cvar.get_string(name).unwrap_or_default();
                            let shown = match values.iter().position(|v| *v == cur) {
                                Some(i) => values[i].as_str(),
                                None if cur.is_empty() => "?",
                                None => cur.as_str(),
                            };
                            let dir = ui::enum_row(shown, 22.0);
                            if dir != 0 {
                                cycle_enum(cvar, name, values, dir);
                            }
                        }
                        PanelItemKind::Range { min, max, step } => {
                            ui::label_colored(label, DIM);
                            let cur = cvar.get_f32_or(name, *min).clamp(*min, *max);
                            if let Some(moved) = ui::slider_float(cur, *min, *max, *step) {
                                let _ = cvar.set(name, &fmt_f32(moved));
                            }
                        }
                    },
                    PanelItem::Command { line, label } => {
                        if ui::button(label) {
                            cmd.cmd_add(line.clone());
                            cmd.cmd_process();
                        }
                    }
                }
            }
            ui::group_end("##fp-scroll", false);
        }
        ui::end_window();
        if !self.logged_first_draw {
            self.logged_first_draw = true;
            log::debug!("[fastpanel] panel draw: {} items", self.items.len());
        }
    }

    /// Rough content height so a short list hugs its rows; the scroll group
    /// takes over past [`MAX_HEIGHT_FRACTION`] of the screen.
    fn estimated_height(&self) -> f32 {
        let rows: f32 = self
            .items
            .iter()
            .map(|item| match item {
                PanelItem::Title(_) => 18.0,
                PanelItem::Cvar { kind, .. } => match kind {
                    PanelItemKind::Bool => 20.0,
                    PanelItemKind::Enum(_) => 38.0,
                    PanelItemKind::Range { .. } => 36.0,
                },
                PanelItem::Command { .. } => 24.0,
            })
            .sum();
        rows + 12.0
    }
}

const DIM: [f32; 4] = [0.65, 0.65, 0.68, 1.0];

/// Set a bool cvar from a checkbox (write-back helper, shared with tests).
pub fn apply_bool(cvar: &CvarSystem, name: &str, on: bool) {
    let _ = cvar.set(name, if on { "1" } else { "0" });
}

/// Move an enum cvar `dir` steps through `values` (wrapping); values outside
/// the list start at index 0. Returns the value written, if any.
pub fn cycle_enum(cvar: &CvarSystem, name: &str, values: &[String], dir: i32) -> Option<String> {
    if values.is_empty() {
        return None;
    }
    let cur = cvar.get_string(name)?;
    let n = values.len() as i32;
    let idx = values
        .iter()
        .position(|v| *v == cur)
        .map(|i| i as i32)
        .unwrap_or(-1);
    let next = if idx < 0 {
        0
    } else {
        (idx + dir).rem_euclid(n) as usize
    };
    let value = values[next].clone();
    let _ = cvar.set(name, &value);
    Some(value)
}

/// Write a range cvar back as a compact decimal string (write-back helper).
pub fn set_range(cvar: &CvarSystem, name: &str, value: f32) {
    let _ = cvar.set(name, &fmt_f32(value));
}

/// `0.1` not `0.10000002`, `1` not `1.0000` — cvars are strings.
fn fmt_f32(value: f32) -> String {
    let r = (value * 10000.0).round() / 10000.0;
    if r == r.trunc() && r.abs() < 1.0e9 {
        format!("{}", r as i64)
    } else {
        format!("{r}")
    }
}

/// Anchor rect for a `lt|ct|rt|lb|cb|rb` position; anything else anchors top right.
fn anchor_rect(pos: &str, sw: f32, sh: f32, w: f32, h: f32) -> (f32, f32) {
    let (ax, ay) = match pos.trim().to_ascii_lowercase().as_str() {
        "lt" => (0.0, 0.0),
        "ct" => (0.5, 0.0),
        "rt" => (1.0, 0.0),
        "lb" => (0.0, 1.0),
        "cb" => (0.5, 1.0),
        "rb" => (1.0, 1.0),
        _ => (1.0, 0.0),
    };
    let x = match ax {
        0.0 => SCREEN_MARGIN,
        0.5 => (sw - w) * 0.5,
        _ => sw - w - SCREEN_MARGIN,
    };
    let y = match ay {
        0.0 => SCREEN_MARGIN,
        0.5 => (sh - h) * 0.5,
        _ => sh - h - SCREEN_MARGIN,
    };
    (x, y)
}

/// Static default of a link-time cvar (`None` for runtime-created cvars).
fn static_default(name: &str) -> Option<&'static str> {
    inventory::iter::<CvarDef>()
        .find(|d| d.name == name)
        .map(|d| d.default)
}

/// Parse one `fp_add` argument list (after the command name). The tokenizer
/// already stripped quotes, so quoted arguments arrive as single tokens.
pub fn parse_add(args: &[&str], cvar: &CvarSystem) -> Result<PanelItem, String> {
    match args.first().copied() {
        Some("cvar") => parse_add_cvar(&args[1..], cvar),
        Some("cmd") => parse_add_cmd(&args[1..]),
        Some("title") => parse_add_title(&args[1..]),
        Some(other) => Err(format!(
            "fp_add: unknown kind '{other}' (expected cvar|cmd|title)"
        )),
        None => Err("fp_add: expected kind cvar|cmd|title".into()),
    }
}

fn parse_add_cvar(args: &[&str], cvar: &CvarSystem) -> Result<PanelItem, String> {
    let Some(name) = args.first().copied() else {
        return Err("fp_add cvar: missing cvar name".into());
    };
    if !cvar.contains(name) {
        return Err(format!("fp_add cvar: unknown cvar '{name}'"));
    }
    let rest = &args[1..];
    match rest.first().copied() {
        Some("enum") => {
            let Some(list) = rest.get(1).copied() else {
                return Err(format!("fp_add cvar {name}: enum needs a comma-separated value list"));
            };
            let values: Vec<String> = list
                .split(',')
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(String::from)
                .collect();
            if values.is_empty() {
                return Err(format!("fp_add cvar {name}: empty enum value list"));
            }
            let label = opt_label(name, &rest[2..])?;
            Ok(PanelItem::Cvar { name: name.into(), label, kind: PanelItemKind::Enum(values) })
        }
        Some("range") => {
            let num = |i: usize| rest.get(i).and_then(|v| v.parse::<f32>().ok());
            let (min, max, step) = (num(1), num(2), num(3));
            let (Some(min), Some(max), Some(step)) = (min, max, step) else {
                return Err(format!("fp_add cvar {name}: range needs <min> <max> <step>"));
            };
            if !min.is_finite() || !max.is_finite() || !step.is_finite() || min >= max || step <= 0.0
            {
                return Err(format!("fp_add cvar {name}: invalid range {min}..{max} step {step}"));
            }
            let label = opt_label(name, &rest[4..])?;
            Ok(PanelItem::Cvar {
                name: name.into(),
                label,
                kind: PanelItemKind::Range { min, max, step },
            })
        }
        // Strict kind slot: `enum` / `range`, or nothing for a checkbox.
        // Any other token is refused so config typos cannot silently add a
        // mislabeled checkbox.
        Some(other) => Err(format!(
            "fp_add cvar {name}: unknown kind '{other}' (expected enum|range, or omit for a checkbox)"
        )),
        None => {
            // No kind: checkbox when the cvar's static default is 0 / 1.
            let Some(default) = static_default(name) else {
                return Err(format!(
                    "fp_add cvar {name}: no static default — specify enum or range explicitly"
                ));
            };
            if default != "0" && default != "1" {
                return Err(format!(
                    "fp_add cvar {name}: default '{default}' is not 0/1 — specify enum or range"
                ));
            }
            Ok(PanelItem::Cvar {
                name: name.into(),
                label: name.into(),
                kind: PanelItemKind::Bool,
            })
        }
    }
}

/// Optional trailing label token; more than one token is a quoting mistake.
fn opt_label(default: &str, rest: &[&str]) -> Result<String, String> {
    match rest {
        [] => Ok(default.to_string()),
        [label] => Ok((*label).to_string()),
        _ => Err("fp_add: too many tokens — quote labels containing spaces".into()),
    }
}

fn parse_add_cmd(args: &[&str]) -> Result<PanelItem, String> {
    let Some(line) = args.first().copied() else {
        return Err("fp_add cmd: missing command (quote it when it contains spaces)".into());
    };
    if line.trim().is_empty() {
        return Err("fp_add cmd: empty command".into());
    }
    let label = opt_label(line, &args[1..])?;
    Ok(PanelItem::Command {
        line: line.into(),
        label,
    })
}

fn parse_add_title(args: &[&str]) -> Result<PanelItem, String> {
    if args.is_empty() {
        return Err("fp_add title: missing text".into());
    }
    // Free text: tokens the user left unquoted still form one header row.
    Ok(PanelItem::Title(args.join(" ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All cvar defs of every linked crate; the ones used here live in this
    /// crate, so the test binary always has them.
    fn cvars() -> CvarSystem {
        let cvar = CvarSystem::new();
        cvar.ensure_initialized();
        cvar
    }

    fn enum_values(item: &PanelItem) -> &[String] {
        match item {
            PanelItem::Cvar {
                kind: PanelItemKind::Enum(values),
                ..
            } => values,
            other => panic!("expected enum item, got {other:?}"),
        }
    }

    #[test]
    fn bool_form_infers_from_default() {
        let cvar = cvars();
        // cl_showfps default "0".
        let item = parse_add(&["cvar", "cl_showfps"], &cvar).unwrap();
        assert_eq!(
            item,
            PanelItem::Cvar {
                name: "cl_showfps".into(),
                label: "cl_showfps".into(),
                kind: PanelItemKind::Bool,
            }
        );
        // The checkbox label is always the cvar name — a bare token in the
        // kind slot is refused (see invalid_kind_is_refused).
    }

    #[test]
    fn non_bool_default_without_kind_is_refused() {
        let cvar = cvars();
        // r_particles_max default "1048576".
        let err = parse_add(&["cvar", "r_particles_max"], &cvar).unwrap_err();
        assert!(err.contains("enum or range"), "{err}");
    }

    #[test]
    fn enum_form_numeric_and_string() {
        let cvar = cvars();
        let item = parse_add(
            &["cvar", "r_particles_max", "enum", "1024, 65536,1048576"],
            &cvar,
        )
        .unwrap();
        assert_eq!(enum_values(&item), ["1024", "65536", "1048576"]);
        let item = parse_add(
            &["cvar", "r_particles_max", "enum", "cpu,gpu", "Sort"],
            &cvar,
        )
        .unwrap();
        assert_eq!(enum_values(&item), ["cpu", "gpu"]);
        match item {
            PanelItem::Cvar { label, .. } => assert_eq!(label, "Sort"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn enum_form_empty_list_is_refused() {
        let cvar = cvars();
        let err = parse_add(&["cvar", "r_particles_max", "enum", ",,,"], &cvar).unwrap_err();
        assert!(err.contains("empty enum"), "{err}");
        let err = parse_add(&["cvar", "r_particles_max", "enum"], &cvar).unwrap_err();
        assert!(err.contains("value list"), "{err}");
    }

    #[test]
    fn range_form_and_validation() {
        let cvar = cvars();
        let item = parse_add(
            &[
                "cvar",
                "r_particles_max",
                "range",
                "0",
                "0.5",
                "0.01",
                "Pool",
            ],
            &cvar,
        )
        .unwrap();
        match item {
            PanelItem::Cvar {
                label,
                kind: PanelItemKind::Range { min, max, step },
                ..
            } => {
                assert_eq!(label, "Pool");
                assert_eq!((min, max, step), (0.0, 0.5, 0.01));
            }
            other => panic!("{other:?}"),
        }
        for bad in [
            vec!["cvar", "r_particles_max", "range", "1", "0", "0.1"],
            vec!["cvar", "r_particles_max", "range", "0", "1", "0"],
            vec!["cvar", "r_particles_max", "range", "0", "1", "x"],
            vec!["cvar", "r_particles_max", "range", "0", "1"],
        ] {
            assert!(parse_add(&bad, &cvar).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn unknown_cvar_is_refused_without_an_item() {
        let cvar = cvars();
        for args in [
            vec!["cvar", "no_such_cvar"],
            vec!["cvar", "no_such_cvar", "enum", "1,2"],
            vec!["cvar", "no_such_cvar", "range", "0", "1", "1"],
        ] {
            let err = parse_add(&args, &cvar).unwrap_err();
            assert!(err.contains("unknown cvar"), "{err}");
        }
    }

    #[test]
    fn invalid_kind_is_refused() {
        let cvar = cvars();
        let err = parse_add(&["cvar", "cl_showfps", "bogus"], &cvar).unwrap_err();
        assert!(err.contains("unknown kind"), "{err}");
        let err = parse_add(&["what", "ever"], &cvar).unwrap_err();
        assert!(err.contains("unknown kind"), "{err}");
        let err = parse_add(&[], &cvar).unwrap_err();
        assert!(err.contains("expected kind"), "{err}");
    }

    #[test]
    fn quoted_command_with_spaces_and_label() {
        let cvar = cvars();
        let item = parse_add(&["cmd", "tod night", "Time: night"], &cvar).unwrap();
        assert_eq!(
            item,
            PanelItem::Command {
                line: "tod night".into(),
                label: "Time: night".into(),
            }
        );
        // No label → defaults to the command text.
        let item = parse_add(&["cmd", "test occlusion"], &cvar).unwrap();
        assert_eq!(
            item,
            PanelItem::Command {
                line: "test occlusion".into(),
                label: "test occlusion".into(),
            }
        );
        // A third token means the command was not quoted.
        assert!(parse_add(&["cmd", "a", "b", "c"], &cvar).is_err());
        assert!(parse_add(&["cmd"], &cvar).is_err());
        assert!(parse_add(&["cmd", "  "], &cvar).is_err());
    }

    #[test]
    fn title_rows() {
        let cvar = cvars();
        assert_eq!(
            parse_add(&["title", "Renderer"], &cvar).unwrap(),
            PanelItem::Title("Renderer".into())
        );
        assert_eq!(
            parse_add(&["title", "Scene", "stuff"], &cvar).unwrap(),
            PanelItem::Title("Scene stuff".into())
        );
        assert!(parse_add(&["title"], &cvar).is_err());
    }

    #[test]
    fn enum_cycle_wraps_and_snaps_to_first() {
        let cvar = cvars();
        cvar.set_or_create("fp_test_enum", "1024");
        let values: Vec<String> = ["512", "1024", "2048", "4096"].map(String::from).to_vec();
        assert_eq!(
            cycle_enum(&cvar, "fp_test_enum", &values, 1).as_deref(),
            Some("2048")
        );
        assert_eq!(
            cycle_enum(&cvar, "fp_test_enum", &values, 1).as_deref(),
            Some("4096")
        );
        assert_eq!(
            cycle_enum(&cvar, "fp_test_enum", &values, 1).as_deref(),
            Some("512")
        );
        assert_eq!(
            cycle_enum(&cvar, "fp_test_enum", &values, -1).as_deref(),
            Some("4096")
        );
        // Current value outside the list → first entry.
        cvar.set_or_create("fp_test_enum", "99");
        assert_eq!(
            cycle_enum(&cvar, "fp_test_enum", &values, -1).as_deref(),
            Some("512")
        );
    }

    #[test]
    fn bool_and_range_write_back_round_trip() {
        let cvar = cvars();
        cvar.set_or_create("fp_test_bool", "1");
        apply_bool(&cvar, "fp_test_bool", false);
        assert_eq!(cvar.get_string("fp_test_bool").as_deref(), Some("0"));
        apply_bool(&cvar, "fp_test_bool", true);
        assert_eq!(cvar.get_bool_or("fp_test_bool", false), true);

        cvar.set_or_create("fp_test_range", "0");
        set_range(&cvar, "fp_test_range", 0.05);
        assert_eq!(cvar.get_string("fp_test_range").as_deref(), Some("0.05"));
        assert_eq!(cvar.get_f32_or("fp_test_range", -1.0), 0.05);
        set_range(&cvar, "fp_test_range", 1.0);
        assert_eq!(cvar.get_string("fp_test_range").as_deref(), Some("1"));
        assert_eq!(cvar.get_f32_or("fp_test_range", -1.0), 1.0);
    }

    #[test]
    fn float_formatting_is_compact() {
        assert_eq!(fmt_f32(0.1), "0.1");
        assert_eq!(fmt_f32(0.300_000_01), "0.3");
        assert_eq!(fmt_f32(1.0), "1");
        assert_eq!(fmt_f32(2048.0), "2048");
    }

    #[test]
    fn panel_clear_and_visibility() {
        let cvar = cvars();
        let mut panel = Fastpanel::default();
        assert!(panel.is_empty());
        panel.add(parse_add(&["title", "Renderer"], &cvar).unwrap());
        panel.add(parse_add(&["cvar", "cl_showfps"], &cvar).unwrap());
        assert_eq!(panel.items.len(), 2);
        panel.clear();
        assert!(panel.is_empty());

        assert!(!Fastpanel::visible(&cvar));
        Fastpanel::set_visible(&cvar, true);
        assert!(Fastpanel::visible(&cvar));
        Fastpanel::set_visible(&cvar, false);
        assert!(!Fastpanel::visible(&cvar));
    }

    #[test]
    fn pointer_decision_inside_outside_closed() {
        let rect = Some([100.0, 200.0, 260.0, 150.0]);
        // Inside → swallowed.
        assert!(Fastpanel::swallows_pointer(true, rect, 200.0, 250.0));
        // Top-left inclusive, bottom-right exclusive.
        assert!(Fastpanel::swallows_pointer(true, rect, 100.0, 200.0));
        assert!(Fastpanel::swallows_pointer(true, rect, 359.0, 349.0));
        assert!(!Fastpanel::swallows_pointer(true, rect, 360.0, 250.0));
        assert!(!Fastpanel::swallows_pointer(true, rect, 200.0, 350.0));
        // Outside → passed through to RmlUi.
        assert!(!Fastpanel::swallows_pointer(true, rect, 50.0, 250.0));
        assert!(!Fastpanel::swallows_pointer(true, rect, 200.0, 190.0));
        // Closed → always passed.
        assert!(!Fastpanel::swallows_pointer(false, rect, 200.0, 250.0));
        // Never drawn (no rect) → passed even when open.
        assert!(!Fastpanel::swallows_pointer(true, None, 200.0, 250.0));
    }

    #[test]
    fn anchor_rect_corners() {
        let (w, h) = (260.0, 200.0);
        let (sw, sh) = (1280.0, 720.0);
        assert_eq!(anchor_rect("rt", sw, sh, w, h), (1280.0 - 260.0 - 8.0, 8.0));
        assert_eq!(anchor_rect("lt", sw, sh, w, h), (8.0, 8.0));
        assert_eq!(
            anchor_rect("cb", sw, sh, w, h),
            ((1280.0 - 260.0) / 2.0, 720.0 - 200.0 - 8.0)
        );
        // Unknown anchor falls back to top right.
        assert_eq!(
            anchor_rect("bogus", sw, sh, w, h),
            (1280.0 - 260.0 - 8.0, 8.0)
        );
    }
}
