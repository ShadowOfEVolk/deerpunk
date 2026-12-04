//! In-game Nuklear console (GoldSrc/Source style). Cvar: `cl_console_show`.
//!
//! Source-style layout, all heights derived from [`ConsoleLayout::compute`]
//! before any widget call: the log (wrapped, level-colored, scrollable) on
//! top, the autocomplete suggestions in their own block between log and
//! input, the `] <input>` line at the bottom. The suggestion block reserves
//! its own height, so rows can never spill onto the input line.

deerpunk_engine_common::cvar_def!(
    "cl_console_show",
    "0",
    "Show in-game Nuklear console (1=visible). Toggle with ~."
);

// Developer helper for captures and tests: seed the console input with this
// text whenever the console opens (e.g. `cl_console_prefill "r_"` before a
// `shot_ui` to exercise the suggestion block). Not used by normal play.
deerpunk_engine_common::cvar_def!(
    "cl_console_prefill",
    "",
    "Dev helper: seed the in-game console input with this text when it opens."
);

use deerpunk_engine_common::console_cmd::ConsoleCmdSink;
use deerpunk_engine_common::cvar::CvarSystem;
use deerpunk_engine_common::input::{
    Input, KEY_DOWN, KEY_ESCAPE, KEY_GRAVE, KEY_L, KEY_LCTRL, KEY_LSHIFT, KEY_PAGE_DOWN,
    KEY_PAGE_UP, KEY_RCTRL, KEY_RSHIFT, KEY_TAB, KEY_UP,
};
use deerpunk_engine_common::logger;
use deerpunk_engine_renderer::host_ui;

const INPUT_CAP: usize = 512;
const HISTORY_CAP: usize = 128;
const LINE_TMP: usize = 64;

const LOG_ID: &str = "console-log";
const SUGGESTION_ID: &str = "console-suggestions";
const PROMPT: &str = "] ";

/// Suggestion rows shown before the block scrolls.
const MAX_SUGGESTION_ROWS: usize = 8;
/// Log lines the layout always keeps on screen when the window allows it.
const MIN_LOG_ROWS: u32 = 4;
/// Console height as a fraction of the screen before the log is shrunk.
const SCREEN_FRACTION: f32 = 0.6;

// Style constants mirrored by `console_style_push` in `host_ui_bind.c` —
// keep the two in sync.
const WINDOW_PAD_X: f32 = 8.0;
const WINDOW_PAD_Y: f32 = 6.0;
/// Vertical gap between the log / suggestion / input rows (nuklear spacing).
const ROW_GAP_Y: f32 = 2.0;
/// Inner padding of a nuklear group (nuklear `window.group_padding`).
const GROUP_PAD_Y: f32 = 4.0;
const GROUP_PAD_X: f32 = 4.0;
/// Both borders of one group (1 px each side).
const GROUP_BORDER: f32 = 2.0;
/// Total vertical overhead of one group (padding + borders).
const GROUP_CHROME_Y: f32 = 2.0 * GROUP_PAD_Y + GROUP_BORDER;
/// Total horizontal overhead of one group.
const GROUP_CHROME_X: f32 = 2.0 * GROUP_PAD_X + GROUP_BORDER;
/// Console scrollbar width (nuklear `window.scrollbar_size` in the style).
const SCROLLBAR_W: f32 = 12.0;
/// Vertical padding inside the edit field (matches ROW_PAD_Y so the input
/// row is at least one text row tall).
const INPUT_PAD_Y: f32 = 6.0;
/// Vertical padding inside a text row (enough for glyph descenders at every
/// baked size; the last row of a group clips against the group border).
const ROW_PAD_Y: f32 = 6.0;
/// Safety margin under the input row, absorbed by the (internally clipped)
/// log group, so the input line cannot clip if nuklear needs a pixel more
/// than the arithmetic predicts.
const EXTRA_SLACK: f32 = 4.0;

/// Geometry for one console frame, computed before any widget call so the
/// three blocks cannot overlap: `input_y >= log_y_end + ROW_GAP_Y +
/// suggestion_h`, and the input row always fits inside the window.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ConsoleLayout {
    window_w: f32,
    window_h: f32,
    /// Log group height; at least [`MIN_LOG_ROWS`] text lines whenever the
    /// screen allows it, never negative.
    log_h: f32,
    /// Width available to log text without / with the scrollbar visible.
    log_wrap_w: f32,
    log_wrap_w_scrollbar: f32,
    /// Height of one text row (log lines and suggestion rows).
    line_h: f32,
    /// Suggestion rows shown before the block scrolls
    /// (`<= MAX_SUGGESTION_ROWS`).
    suggestion_visible: usize,
    /// Reserved height of the suggestion block (0 without suggestions).
    suggestion_h: f32,
    input_h: f32,
    /// Top edge of the input row, strictly below log and suggestions.
    input_y: f32,
    /// Bottom edge of the log group.
    log_y_end: f32,
}

impl ConsoleLayout {
    fn compute(sw: f32, sh: f32, font_h: f32, suggestion_count: usize) -> Self {
        let font_h = font_h.max(1.0);
        let line_h = font_h + 2.0 * ROW_PAD_Y;
        let input_h = font_h + 2.0 * INPUT_PAD_Y;
        let window_w = sw.max(240.0);
        let inner_w = (window_w - 2.0 * WINDOW_PAD_X).max(80.0);
        let log_wrap_w = (inner_w - GROUP_CHROME_X).max(80.0);
        let log_wrap_w_scrollbar = (log_wrap_w - SCROLLBAR_W).max(80.0);
        let gaps = if suggestion_count > 0 { 2.0 } else { 1.0 } * ROW_GAP_Y;
        let chrome = 2.0 * WINDOW_PAD_Y + 2.0 * GROUP_CHROME_Y + gaps + EXTRA_SLACK;

        // Suggestion rows: at most MAX_SUGGESTION_ROWS, and never so many
        // that the input line would not fit on the screen.
        let rows_on_screen = ((sh.max(1.0) - chrome - input_h) / line_h) as usize;
        let suggestion_visible = suggestion_count
            .min(MAX_SUGGESTION_ROWS)
            .min(rows_on_screen);
        // The suggestion group's own height must cover its rows, the
        // nuklear row spacing between them, and its padding and borders,
        // or the last row clips.
        let suggestion_h = if suggestion_visible > 0 {
            suggestion_visible as f32 * line_h
                + (suggestion_visible - 1) as f32 * ROW_GAP_Y
                + GROUP_CHROME_Y
        } else {
            0.0
        };

        let top_pad = WINDOW_PAD_Y;
        let bottom_pad = WINDOW_PAD_Y + EXTRA_SLACK;
        let fixed = top_pad + bottom_pad + gaps + suggestion_h + input_h;
        let min_window_h = fixed + MIN_LOG_ROWS as f32 * line_h;
        let window_h = (sh * SCREEN_FRACTION)
            .max(min_window_h)
            .min(sh.max(1.0))
            .max(fixed);
        let log_h = (window_h - fixed).max(0.0);
        let log_y_end = top_pad + log_h;
        let input_y = if suggestion_h > 0.0 {
            log_y_end + ROW_GAP_Y + suggestion_h + ROW_GAP_Y
        } else {
            log_y_end + ROW_GAP_Y
        };
        Self {
            window_w,
            window_h,
            log_h,
            log_wrap_w,
            log_wrap_w_scrollbar,
            line_h,
            suggestion_visible,
            suggestion_h,
            input_h,
            input_y,
            log_y_end,
        }
    }
}

/// Wrapped line count for a measured text width (at least one line).
fn wrap_rows(width: f32, avail: f32) -> u32 {
    if width <= 0.0 || avail <= 0.0 {
        return 1;
    }
    ((width / avail).ceil() as u32).max(1)
}

/// One log line prepared for display: text, level color, measured width and
/// the wrapped row count it occupies.
#[derive(Default)]
struct LogRow {
    text: String,
    color: [f32; 4],
    width: f32,
    rows: u32,
}

pub struct Console {
    input_buf: [u8; INPUT_CAP],
    grave_down: bool,
    escape_down: bool,
    history: Vec<String>,
    /// Index into `history` for Up/Down navigation (`history.len()` = draft line).
    history_nav: usize,
    completion_names: Vec<String>,
    /// Tab-completion cycle index into current `autocomplete_candidates()`.
    completion_pick: usize,
    /// Auto-scroll log to bottom until the user scrolls up.
    log_follow_tail: bool,
    /// Log scroll offset last frame; while tailing, the bottom offset only
    /// grows, so a decrease can only be the user wheeling up.
    log_prev_sy: u32,
    /// Whole log pages pending from PageUp/PageDown (+ = up).
    pending_log_page: i32,
    /// Last frame ended with a page down that may have hit the bottom.
    paged_down: bool,
    /// Re-anchor the suggestion scroll to keep the picked row visible.
    sug_scroll_dirty: bool,
    /// The input text was replaced programmatically this frame (prefill,
    /// Tab completion, history): park the caret at the new text end before
    /// the edit widget runs.
    refocus_input: bool,
    /// Ctrl+L pressed this frame: clear the log before drawing.
    clear_log: bool,
    /// Prepared log rows, reused across frames (`for_each_line` order).
    log_rows: Vec<LogRow>,
    /// Visible last frame, for the opening transition (`cl_console_prefill`).
    was_visible: bool,
    prev_up: bool,
    prev_down: bool,
    prev_tab: bool,
    prev_page_up: bool,
    prev_page_down: bool,
    prev_ctrl_l: bool,
    edge_up: bool,
    edge_down: bool,
    edge_tab: bool,
    /// Modifier samples for this frame (Shift+Tab backwards, Ctrl chords).
    edge_shift: bool,
    edge_ctrl: bool,
}

impl Console {
    pub fn new() -> Self {
        Self {
            input_buf: [0; INPUT_CAP],
            grave_down: false,
            escape_down: false,
            history: Vec::new(),
            history_nav: 0,
            completion_names: Vec::new(),
            completion_pick: 0,
            log_follow_tail: true,
            log_prev_sy: 0,
            pending_log_page: 0,
            paged_down: false,
            sug_scroll_dirty: false,
            refocus_input: false,
            clear_log: false,
            log_rows: Vec::new(),
            was_visible: false,
            prev_up: false,
            prev_down: false,
            prev_tab: false,
            prev_page_up: false,
            prev_page_down: false,
            prev_ctrl_l: false,
            edge_up: false,
            edge_down: false,
            edge_tab: false,
            edge_shift: false,
            edge_ctrl: false,
        }
    }

    pub fn visible(cvar: &CvarSystem) -> bool {
        cvar.get_bool_or("cl_console_show", false)
    }

    pub fn set_visible(cvar: &CvarSystem, on: bool) {
        let _ = cvar.set("cl_console_show", if on { "1" } else { "0" });
    }

    /// Toggle (`~`) / close (Esc). Call before gamelib frame. Does not draw.
    pub fn tick_input(&mut self, cvar: &CvarSystem, input: &mut Input) {
        let grave = input.is_down(KEY_GRAVE);
        let escape = input.is_down(KEY_ESCAPE);
        if grave && !self.grave_down {
            let on = !Self::visible(cvar);
            Self::set_visible(cvar, on);
            if on {
                self.on_opened();
            } else {
                self.on_closed();
            }
            // Swallow the `~` keystroke so it does not land in the input line.
            let mut dump = [0u8; LINE_TMP];
            let _ = input.take_text(&mut dump);
        } else if escape && !self.escape_down && Self::visible(cvar) {
            Self::set_visible(cvar, false);
            self.on_closed();
        }
        self.grave_down = grave;
        self.escape_down = escape;
    }

    fn on_opened(&mut self) {
        self.input_buf = [0; INPUT_CAP];
        self.history_nav = self.history.len();
        self.log_follow_tail = true;
        self.completion_pick = 0;
        self.pending_log_page = 0;
        self.paged_down = false;
    }

    fn on_closed(&mut self) {
        self.input_buf = [0; INPUT_CAP];
        self.history_nav = self.history.len();
        self.completion_pick = 0;
        self.pending_log_page = 0;
        self.paged_down = false;
    }

    /// Nuklear widgets — must run between `host_ui_begin_frame` and `host_ui_end_frame`.
    pub fn tick_draw(
        &mut self,
        cvar: &CvarSystem,
        cmd: &impl ConsoleCmdSink,
        cvar_sys: &CvarSystem,
    ) {
        if !Self::visible(cvar) {
            self.was_visible = false;
            return;
        }
        if !self.was_visible {
            // Opening transition (also covers `cl_console_show 1` without the
            // key): focus the input, seed the dev prefill, follow the tail.
            self.on_opened();
            let prefill = cvar.get_string("cl_console_prefill").unwrap_or_default();
            if !prefill.is_empty() {
                self.set_input_str(&prefill);
                self.refocus_input = true;
            }
            self.was_visible = true;
        }
        if self.clear_log {
            logger::clear();
            self.clear_log = false;
            self.log_follow_tail = true;
            self.log_prev_sy = 0;
        }
        self.refresh_completion_names(cmd, cvar_sys);
        self.draw(cmd, cvar_sys);
    }

    pub fn tick(
        &mut self,
        cvar: &CvarSystem,
        cmd: &impl ConsoleCmdSink,
        cvar_sys: &CvarSystem,
        input: &mut Input,
    ) {
        self.tick_input(cvar, input);
        self.tick_draw(cvar, cmd, cvar_sys);
    }

    /// Sample the keys the console owns. Runs while the console is open,
    /// before the host clears the keymap for the gamelib.
    pub fn capture_keys(&mut self, input: &deerpunk_engine_common::input::Input) {
        let up = input.is_down(KEY_UP);
        let down = input.is_down(KEY_DOWN);
        let tab = input.is_down(KEY_TAB);
        self.edge_up = up && !self.prev_up;
        self.edge_down = down && !self.prev_down;
        self.edge_tab = tab && !self.prev_tab;
        // Modifiers are samples, not edges: Shift+Tab cycles completions
        // backwards, Ctrl disambiguates chords from plain Up/Down.
        self.edge_shift = input.is_down(KEY_LSHIFT) || input.is_down(KEY_RSHIFT);
        self.edge_ctrl = input.is_down(KEY_LCTRL) || input.is_down(KEY_RCTRL);
        let page_up = input.is_down(KEY_PAGE_UP);
        let page_down = input.is_down(KEY_PAGE_DOWN);
        if page_up && !self.prev_page_up {
            self.pending_log_page += 1;
        }
        if page_down && !self.prev_page_down {
            self.pending_log_page -= 1;
        }
        let ctrl_l = self.edge_ctrl && input.is_down(KEY_L);
        if ctrl_l && !self.prev_ctrl_l {
            self.clear_log = true;
        }
        self.prev_up = up;
        self.prev_down = down;
        self.prev_tab = tab;
        self.prev_page_up = page_up;
        self.prev_page_down = page_down;
        self.prev_ctrl_l = ctrl_l;
    }

    fn refresh_completion_names(&mut self, cmd: &impl ConsoleCmdSink, cvar_sys: &CvarSystem) {
        self.completion_names.clear();
        self.completion_names.extend(cmd.cmd_names());
        for (name, _) in cvar_sys.dump() {
            if !self.completion_names.iter().any(|n| n == &name) {
                self.completion_names.push(name);
            }
        }
        self.completion_names.sort();
    }

    fn input_str(&self) -> &str {
        let end = self
            .input_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(INPUT_CAP);
        std::str::from_utf8(&self.input_buf[..end]).unwrap_or("")
    }

    fn set_input_str(&mut self, s: &str) {
        let bytes = s.as_bytes();
        let n = bytes.len().min(INPUT_CAP - 1);
        self.input_buf[..n].copy_from_slice(&bytes[..n]);
        self.input_buf[n] = 0;
        for i in n + 1..INPUT_CAP {
            self.input_buf[i] = 0;
        }
    }

    fn push_history(&mut self, line: &str) {
        if line.is_empty() {
            return;
        }
        if self.history.last().map(|s| s.as_str()) == Some(line) {
            return;
        }
        self.history.push(line.to_string());
        if self.history.len() > HISTORY_CAP {
            self.history.remove(0);
        }
        self.history_nav = self.history.len();
    }

    fn submit(&mut self, cmd: &impl ConsoleCmdSink) {
        let line = self.input_str().trim().to_string();
        if line.is_empty() {
            return;
        }
        log::info!(target: "console", "{}", line);
        self.push_history(&line);
        cmd.cmd_add(line);
        cmd.cmd_process();
        self.set_input_str("");
        self.history_nav = self.history.len();
        self.completion_pick = 0;
        self.log_follow_tail = true;
        self.log_prev_sy = 0;
    }

    fn autocomplete_candidates(&self, cmd: &impl ConsoleCmdSink) -> Vec<String> {
        let line = self.input_str();
        if line.trim().is_empty() {
            return Vec::new();
        }
        cmd.cmd_autocomplete(line, &self.completion_names)
    }

    fn apply_completion(&mut self, candidate: &str) {
        self.set_input_str(candidate);
        self.refocus_input = true;
    }

    /// Log scroll bookkeeping before the log group opens: detect the user
    /// scrolling up (stops tailing), a page down landing on the bottom
    /// (resumes tailing) and apply pending PageUp/PageDown pages. Runs while
    /// only the console window is open — group scroll offsets are window-level
    /// storage in nuklear.
    fn resolve_log_scroll(&mut self, layout: &ConsoleLayout) {
        let (sx, sy) = host_ui::group_scroll(LOG_ID);
        if self.log_follow_tail && sy < self.log_prev_sy {
            self.log_follow_tail = false;
        }
        if !self.log_follow_tail && self.paged_down && sy == self.log_prev_sy {
            self.log_follow_tail = true;
        }
        self.paged_down = false;
        if self.pending_log_page != 0 {
            let page = self.pending_log_page as f32 * layout.log_h;
            if self.pending_log_page > 0 {
                self.log_follow_tail = false;
            } else {
                self.paged_down = true;
            }
            let target = (sy as f32 + page).max(0.0);
            host_ui::group_scroll_set(LOG_ID, sx, target as u32);
            self.pending_log_page = 0;
        }
        self.log_prev_sy = sy;
    }

    /// Prepare [`Self::log_rows`] for this frame: text, level color, measured
    /// width and wrapped row count.
    fn update_log_rows(&mut self, layout: &ConsoleLayout) {
        let mut idx = 0usize;
        logger::for_each_line(|bytes| {
            let text = String::from_utf8_lossy(bytes);
            let color = match logger::parse_plain_log_line(&text) {
                Some(parsed) => logger::level_ui_color(parsed.level),
                None => logger::console_legacy_ui_color(),
            };
            if idx == self.log_rows.len() {
                self.log_rows.push(LogRow::default());
            }
            let row = &mut self.log_rows[idx];
            row.text.clear();
            row.text.push_str(&text);
            row.color = color;
            row.width = host_ui::console_text_width(&row.text);
            idx += 1;
        });
        self.log_rows.truncate(idx);
        // Wrap against the full text column first; when the rows overflow the
        // log the scrollbar appears and narrows the column, so re-wrap once.
        // Nuklear puts ROW_GAP_Y between consecutive rows.
        let total_rows = |avail: f32| -> u32 {
            self.log_rows
                .iter()
                .map(|row| wrap_rows(row.width, avail))
                .sum()
        };
        let content_h = |rows: u32| -> f32 {
            rows as f32 * layout.line_h + rows.saturating_sub(1) as f32 * ROW_GAP_Y
        };
        let avail = if content_h(total_rows(layout.log_wrap_w)) > layout.log_h {
            layout.log_wrap_w_scrollbar
        } else {
            layout.log_wrap_w
        };
        for row in &mut self.log_rows {
            row.rows = wrap_rows(row.width, avail);
        }
    }

    /// Bring the picked suggestion into the visible band when Tab cycled past
    /// it; manual wheel scrolling is left alone between Tab presses.
    fn anchor_suggestions(&mut self, layout: &ConsoleLayout, count: usize) {
        if !self.sug_scroll_dirty {
            return;
        }
        self.sug_scroll_dirty = false;
        let pick = self.completion_pick.min(count.saturating_sub(1)) as u32;
        let visible = (layout.suggestion_visible as u32).max(1);
        let top_row = pick.saturating_sub(visible - 1);
        host_ui::group_scroll_set(SUGGESTION_ID, 0, (top_row as f32 * layout.line_h) as u32);
    }

    fn draw(&mut self, cmd: &impl ConsoleCmdSink, _cvar_sys: &CvarSystem) {
        let suggestions = self.autocomplete_candidates(cmd);
        let count = suggestions.len();

        // Key edges captured by `capture_keys` earlier this frame.
        if self.edge_tab && count > 0 {
            let idx = self.completion_pick.min(count - 1);
            let pick = suggestions[idx].clone();
            self.apply_completion(&pick);
            self.completion_pick = if self.edge_shift {
                (idx + count - 1) % count
            } else {
                (idx + 1) % count
            };
            self.sug_scroll_dirty = true;
        } else if self.edge_up && !self.edge_ctrl {
            if self.history_nav > 0 {
                self.history_nav -= 1;
                let line = self.history[self.history_nav].clone();
                self.set_input_str(&line);
                self.refocus_input = true;
            }
        } else if self.edge_down && !self.edge_ctrl {
            if self.history_nav + 1 < self.history.len() {
                self.history_nav += 1;
                let line = self.history[self.history_nav].clone();
                self.set_input_str(&line);
                self.refocus_input = true;
            } else {
                self.history_nav = self.history.len();
                self.set_input_str("");
            }
        }
        self.edge_up = false;
        self.edge_down = false;
        self.edge_tab = false;

        let [sw, sh] = host_ui::screen();
        let font_h = host_ui::console_font_height();
        let layout = ConsoleLayout::compute(sw, sh, font_h, count);
        if !host_ui::begin_console(layout.window_w, layout.window_h) {
            // nk_begin keeps the window in the context even when it returns 0;
            // end it so the console style push/pop stays balanced.
            host_ui::end_window();
            return;
        }

        self.resolve_log_scroll(&layout);
        self.update_log_rows(&layout);
        if host_ui::group_begin(LOG_ID, layout.log_h) {
            for row in &self.log_rows {
                let h = layout.line_h * row.rows as f32;
                if row.rows > 1 {
                    host_ui::row_height(h);
                    host_ui::label_wrap_colored(&row.text, row.color);
                } else {
                    host_ui::label_colored_h(&row.text, row.color, h);
                }
            }
            host_ui::group_end(LOG_ID, self.log_follow_tail);
        }

        if layout.suggestion_h > 0.0 {
            self.anchor_suggestions(&layout, count);
            if host_ui::group_begin(SUGGESTION_ID, layout.suggestion_h) {
                for (i, s) in suggestions.iter().enumerate() {
                    if host_ui::selectable_h(s, i == self.completion_pick, layout.line_h) {
                        self.apply_completion(s);
                        self.completion_pick = i;
                    }
                }
                host_ui::group_end(SUGGESTION_ID, false);
            }
        }

        // The edit keeps keyboard focus every frame; clicks on the suggestion
        // rows above still land because mouse input does not need focus.
        host_ui::edit_focus();
        if self.refocus_input {
            // The text was replaced programmatically this frame (prefill,
            // Tab completion, history): park the caret after the new text —
            // per-frame focus prevents nuklear's goto-end-on-activate from
            // firing on its own.
            host_ui::edit_set_cursor(self.input_str().len());
            self.refocus_input = false;
        }
        if host_ui::prompt_edit(PROMPT, &mut self.input_buf, layout.input_h) {
            self.submit(cmd);
        }
        host_ui::end_window();
    }
}

impl Default for Console {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ConsoleLayout, EXTRA_SLACK, GROUP_CHROME_Y, MAX_SUGGESTION_ROWS, MIN_LOG_ROWS, ROW_GAP_Y,
        WINDOW_PAD_Y, wrap_rows,
    };

    fn assert_invariants(l: &ConsoleLayout, sh: f32) {
        // Non-negative log height, window within the screen.
        assert!(l.log_h >= 0.0);
        assert!(l.window_h <= sh.max(1.0));
        assert!(l.window_h >= l.input_y + l.input_h + WINDOW_PAD_Y);
        // Input sits strictly below log and suggestions: no overlap possible.
        assert!(l.input_y >= l.log_y_end);
        // Suggestion block reserves its own height and never exceeds the cap.
        assert!(l.suggestion_visible <= MAX_SUGGESTION_ROWS);
        let expected_sug_h = if l.suggestion_visible > 0 {
            l.suggestion_visible as f32 * l.line_h
                + (l.suggestion_visible - 1) as f32 * ROW_GAP_Y
                + GROUP_CHROME_Y
        } else {
            0.0
        };
        assert_eq!(l.suggestion_h, expected_sug_h);
        if l.suggestion_visible > 0 {
            assert!(l.input_y >= l.log_y_end + ROW_GAP_Y + l.suggestion_h);
        } else {
            assert!(l.input_y >= l.log_y_end + ROW_GAP_Y);
        }
        // All heights are real rows.
        assert!(l.line_h > 0.0);
        assert!(l.input_h >= l.line_h);
    }

    #[test]
    fn layout_720_no_overlap() {
        let l = ConsoleLayout::compute(1280.0, 720.0, 14.0, 6);
        assert_invariants(&l, 720.0);
        // Full 6 suggestions visible at 720p, min log height kept.
        assert_eq!(l.suggestion_visible, 6);
        assert!(l.log_h >= MIN_LOG_ROWS as f32 * l.line_h);
        // The window covers the intended screen fraction.
        assert!((l.window_h - (720.0 * 0.6)).abs() < 1.0);
    }

    #[test]
    fn layout_1440_no_overlap() {
        let l = ConsoleLayout::compute(2560.0, 1440.0, 28.0, 12);
        assert_invariants(&l, 1440.0);
        // Capped at 8 visible rows; the block scrolls for the rest.
        assert_eq!(l.suggestion_visible, MAX_SUGGESTION_ROWS);
        assert!(l.log_h >= MIN_LOG_ROWS as f32 * l.line_h);
        // Taller window and bigger rows than 720p — the UI scales with the screen.
        let l720 = ConsoleLayout::compute(1280.0, 720.0, 14.0, 12);
        assert!(l.line_h > l720.line_h);
        assert!(l.input_h > l720.input_h);
    }

    #[test]
    fn layout_without_suggestions_puts_input_below_log() {
        let l = ConsoleLayout::compute(1280.0, 720.0, 14.0, 0);
        assert_invariants(&l, 720.0);
        assert_eq!(l.suggestion_h, 0.0);
        assert_eq!(l.suggestion_visible, 0);
        assert_eq!(l.input_y, l.log_y_end + ROW_GAP_Y);
    }

    #[test]
    fn layout_log_h_non_negative_on_degenerate_screen() {
        // Tiny surface: the log shrinks (even to 0) but the input row and the
        // suggestion block must stay inside the window.
        let l = ConsoleLayout::compute(640.0, 200.0, 14.0, 12);
        assert_invariants(&l, 200.0);
        let l_min = ConsoleLayout::compute(320.0, 100.0, 14.0, 0);
        assert_invariants(&l_min, 100.0);
        assert!(l_min.log_h >= 0.0);
    }

    #[test]
    fn layout_min_log_rows_on_normal_screens() {
        for &(sw, sh, font) in &[
            (1280.0, 720.0, 14.0),
            (2560.0, 1440.0, 28.0),
            (1920.0, 1080.0, 26.0),
        ] {
            let l = ConsoleLayout::compute(sw, sh, font, 8);
            assert!(
                l.log_h >= MIN_LOG_ROWS as f32 * l.line_h,
                "{sw}x{sh}: log_h {} < {} rows",
                l.log_h,
                MIN_LOG_ROWS
            );
        }
    }

    #[test]
    fn wrap_rows_counts_lines() {
        assert_eq!(wrap_rows(0.0, 100.0), 1);
        assert_eq!(wrap_rows(100.0, 100.0), 1);
        assert_eq!(wrap_rows(100.1, 100.0), 2);
        assert_eq!(wrap_rows(250.0, 100.0), 3);
        assert_eq!(wrap_rows(100.0, 0.0), 1);
    }

    #[test]
    fn slack_keeps_input_inside_window() {
        // EXTRA_SLACK exists so the input row cannot clip at the bottom.
        let l = ConsoleLayout::compute(1280.0, 720.0, 14.0, 6);
        assert!(l.window_h >= l.input_y + l.input_h + EXTRA_SLACK * 0.5);
    }
}
