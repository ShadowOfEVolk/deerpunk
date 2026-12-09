//! In-game Nuklear console (GoldSrc/Source style). Cvar: `cl_console_show`.
//!
//! Source-style layout, all heights derived from [`ConsoleLayout::compute`]
//! before any widget call: the log (wrapped, level-colored, scrollable) on
//! top, the autocomplete suggestions in their own block between log and
//! input, and the full-width input line at the bottom. The suggestion block
//! reserves its own height, so rows can never spill onto the input line.
//!
//! Frame cost is flat in the log history: [`LogCache`] decodes, colors and
//! wrap-measures every record exactly once as it arrives (keyed by ring
//! progression, the console font and both wrap widths), an unchanged frame
//! costs one scalar `logger::mark()` read, and the draw submits only the
//! cells intersecting the scrolled viewport plus head/tail spacer rows that
//! preserve nuklear's exact content height — scrolling, the scrollbar and
//! tail-following behave exactly as if every row were submitted.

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
/// Vertical padding inside the edit field: the command row is font + 20 px
/// (>= 33 px at 720p), deliberately roomier than a text row.
const INPUT_PAD_Y: f32 = 10.0;
/// Vertical padding inside a suggestion row (enough for glyph descenders at
/// every baked size; the last row of a group clips against the group
/// border). Log cells are tighter — see [`LOG_CELL_EPS`].
const ROW_PAD_Y: f32 = 6.0;
/// Height added over a log cell's exact wrapped text height: nuklear drops
/// the last visual line of a wrap label when the row height equals the text
/// height, and this sets the log's ~2 px line pitch (row spacing adds
/// [`ROW_GAP_Y`] between cells).
const LOG_CELL_EPS: f32 = 2.0;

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
    /// Height of one suggestion row (roomier than a log cell).
    line_h: f32,
    /// Console font height; log cell heights derive from it directly.
    font_h: f32,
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
        let chrome = 2.0 * WINDOW_PAD_Y + 2.0 * GROUP_CHROME_Y + gaps;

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
        let bottom_pad = WINDOW_PAD_Y;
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
            font_h,
            suggestion_visible,
            suggestion_h,
            input_h,
            input_y,
            log_y_end,
        }
    }
}

/// Reserved height for one log cell of `rows` visual lines: the exact text
/// height plus [`LOG_CELL_EPS`] (a wrap label needs strictly more room than
/// the text or nuklear drops its last line).
fn log_row_height(font_h: f32, rows: u32) -> f32 {
    rows.max(1) as f32 * font_h + LOG_CELL_EPS
}

/// Follow-tail state machine for one frame, given the group scroll offset
/// nuklear stored at last frame's panel end (`sy`) and the offset seen then
/// (`prev_sy`): while tailing, the bottom offset only grows, so a decrease
/// can only be the user wheeling up (stops tailing); a page down whose
/// target landed back on the stored offset hit the bottom (resumes tailing).
/// Returns `(follow_tail, paged_down_consumed)`.
fn tail_step(follow_tail: bool, paged_down: bool, sy: u32, prev_sy: u32) -> (bool, bool) {
    let mut follow_tail = follow_tail;
    if follow_tail && sy < prev_sy {
        follow_tail = false;
    }
    if !follow_tail && paged_down && sy == prev_sy {
        follow_tail = true;
    }
    (follow_tail, false)
}

/// Resolve the rows to submit for one frame: the cell range
/// `[head, tail_start)` intersecting the viewport band `[band_top,
/// band_bottom)` in content coordinates, plus the head/tail spacer heights
/// replacing `[0, head)` and `[tail_start, count)`. Every row — spacer or
/// cell — contributes its height plus one `gap` to nuklear's content cursor,
/// except a final row's spacing, which only materializes when another row
/// starts; the spacer heights keep that total identical to drawing every
/// cell. A cell straddling a band edge is included whole (nuklear clips the
/// off-screen part). An empty intersection splits at the first cell at or
/// below the band bottom. Whole-log-fits resolves to `(0, count, 0, 0)` —
/// the plain all-rows path.
fn visible_band(
    count: usize,
    cell_h: impl Fn(usize) -> f32,
    band_top: f32,
    band_bottom: f32,
    gap: f32,
) -> (usize, usize, f32, f32) {
    // Content offset of each cell top: every earlier row advances the cursor
    // by its height plus one gap, mirroring nuklear's row allocation.
    let mut y = 0.0f32;
    let (mut head, mut last) = (count, usize::MAX);
    for i in 0..count {
        let h = cell_h(i);
        if y + h > band_top && y < band_bottom {
            if last == usize::MAX {
                head = i;
            }
            last = i;
        }
        y += h + gap;
    }
    let split = if last != usize::MAX {
        last + 1
    } else {
        // Empty band: everything at or above `band_bottom` goes to the head
        // spacer, the rest to the tail spacer.
        let mut y = 0.0;
        let mut split = count;
        for i in 0..count {
            if y >= band_bottom {
                split = i;
                break;
            }
            y += cell_h(i) + gap;
        }
        split
    };
    let tail_start = split;
    let head = if last != usize::MAX { head } else { split };
    // Head spacer: content up to the first submitted row's top, minus the
    // gap the next row's own spacing provides.
    let mut y_head = 0.0;
    for i in 0..head {
        y_head += cell_h(i) + gap;
    }
    let head_h = if head > 0 { y_head - gap } else { 0.0 };
    // Tail spacer: aggregate height of the skipped tail (its heights plus
    // its internal gaps).
    let mut tail_sum = 0.0;
    for i in tail_start..count {
        tail_sum += cell_h(i);
    }
    let tail_h = if tail_start < count {
        tail_sum + (count - tail_start - 1) as f32 * gap
    } else {
        0.0
    };
    (head, tail_start, head_h, tail_h)
}

/// Severity of a ring record without allocating: borrows the same
/// `[HH:MM:SS.mmm LEVEL] scope: message` header
/// [`logger::parse_plain_log_line`] parses, so the console never disagrees
/// with the logger's own line classification.
fn log_level_of(line: &str) -> Option<log::Level> {
    let line = line.trim_end_matches(['\n', '\r']);
    if !line.starts_with('[') {
        return None;
    }
    let close = line.find("] ")?;
    let header = &line[1..close];
    let sp = header.rfind(' ')?;
    let level = match &header[sp + 1..] {
        "ERROR" => log::Level::Error,
        "WARN" => log::Level::Warn,
        "INFO" => log::Level::Info,
        "DEBUG" => log::Level::Debug,
        "TRACE" => log::Level::Trace,
        _ => return None,
    };
    // Same `scope: message` gate as the logger's parser: legacy lines that
    // merely look like headers stay unparsed.
    if line[close + 2..].split_once(": ").is_none() {
        return None;
    }
    Some(level)
}

/// Console color for one log record, reusing the logger palette: amber
/// warning, coral error, muted blue debug, dim trace; info and unparsed
/// (legacy) lines are neutral text.
fn record_ui_color(line: &str) -> [f32; 4] {
    match log_level_of(line) {
        Some(log::Level::Info) => logger::console_message_ui_color(),
        Some(level) => logger::level_ui_color(level),
        None => logger::console_legacy_ui_color(),
    }
}

/// One display cell of the log: a segment of a ring record (records with
/// embedded newlines split into cells; blank segments render as empty rows),
/// its severity color and cached wrapped line counts. The text is owned —
/// the ring may overwrite its slot later, the console keeps showing it.
struct LogCell {
    /// Ring line number of the owning record; cells of one record share it.
    line_no: u64,
    text: String,
    color: [f32; 4],
    /// Wrapped line counts at the wide (no scrollbar) and narrow (scrollbar)
    /// text columns, measured once per record and re-measured only when the
    /// console font or the wrap widths change.
    rows_wide: u32,
    rows_narrow: u32,
}

impl LogCell {
    fn rows(&self, narrow: bool) -> u32 {
        if narrow {
            self.rows_narrow
        } else {
            self.rows_wide
        }
    }
}

/// Frame-cost cache for the log, keyed by ring progression (`seen`/`base`),
/// the console font height and both wrap widths. An unchanged frame costs
/// one scalar `logger::mark()` read — no ring iteration, no text copies, no
/// wrap measurement. Overwritten ring lines are dropped from the head of
/// [`Self::cells`] without ring access (the text is owned).
struct LogCache {
    cells: Vec<LogCell>,
    /// Ring line number of `cells[0]`'s record (the smallest cached one).
    base: u64,
    /// Ring mark of the last record folded in; the next record is `seen`.
    seen: u64,
    /// Font height and wrap widths the cached row counts were measured at.
    font_h: f32,
    wide_w: f32,
    narrow_w: f32,
}

impl LogCache {
    fn new() -> Self {
        Self {
            cells: Vec::new(),
            base: 0,
            seen: 0,
            font_h: 0.0,
            wide_w: 0.0,
            narrow_w: 0.0,
        }
    }

    fn reset(&mut self) {
        self.cells.clear();
        self.base = 0;
        self.seen = 0;
    }

    /// Fold ring progression into the cache: drop cells whose records the
    /// ring overwrote, append every record `records` yields for
    /// `[max(seen, first_line), total)` — decoded, colored and wrap-measured
    /// exactly once — and re-measure all rows when the font or the wrap
    /// widths changed. Lines arriving while `records` runs are left for the
    /// next call, so `seen` counts what was actually appended.
    fn advance(
        &mut self,
        first_line: u64,
        font_h: f32,
        wide_w: f32,
        narrow_w: f32,
        records: &mut dyn FnMut(u64, &mut dyn FnMut(&[u8])),
        measure: &mut dyn FnMut(&str, f32) -> u32,
    ) {
        if self.font_h != font_h || self.wide_w != wide_w || self.narrow_w != narrow_w {
            self.remeasure(font_h, wide_w, narrow_w, measure);
        }
        self.drop_overwritten(first_line);
        let mut next = self.seen.max(first_line);
        records(next, &mut |bytes| {
            self.push_record(next, bytes, wide_w, narrow_w, measure);
            next += 1;
        });
        self.seen = next;
    }

    /// Forget cells whose ring records were overwritten: the ring moved its
    /// first stored line past them. Cached text is owned, so this needs no
    /// ring access and no re-measure.
    fn drop_overwritten(&mut self, first_line: u64) {
        if first_line <= self.base {
            return;
        }
        let keep = self.cells.partition_point(|cell| cell.line_no < first_line);
        self.cells.drain(..keep);
        self.base = first_line;
    }

    /// Decode one raw ring record into cells (segments on embedded newlines),
    /// color and wrap-measure it once. `line_no` is the record's ring line
    /// number.
    fn push_record(
        &mut self,
        line_no: u64,
        bytes: &[u8],
        wide_w: f32,
        narrow_w: f32,
        measure: &mut dyn FnMut(&str, f32) -> u32,
    ) {
        let record = String::from_utf8_lossy(bytes);
        // The ring stores records without trailing newlines; trim again
        // in case one slips through.
        let record = record.trim_end_matches(['\n', '\r']);
        let color = record_ui_color(record);
        if self.cells.is_empty() {
            self.base = line_no;
        }
        for segment in record.split('\n') {
            let segment = segment.strip_suffix('\r').unwrap_or(segment);
            self.cells.push(LogCell {
                line_no,
                text: segment.to_string(),
                color,
                rows_wide: measure(segment, wide_w).max(1),
                rows_narrow: measure(segment, narrow_w).max(1),
            });
        }
    }

    /// Re-run the wrap measurement for every cached cell (the console font
    /// or a wrap width changed). Runs once per change, not per frame.
    fn remeasure(
        &mut self,
        font_h: f32,
        wide_w: f32,
        narrow_w: f32,
        measure: &mut dyn FnMut(&str, f32) -> u32,
    ) {
        for cell in &mut self.cells {
            cell.rows_wide = measure(&cell.text, wide_w).max(1);
            cell.rows_narrow = measure(&cell.text, narrow_w).max(1);
        }
        self.font_h = font_h;
        self.wide_w = wide_w;
        self.narrow_w = narrow_w;
    }

    /// Nuklear content height of the whole log at the given width state:
    /// every row contributes its height plus one [`ROW_GAP_Y`], except the
    /// last row's spacing, which only materializes when another row starts
    /// (nuklear adds row spacing at the start of the next row).
    fn content_height(&self, font_h: f32, narrow: bool) -> f32 {
        let n = self.cells.len();
        if n == 0 {
            return 0.0;
        }
        let mut total = 0.0f32;
        for (i, cell) in self.cells.iter().enumerate() {
            total += log_row_height(font_h, cell.rows(narrow));
            if i + 1 < n {
                total += ROW_GAP_Y;
            }
        }
        total
    }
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
    /// Log cells cached across frames (see [`LogCache`]).
    log_cache: LogCache,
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
            log_cache: LogCache::new(),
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
            // Name pool once per open, not per frame: `cmd_names` and
            // `CvarSystem::dump` clone and sort every entry they return.
            // Commands registered while the console stays open (e.g. a map
            // load) appear at the next open.
            self.refresh_completion_names(cmd, cvar_sys);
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
            self.log_cache.reset();
            self.log_follow_tail = true;
            self.log_prev_sy = 0;
        }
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
    /// (resumes tailing) and apply pending PageUp/PageDown pages. Returns the
    /// content-space scroll offset nuklear places this frame's rows at — the
    /// stored offset, or the pending page target when one was applied
    /// (nuklear clamps only at panel end, after placement). Runs while only
    /// the console window is open — group scroll offsets are window-level
    /// storage in nuklear.
    fn resolve_log_scroll(&mut self, layout: &ConsoleLayout) -> u32 {
        let (sx, sy) = host_ui::group_scroll(LOG_ID);
        let (follow_tail, _) =
            tail_step(self.log_follow_tail, self.paged_down, sy, self.log_prev_sy);
        self.log_follow_tail = follow_tail;
        self.paged_down = false;
        let mut offset = sy;
        if self.pending_log_page != 0 {
            let page = self.pending_log_page as f32 * layout.log_h;
            if self.pending_log_page > 0 {
                self.log_follow_tail = false;
            } else {
                self.paged_down = true;
            }
            let target = (sy as f32 + page).max(0.0);
            host_ui::group_scroll_set(LOG_ID, sx, target as u32);
            offset = target as u32;
            self.pending_log_page = 0;
        }
        self.log_prev_sy = sy;
        offset
    }

    /// Fold the logger ring into [`Self::log_cache`] for this frame. The
    /// unchanged-frame path is one `logger::mark()` read: no ring iteration,
    /// no text copies, no wrap measurement. New records are decoded, colored
    /// and wrap-measured exactly once, then reused across frames.
    fn sync_log_cache(&mut self, layout: &ConsoleLayout) {
        let (font_h, wide, narrow) = (
            layout.font_h,
            layout.log_wrap_w,
            layout.log_wrap_w_scrollbar,
        );
        let total = logger::mark();
        if total == self.log_cache.seen
            && self.log_cache.font_h == font_h
            && self.log_cache.wide_w == wide
            && self.log_cache.narrow_w == narrow
        {
            return;
        }
        if total < self.log_cache.seen {
            // Ring cleared (Ctrl+L): restart from whatever was logged since.
            self.log_cache.reset();
        }
        let first_line = logger::first_line_mark();
        let mut measure = |text: &str, avail: f32| host_ui::console_log_rows(text, avail);
        self.log_cache.advance(
            first_line,
            font_h,
            wide,
            narrow,
            &mut |from, sink| {
                logger::lines_since(from, sink);
            },
            &mut measure,
        );
    }

    /// Submit the log group's rows for this frame: head/tail spacer rows plus
    /// the cells intersecting the scrolled viewport. A spacer carries the
    /// exact aggregate height of the cells it replaces (their heights plus
    /// their internal [`ROW_GAP_Y`]s, minus the gap nuklear adds before the
    /// next row), so nuklear's content height — and with it the scrollbar,
    /// scroll clamping and tail-following — is identical to submitting every
    /// row. Hidden cells cost nothing: no text copy, no wrap, no widget.
    fn draw_log_band(&self, layout: &ConsoleLayout, sy: u32) {
        let cells = &self.log_cache.cells;
        let n = cells.len();
        if n == 0 {
            return;
        }
        let font_h = layout.font_h;
        // Wrap against the full text column first; only when the wide-measured
        // content overflows the log does the scrollbar appear and narrow the
        // column — the same per-frame check as before, now over cached rows.
        let narrow = self.log_cache.content_height(font_h, false) > layout.log_h;
        let cell_h = |i: usize| log_row_height(font_h, cells[i].rows(narrow));
        // Viewport in content coordinates, plus one row of slack per edge:
        // the stored scroll offset and nuklear's panel-end clamp can differ
        // by a row, and two extra edge cells cost nothing next to the
        // hundreds of skipped ones.
        let viewport = (layout.log_h - GROUP_CHROME_Y).max(font_h);
        let sy = sy as f32;
        let slack = layout.line_h + GROUP_PAD_Y;
        let (head, tail_start, head_h, tail_h) =
            visible_band(n, cell_h, sy - slack, sy + viewport + slack, ROW_GAP_Y);
        if head > 0 {
            host_ui::row_height(head_h);
        }
        for cell in &cells[head..tail_start] {
            host_ui::row_height(log_row_height(font_h, cell.rows(narrow)));
            host_ui::label_wrap_colored(&cell.text, cell.color);
        }
        if tail_start < n {
            host_ui::row_height(tail_h);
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

        let sy = self.resolve_log_scroll(&layout);
        self.sync_log_cache(&layout);
        if host_ui::group_begin(LOG_ID, layout.log_h) {
            // One reserved row per display cell, sized to the exact wrapped
            // text plus LOG_CELL_EPS. `label_wrap_colored` never pushes its
            // own layout row, so each cell consumes just its height plus the
            // nuklear row spacing (a colored label that pushed a second
            // layout row would leave a phantom band under every line).
            // Only the cells intersecting the viewport are submitted; spacer
            // rows stand in for the rest at identical aggregate height.
            self.draw_log_band(&layout, sy);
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

        // The edit self-focuses every frame; on programmatic replacement
        // frames (prefill, Tab completion, history) park the caret at the
        // text end — nuklear's edit cursor is glyph-indexed, so pass the
        // char count, not the byte length.
        let caret = if std::mem::take(&mut self.refocus_input) {
            Some(self.input_str().chars().count())
        } else {
            None
        };
        if host_ui::console_edit(&mut self.input_buf, layout.input_h, caret) {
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
        log_level_of, log_row_height, tail_step, visible_band, ConsoleLayout, LogCache,
        GROUP_CHROME_Y, MAX_SUGGESTION_ROWS, MIN_LOG_ROWS, ROW_GAP_Y, ROW_PAD_Y, WINDOW_PAD_Y,
    };

    /// Content height nuklear records for the rows `visible_band` submits:
    /// every row adds its height plus one gap, except the last row's spacing,
    /// which only materializes when another row starts.
    fn submitted_content(
        count: usize,
        cell_h: impl Fn(usize) -> f32,
        band: (usize, usize, f32, f32),
        gap: f32,
    ) -> f32 {
        let (head, tail_start, head_h, tail_h) = band;
        let mut heights = Vec::new();
        if head > 0 {
            heights.push(head_h);
        }
        for i in head..tail_start {
            heights.push(cell_h(i));
        }
        if tail_start < count {
            heights.push(tail_h);
        }
        let n = heights.len();
        heights.iter().sum::<f32>() + if n > 1 { (n - 1) as f32 * gap } else { 0.0 }
    }

    /// Full content height of drawing every cell (the pre-cache behavior).
    fn full_content(count: usize, cell_h: impl Fn(usize) -> f32, gap: f32) -> f32 {
        let mut total = 0.0;
        for i in 0..count {
            total += cell_h(i);
            if i + 1 < count {
                total += gap;
            }
        }
        total
    }

    /// Content-space top edge of cell `i`.
    fn cell_top(cell_h: impl Fn(usize) -> f32, i: usize, gap: f32) -> f32 {
        (0..i).map(|j| cell_h(j) + gap).sum()
    }

    fn assert_band_selects(
        count: usize,
        cell_h: impl Fn(usize) -> f32 + Copy,
        band_top: f32,
        band_bottom: f32,
        gap: f32,
    ) {
        let (head, tail_start, head_h, tail_h) =
            visible_band(count, cell_h, band_top, band_bottom, gap);
        assert!(
            head <= tail_start && tail_start <= count,
            "{head}..{tail_start}"
        );
        // Every skipped side sums to the height it replaces: the submitted
        // rows reproduce nuklear's full content height exactly.
        let emitted = submitted_content(count, cell_h, (head, tail_start, head_h, tail_h), gap);
        let expected = full_content(count, cell_h, gap);
        assert!(
            (emitted - expected).abs() < 1e-3,
            "band [{band_top}, {band_bottom}): emitted {emitted} != full {expected} \
             (head {head}..{tail_start}, head_h {head_h}, tail_h {tail_h})"
        );
        for i in head..tail_start {
            let top = cell_top(cell_h, i, gap);
            let bottom = top + cell_h(i);
            assert!(
                bottom > band_top && top < band_bottom,
                "submitted cell {i} [{top}, {bottom}) misses band [{band_top}, {band_bottom})"
            );
        }
        for i in 0..count {
            let top = cell_top(cell_h, i, gap);
            let bottom = top + cell_h(i);
            if bottom > band_top && top < band_bottom {
                assert!(
                    i >= head && i < tail_start,
                    "visible cell {i} [{top}, {bottom}) outside submitted {head}..{tail_start}"
                );
            }
        }
    }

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
        // All heights are real rows. Suggestion rows keep the padded
        // ROW_PAD_Y height; log cells ride at the font plus LOG_CELL_EPS.
        assert!(l.line_h > 0.0);
        assert_eq!(l.line_h, l.font_h + 2.0 * ROW_PAD_Y);
        assert!(l.input_h >= l.line_h);
        assert!(log_row_height(l.font_h, 1) + ROW_GAP_Y < l.line_h);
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
    fn bottom_margin_matches_window_padding() {
        // No artificial slack band under the input: the layout leaves exactly
        // WINDOW_PAD_Y below the input row (nuklear's trailing row spacing
        // eats a couple of pixels of it on screen), and the input never
        // clips.
        for sug in [0usize, 6] {
            let l = ConsoleLayout::compute(1280.0, 720.0, 14.0, sug);
            let margin = l.window_h - (l.input_y + l.input_h);
            assert!((margin - WINDOW_PAD_Y).abs() < 0.01, "sug {sug}: {margin}");
            assert!(l.window_h >= l.input_y + l.input_h);
        }
    }

    #[test]
    fn log_row_height_clears_wrapped_text_strictly() {
        // A wrap label drops its last visual line unless the row is strictly
        // taller than the text: every line count must clear that bar while
        // staying at the ~2 px log pitch, and a blank record (rows 0) still
        // occupies one row.
        for rows in [1u32, 2, 3, 8] {
            let h = log_row_height(14.0, rows);
            assert!(h > rows as f32 * 14.0, "rows {rows}: {h}");
            assert!(h < rows as f32 * 14.0 + 3.0, "rows {rows}: {h}");
        }
        assert_eq!(log_row_height(14.0, 0), log_row_height(14.0, 1));
    }

    #[test]
    fn log_level_probe_matches_logger_header() {
        use log::Level;
        assert_eq!(
            log_level_of("[12:00:00.000 ERROR] net: dropped"),
            Some(Level::Error)
        );
        assert_eq!(
            log_level_of("[12:00:00.000 WARN] net: retry"),
            Some(Level::Warn)
        );
        assert_eq!(
            log_level_of("[12:00:00.000 INFO] ui: ok"),
            Some(Level::Info)
        );
        assert_eq!(
            log_level_of("[12:00:00.000 DEBUG] ui: d"),
            Some(Level::Debug)
        );
        assert_eq!(
            log_level_of("[12:00:00.000 TRACE] ui: t"),
            Some(Level::Trace)
        );
        // Unparsed / legacy lines and garbage have no level: they render
        // neutral-legacy, not in a severity color.
        assert_eq!(log_level_of("] bare command"), None);
        assert_eq!(log_level_of("[12:00 WARN] scopeless"), None);
        assert_eq!(log_level_of("[INFO] no scope colon"), None);
        assert_eq!(log_level_of(""), None);
        assert_eq!(log_level_of("junk [INFO] scope: x"), None);
    }

    const BAND_GAP: f32 = ROW_GAP_Y;
    const BAND_HEIGHTS: [f32; 5] = [10.0, 20.0, 30.0, 14.0, 26.0];

    fn band_cell_h(i: usize) -> f32 {
        BAND_HEIGHTS[i]
    }

    /// Every row the band submits reproduces the full content height, the
    /// submitted range covers exactly the intersecting cells, and a
    /// whole-log-fit resolves to the plain all-rows path.
    #[test]
    fn visible_band_preserves_content_height_and_range() {
        let count = BAND_HEIGHTS.len();
        // All visible.
        assert_band_selects(count, band_cell_h, 0.0, 1000.0, BAND_GAP);
        // Mid-log bands, including cuts inside cells and inside gaps.
        assert_band_selects(count, band_cell_h, 12.0, 34.0, BAND_GAP);
        assert_band_selects(count, band_cell_h, 31.0, 33.0, BAND_GAP);
        assert_band_selects(count, band_cell_h, -5.0, 5.0, BAND_GAP);
        assert_band_selects(count, band_cell_h, 70.0, 90.0, BAND_GAP);
        // Band entirely beyond the content (stale scroll offset after a
        // clear): spacers alone still reproduce the full height.
        assert_band_selects(count, band_cell_h, 500.0, 600.0, BAND_GAP);
        // Head-only and tail-only submissions.
        assert_band_selects(count, band_cell_h, 0.0, 11.0, BAND_GAP);
        assert_band_selects(count, band_cell_h, 90.0, 200.0, BAND_GAP);
    }

    #[test]
    fn visible_band_includes_straddling_cells_whole() {
        // One tall cell spanning the whole band: submitted, no spacers.
        let (head, tail_start, head_h, tail_h) = visible_band(1, |_| 100.0, 30.0, 40.0, BAND_GAP);
        assert_eq!((head, tail_start), (0, 1));
        assert_eq!((head_h, tail_h), (0.0, 0.0));
        // The viewport smaller than one cell keeps that cell submitted.
        let (head, tail_start, _, _) = visible_band(3, band_cell_h, 13.0, 15.0, BAND_GAP);
        assert_eq!((head, tail_start), (1, 2));
    }

    #[test]
    fn visible_band_empty_log_is_a_noop() {
        let (head, tail_start, head_h, tail_h) = visible_band(0, band_cell_h, 0.0, 100.0, BAND_GAP);
        assert_eq!((head, tail_start, head_h, tail_h), (0, 0, 0.0, 0.0));
    }

    /// Drives `LogCache::advance` like the draw path does, with a fake ring
    /// and a fake wrap measurement (rows 1 at the wide width, 2 at narrow).
    fn advance_cache(
        cache: &mut LogCache,
        lines: &[&[u8]],
        first_line: u64,
        font_h: f32,
        wide: f32,
        narrow: f32,
        measure_calls: &mut u32,
    ) {
        let mut measure = |_: &str, w: f32| {
            *measure_calls += 1;
            if w > narrow {
                1
            } else {
                2
            }
        };
        let mut records = |from: u64, sink: &mut dyn FnMut(&[u8])| {
            for line in lines.iter().skip(from as usize) {
                sink(line);
            }
        };
        cache.advance(first_line, font_h, wide, narrow, &mut records, &mut measure);
    }

    #[test]
    fn log_cache_appends_once_then_steady_state_costs_nothing() {
        let mut cache = LogCache::new();
        let lines: &[&[u8]] = &[b"alpha", b"beta\nbeta2", b""];
        let mut calls = 0;
        advance_cache(&mut cache, lines, 0, 14.0, 200.0, 188.0, &mut calls);
        // 4 cells (the multiline record splits; the blank record is one empty
        // row), each measured once per width, exactly once overall.
        assert_eq!(cache.cells.len(), 4);
        assert_eq!(calls, 8);
        assert_eq!((cache.base, cache.seen), (0, 3));
        assert_eq!(cache.cells[0].text, "alpha");
        assert_eq!(cache.cells[1].text, "beta");
        assert_eq!(cache.cells[2].text, "beta2");
        assert_eq!(cache.cells[3].text, "");
        assert_eq!(cache.cells[0].rows_wide, 1);
        assert_eq!(cache.cells[0].rows_narrow, 2);
        // Unchanged frame: the same progression feeds nothing new and no
        // measurement runs — the flat per-frame cost.
        advance_cache(&mut cache, lines, 0, 14.0, 200.0, 188.0, &mut calls);
        assert_eq!(calls, 8);
        // Record colors classify once at insert: the shared record color.
        assert_eq!(cache.cells[1].color, cache.cells[2].color);
    }

    #[test]
    fn log_cache_drops_overwritten_lines_without_ring_access() {
        let mut cache = LogCache::new();
        let lines: &[&[u8]] = &[b"one", b"two", b"three", b"four", b"five"];
        let mut calls = 0;
        advance_cache(&mut cache, lines, 0, 14.0, 200.0, 188.0, &mut calls);
        assert_eq!((cache.base, cache.seen), (0, 5));
        // The ring moved its first stored line to 2: cells of records 0 and 1
        // are gone, the rest survive with their measured rows.
        advance_cache(&mut cache, lines, 2, 14.0, 200.0, 188.0, &mut calls);
        assert_eq!((cache.base, cache.seen), (2, 5));
        assert_eq!(cache.cells.len(), 3);
        assert_eq!(cache.cells[0].line_no, 2);
        assert_eq!(cache.cells[0].text, "three");
        // No re-measure on a drop: owned text keeps its row counts.
        assert_eq!(calls, 10);
        // A hidden gap past the whole ring rebuilds from the oldest store.
        advance_cache(&mut cache, lines, 9, 14.0, 200.0, 188.0, &mut calls);
        assert_eq!((cache.base, cache.seen), (9, 9));
        assert!(cache.cells.is_empty());
    }

    #[test]
    fn log_cache_remeasures_only_on_font_or_width_change() {
        let mut cache = LogCache::new();
        let lines: &[&[u8]] = &[b"one", b"two"];
        let mut calls = 0;
        advance_cache(&mut cache, lines, 0, 14.0, 200.0, 188.0, &mut calls);
        assert_eq!(calls, 4);
        // Font change: every cached cell re-measured (both widths), rows
        // follow the fake's font-independent rule here but the count proves
        // the sweep.
        advance_cache(&mut cache, lines, 0, 28.0, 200.0, 188.0, &mut calls);
        assert_eq!(calls, 8);
        assert_eq!(cache.font_h, 28.0);
        // Same frame again: nothing re-measured.
        advance_cache(&mut cache, lines, 0, 28.0, 200.0, 188.0, &mut calls);
        assert_eq!(calls, 8);
        // A wrap width change re-measures too (window resized at equal font).
        advance_cache(&mut cache, lines, 0, 28.0, 220.0, 208.0, &mut calls);
        assert_eq!(calls, 12);
        assert_eq!(cache.wide_w, 220.0);
    }

    #[test]
    fn log_cache_reset_clears_progression() {
        let mut cache = LogCache::new();
        let lines: &[&[u8]] = &[b"one", b"two"];
        let mut calls = 0;
        advance_cache(&mut cache, lines, 0, 14.0, 200.0, 188.0, &mut calls);
        assert_eq!(cache.cells.len(), 2);
        cache.reset();
        assert!(cache.cells.is_empty());
        assert_eq!((cache.base, cache.seen), (0, 0));
        // The ring restarted below the old mark (Ctrl+L): nothing stale.
        advance_cache(&mut cache, lines, 0, 14.0, 200.0, 188.0, &mut calls);
        assert_eq!(cache.cells.len(), 2);
        assert_eq!(cache.cells[0].line_no, 0);
    }

    #[test]
    fn log_cache_content_height_matches_row_layout() {
        let mut cache = LogCache::new();
        let lines: &[&[u8]] = &[b"a", b"b\nc", b""];
        let mut calls = 0;
        advance_cache(&mut cache, lines, 0, 14.0, 200.0, 188.0, &mut calls);
        // Four cells ("a", "b", "c", the blank record's empty row). Wide rows
        // are all 1: every cell = 14 + LOG_CELL_EPS, three gaps.
        let wide = cache.content_height(14.0, false);
        let eps = 2.0; // LOG_CELL_EPS
        assert!((wide - (4.0 * (14.0 + eps) + 3.0 * ROW_GAP_Y)).abs() < 1e-4);
        // Narrow rows are 2 across the board: every cell = 2·14 + eps.
        let narrow = cache.content_height(14.0, true);
        assert!((narrow - (4.0 * (28.0 + eps) + 3.0 * ROW_GAP_Y)).abs() < 1e-4);
        assert!(narrow > wide);
    }

    /// While tailing, the clamped bottom offset only grows: a decrease is the
    /// user wheeling up and stops the tail.
    #[test]
    fn tail_step_follows_growth_and_stops_on_scroll_up() {
        assert_eq!(tail_step(true, false, 60, 50), (true, false));
        assert_eq!(tail_step(true, false, 50, 50), (true, false));
        assert_eq!(tail_step(true, false, 40, 50), (false, false));
    }

    /// A page down that lands back on the stored offset hit the bottom and
    /// resumes the tail; one that scrolled stays un-followed.
    #[test]
    fn tail_step_resumes_tail_when_page_down_hits_bottom() {
        assert_eq!(tail_step(false, true, 40, 40), (true, false));
        assert_eq!(tail_step(false, true, 80, 40), (false, false));
        // No page in flight: nothing resumes on its own.
        assert_eq!(tail_step(false, false, 40, 40), (false, false));
    }
}
