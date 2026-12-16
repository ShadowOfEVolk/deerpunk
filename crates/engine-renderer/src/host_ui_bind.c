#define NK_IMPLEMENTATION
#define NK_INCLUDE_DEFAULT_ALLOCATOR
#define NK_INCLUDE_STANDARD_IO
#define NK_INCLUDE_STANDARD_VARARGS
#define NK_INCLUDE_VERTEX_BUFFER_OUTPUT
#define NK_INCLUDE_FONT_BAKING
#include "nuklear.h"
#include "host_ui_proggyclean.inc"

#include <stdlib.h>
#include <string.h>

int host_ui_flags_console(void);

struct HostUi {
    struct nk_context ctx;
    struct nk_font_atlas atlas;
    struct nk_font *font;
    /* Second baked font at a screen-scaled size, pushed while the console
     * window is open so the rest of the host UI keeps the 13px base font. */
    struct nk_font *console_font;
    struct nk_draw_null_texture null_tex;
    struct nk_buffer cmds;
    struct nk_buffer vbuf;
    struct nk_buffer ibuf;
    struct nk_convert_config config;
    int atlas_w;
    int atlas_h;
    unsigned char *atlas_pixels;
    int input_open;
    int overlay_style;
    struct nk_vec2 saved_spacing;
    struct nk_vec2 saved_padding;
    int console_style;
    struct nk_font *saved_font;
    struct nk_style_item saved_win_bg;
    struct nk_color saved_win_bg_color;
    struct nk_color saved_win_border;
    float saved_win_border_width;
    struct nk_vec2 saved_win_spacing;
    struct nk_vec2 saved_win_padding;
    struct nk_vec2 saved_win_scrollbar_size;
    struct nk_vec2 saved_group_padding;
    struct nk_style_scrollbar saved_scrollv;
    struct nk_style_edit saved_edit;
    struct nk_style_selectable saved_selectable;
};

struct HostUiDraw {
    const void *verts;
    int vert_stride;
    int vert_count;
    const void *indices;
    int index_count;
};

struct HostUiCmd {
    float x, y, w, h;
    int elem_count;
    int index_offset;
    /* Link-time texture id from the draw command: 0/1 = baked atlas,
     * anything else = a link-time image texture uploaded by the host. */
    int tex;
};

struct HostUi *host_ui_create(float console_font_px) {
    struct HostUi *ui = (struct HostUi *)calloc(1, sizeof(struct HostUi));
    if (!ui) return 0;
    nk_font_atlas_init_default(&ui->atlas);
    nk_font_atlas_begin(&ui->atlas);
    /* ProggyClean 13px (TTF embedded via build.rs). */
    struct nk_font_config font_cfg = nk_font_config(13.0f);
    font_cfg.oversample_h = 1;
    font_cfg.oversample_v = 1;
    font_cfg.pixel_snap = nk_true;
    font_cfg.spacing = nk_vec2(0, 0);
    ui->font = nk_font_atlas_add_from_memory(
        &ui->atlas,
        (void *)host_ui_proggy_clean_ttf,
        (nk_size)host_ui_proggy_clean_ttf_size,
        13.0f,
        &font_cfg);
    /* Console font: the caller passes a screen-scaled size (an integer
     * multiple of the 13px design size so the pixel font stays crisp). */
    if (console_font_px > 13.0f) {
        struct nk_font_config ccfg = nk_font_config(console_font_px);
        ccfg.oversample_h = 1;
        ccfg.oversample_v = 1;
        ccfg.pixel_snap = nk_true;
        ccfg.spacing = nk_vec2(0, 0);
        ui->console_font = nk_font_atlas_add_from_memory(
            &ui->atlas,
            (void *)host_ui_proggy_clean_ttf,
            (nk_size)host_ui_proggy_clean_ttf_size,
            console_font_px,
            &ccfg);
    }
    if (!ui->console_font) ui->console_font = ui->font;
    int w = 0, h = 0;
    const void *image = nk_font_atlas_bake(&ui->atlas, &w, &h, NK_FONT_ATLAS_RGBA32);
    ui->atlas_w = w;
    ui->atlas_h = h;
    size_t bytes = (size_t)w * (size_t)h * 4;
    if (image && bytes) {
        ui->atlas_pixels = (unsigned char *)malloc(bytes);
        if (ui->atlas_pixels) {
            memcpy(ui->atlas_pixels, image, bytes);
            for (size_t i = 3; i < bytes; i += 4) {
                ui->atlas_pixels[i] = ui->atlas_pixels[i] >= 128 ? 255 : 0;
            }
        }
    }
    nk_init_default(&ui->ctx, &ui->font->handle);
    nk_buffer_init_default(&ui->cmds);
    nk_buffer_init_default(&ui->vbuf);
    nk_buffer_init_default(&ui->ibuf);
    return ui;
}

void host_ui_atlas_end(struct HostUi *ui) {
    if (!ui) return;
    nk_font_atlas_end(&ui->atlas, nk_handle_id(1), &ui->null_tex);
    nk_style_set_font(&ui->ctx, &ui->font->handle);
    memset(&ui->config, 0, sizeof(ui->config));
    static const struct nk_draw_vertex_layout_element layout[] = {
        {NK_VERTEX_POSITION, NK_FORMAT_FLOAT, 0},
        {NK_VERTEX_TEXCOORD, NK_FORMAT_FLOAT, 8},
        {NK_VERTEX_COLOR, NK_FORMAT_R8G8B8A8, 16},
        {NK_VERTEX_LAYOUT_END}
    };
    ui->config.vertex_layout = layout;
    ui->config.vertex_size = 20;
    ui->config.vertex_alignment = 4;
    ui->config.tex_null = ui->null_tex;
    ui->config.circle_segment_count = 22;
    ui->config.curve_segment_count = 22;
    ui->config.arc_segment_count = 22;
    ui->config.global_alpha = 1.0f;
    ui->config.shape_AA = NK_ANTI_ALIASING_OFF;
    ui->config.line_AA = NK_ANTI_ALIASING_OFF;
}

const unsigned char *host_ui_atlas_pixels(struct HostUi *ui, int *w, int *h) {
    if (!ui) return 0;
    if (w) *w = ui->atlas_w;
    if (h) *h = ui->atlas_h;
    return ui->atlas_pixels;
}

void host_ui_destroy(struct HostUi *ui) {
    if (!ui) return;
    nk_buffer_free(&ui->cmds);
    nk_buffer_free(&ui->vbuf);
    nk_buffer_free(&ui->ibuf);
    nk_font_atlas_clear(&ui->atlas);
    nk_free(&ui->ctx);
    free(ui->atlas_pixels);
    free(ui);
}

void host_ui_input_begin(struct HostUi *ui) {
    if (!ui) return;
    nk_input_begin(&ui->ctx);
    ui->input_open = 1;
}
void host_ui_motion(struct HostUi *ui, float x, float y) { if (ui) nk_input_motion(&ui->ctx, (int)x, (int)y); }
void host_ui_button(struct HostUi *ui, int button, float x, float y, int down) {
    if (ui) nk_input_button(&ui->ctx, (enum nk_buttons)button, (int)x, (int)y, down);
}
void host_ui_scroll(struct HostUi *ui, float y) { if (ui) nk_input_scroll(&ui->ctx, nk_vec2(0, y)); }
void host_ui_key(struct HostUi *ui, int key, int down) {
    if (ui) nk_input_key(&ui->ctx, (enum nk_keys)key, down);
}
void host_ui_unicode(struct HostUi *ui, unsigned code) { if (ui) nk_input_unicode(&ui->ctx, code); }
void host_ui_input_end(struct HostUi *ui) {
    if (!ui) return;
    nk_input_end(&ui->ctx);
    ui->input_open = 0;
}

int host_ui_key_down(struct HostUi *ui, int key) {
    if (!ui) return 0;
    return nk_input_is_key_down(&ui->ctx.input, (enum nk_keys)key);
}
int host_ui_key_pressed(struct HostUi *ui, int key) {
    if (!ui) return 0;
    return nk_input_is_key_pressed(&ui->ctx.input, (enum nk_keys)key);
}

/* Console look: near-opaque dark background, roomier padding, dark edit field
 * with a bright caret, highlighted suggestion rows, and the scaled console
 * font. Pushed for the console window only; `host_ui_end` restores the style
 * for the infobox / fastpanel windows. */
static void console_style_push(struct HostUi *ui) {
    struct nk_style *s = &ui->ctx.style;
    ui->saved_font = s->font;
    ui->saved_win_bg = s->window.fixed_background;
    ui->saved_win_bg_color = s->window.background;
    ui->saved_win_border = s->window.border_color;
    ui->saved_win_border_width = s->window.border;
    ui->saved_win_spacing = s->window.spacing;
    ui->saved_win_padding = s->window.padding;
    ui->saved_win_scrollbar_size = s->window.scrollbar_size;
    ui->saved_group_padding = s->window.group_padding;
    ui->saved_scrollv = s->scrollv;
    ui->saved_edit = s->edit;
    ui->saved_selectable = s->selectable;

    struct nk_color bg = nk_rgba(12, 12, 15, 242);
    s->window.fixed_background = nk_style_item_color(bg);
    s->window.background = bg;
    s->window.border_color = nk_rgba(96, 104, 122, 150);
    s->window.border = 1.0f;
    /* Rust console layout mirrors these: WINDOW_PAD_X/Y, ROW_GAP_Y, and the
     * group padding/border via GROUP_PAD_X/Y + GROUP_BORDER. */
    s->window.spacing = nk_vec2(0.0f, 2.0f);
    s->window.padding = nk_vec2(8.0f, 6.0f);
    s->window.group_padding = nk_vec2(4.0f, 4.0f);

    /* Slim scrollbar for the log / suggestion groups. */
    s->scrollv.normal = nk_style_item_color(nk_rgba(28, 30, 36, 120));
    s->scrollv.hover = nk_style_item_color(nk_rgba(28, 30, 36, 160));
    s->scrollv.active = nk_style_item_color(nk_rgba(28, 30, 36, 200));
    s->scrollv.border_color = nk_rgba(0, 0, 0, 0);
    s->scrollv.cursor_normal = nk_style_item_color(nk_rgba(110, 118, 132, 180));
    s->scrollv.cursor_hover = nk_style_item_color(nk_rgba(140, 148, 162, 200));
    s->scrollv.cursor_active = nk_style_item_color(nk_rgba(160, 168, 182, 220));
    s->scrollv.cursor_border_color = nk_rgba(0, 0, 0, 0);
    s->scrollv.border = 0.0f;
    s->scrollv.border_cursor = 0.0f;
    s->scrollv.rounding = 2.0f;
    s->scrollv.rounding_cursor = 2.0f;
    /* Rust console layout mirrors this: SCROLLBAR_W. */
    s->window.scrollbar_size = nk_vec2(12.0f, 12.0f);

    /* Edit line: dark field, light text, bright icy caret; the focused state
     * lifts the field a step so the always-focused command row reads as the
     * keyboard owner. */
    struct nk_color field = nk_rgb(24, 26, 32);
    struct nk_color field_active = nk_rgb(31, 35, 44);
    struct nk_color text = nk_rgb(232, 234, 240);
    struct nk_color caret = nk_rgb(122, 200, 255);
    s->edit.normal = nk_style_item_color(field);
    s->edit.hover = nk_style_item_color(field);
    s->edit.active = nk_style_item_color(field_active);
    s->edit.text_normal = text;
    s->edit.text_hover = text;
    s->edit.text_active = text;
    s->edit.selected_normal = nk_rgba(60, 84, 130, 255);
    s->edit.selected_hover = nk_rgba(70, 94, 140, 255);
    s->edit.selected_text_normal = nk_rgb(255, 255, 255);
    s->edit.selected_text_hover = nk_rgb(255, 255, 255);
    s->edit.cursor_normal = caret;
    s->edit.cursor_hover = caret;
    s->edit.cursor_text_normal = nk_rgb(10, 12, 16);
    s->edit.cursor_text_hover = nk_rgb(10, 12, 16);
    s->edit.border_color = nk_rgba(96, 104, 122, 150);
    s->edit.border = 1.0f;
    s->edit.rounding = 2.0f;
    /* Caret width follows the console font so it stays one proportional
     * block at every screen-scaled size (8 px at the 13 px base). */
    s->edit.cursor_size = ui->console_font->handle.height * 8.0f / 13.0f;
    s->edit.padding = nk_vec2(6.0f, 4.0f);
    s->edit.row_padding = 2.0f;

    /* Suggestion rows: transparent at rest, subtle hover, blue highlight for
     * the active completion. */
    struct nk_style_selectable *sel = &s->selectable;
    sel->normal = nk_style_item_color(nk_rgba(0, 0, 0, 0));
    sel->hover = nk_style_item_color(nk_rgba(38, 44, 56, 200));
    sel->pressed = nk_style_item_color(nk_rgba(48, 56, 72, 220));
    sel->normal_active = nk_style_item_color(nk_rgba(50, 82, 138, 235));
    sel->hover_active = nk_style_item_color(nk_rgba(60, 94, 154, 240));
    sel->pressed_active = nk_style_item_color(nk_rgba(70, 106, 168, 245));
    sel->text_normal = text;
    sel->text_hover = nk_rgb(255, 255, 255);
    sel->text_pressed = nk_rgb(255, 255, 255);
    sel->text_normal_active = nk_rgb(255, 255, 255);
    sel->text_hover_active = nk_rgb(255, 255, 255);
    sel->text_pressed_active = nk_rgb(255, 255, 255);
    sel->rounding = 2.0f;
    sel->padding = nk_vec2(4.0f, 0.0f);

    s->font = &ui->console_font->handle;
    ui->console_style = 1;
}

static void console_style_pop(struct HostUi *ui) {
    struct nk_style *s = &ui->ctx.style;
    s->font = ui->saved_font;
    s->window.fixed_background = ui->saved_win_bg;
    s->window.background = ui->saved_win_bg_color;
    s->window.border_color = ui->saved_win_border;
    s->window.border = ui->saved_win_border_width;
    s->window.spacing = ui->saved_win_spacing;
    s->window.padding = ui->saved_win_padding;
    s->window.group_padding = ui->saved_group_padding;
    s->window.scrollbar_size = ui->saved_win_scrollbar_size;
    s->scrollv = ui->saved_scrollv;
    s->edit = ui->saved_edit;
    s->selectable = ui->saved_selectable;
    ui->console_style = 0;
}

int host_ui_begin(struct HostUi *ui, const char *title, float x, float y, float w, float h, int flags) {
    if (!ui || !title) return 0;
    /* Infobox: no input + background. Console shares the style, so restore after begin. */
    int overlay = ((flags & NK_WINDOW_NO_INPUT) != 0) && ((flags & NK_WINDOW_BACKGROUND) != 0);
    if (flags == host_ui_flags_console()) console_style_push(ui);
    struct nk_style_item saved_bg;
    struct nk_color saved_col;
    struct nk_color saved_border;
    if (overlay) {
        struct nk_color c = nk_rgba(0, 0, 0, 150);
        saved_bg = ui->ctx.style.window.fixed_background;
        saved_col = ui->ctx.style.window.background;
        saved_border = ui->ctx.style.window.border_color;
        ui->ctx.style.window.fixed_background = nk_style_item_color(c);
        ui->ctx.style.window.background = c;
        ui->ctx.style.window.border_color = nk_rgba(255, 255, 255, 36);
        ui->saved_spacing = ui->ctx.style.window.spacing;
        ui->saved_padding = ui->ctx.style.window.padding;
        ui->ctx.style.window.spacing = nk_vec2(2.0f, 0.0f);
        ui->ctx.style.window.padding = nk_vec2(6.0f, 4.0f);
        ui->overlay_style = 1;
    }
    int open = nk_begin(&ui->ctx, title, nk_rect(x, y, w, h), (nk_flags)flags);
    if (overlay) {
        ui->ctx.style.window.fixed_background = saved_bg;
        ui->ctx.style.window.background = saved_col;
        ui->ctx.style.window.border_color = saved_border;
        if (!open) {
            ui->ctx.style.window.spacing = ui->saved_spacing;
            ui->ctx.style.window.padding = ui->saved_padding;
            ui->overlay_style = 0;
        }
    }
    return open;
}
void host_ui_end(struct HostUi *ui) {
    if (!ui) return;
    nk_end(&ui->ctx);
    if (ui->console_style) console_style_pop(ui);
    if (ui->overlay_style) {
        ui->ctx.style.window.spacing = ui->saved_spacing;
        ui->ctx.style.window.padding = ui->saved_padding;
        ui->overlay_style = 0;
    }
}

int host_ui_flags_overlay(void) {
    return NK_WINDOW_NO_SCROLLBAR | NK_WINDOW_BORDER | NK_WINDOW_NO_INPUT | NK_WINDOW_BACKGROUND;
}
int host_ui_flags_panel(void) {
    return NK_WINDOW_BORDER | NK_WINDOW_NO_SCROLLBAR | NK_WINDOW_MOVABLE | NK_WINDOW_TITLE;
}
int host_ui_flags_console(void) {
    return NK_WINDOW_NO_SCROLLBAR | NK_WINDOW_BORDER | NK_WINDOW_BACKGROUND;
}

/* Sub-image widget: reserves one static row of `row_h` whose width follows
 * the region aspect (`row_h * rw/rh`), then draws the given link-time
 * texture region (texel coords) into those bounds. nk_image stretches the
 * region to the widget bounds, so a full-width dynamic row would distort
 * the image; the static row keeps e.g. a square dial square. */
void host_ui_image(struct HostUi *ui, int tex_id, int img_w, int img_h,
                   int rx, int ry, int rw, int rh, float row_h) {
    if (!ui) return;
    nk_layout_row_begin(&ui->ctx, NK_STATIC, row_h, 1);
    nk_layout_row_push(&ui->ctx, row_h * ((float)rw / (float)rh));
    struct nk_image img;
    img.handle = nk_handle_id(tex_id);
    img.w = (nk_ushort)img_w;
    img.h = (nk_ushort)img_h;
    img.region[0] = (nk_ushort)rx;
    img.region[1] = (nk_ushort)ry;
    img.region[2] = (nk_ushort)rw;
    img.region[3] = (nk_ushort)rh;
    nk_image(&ui->ctx, img);
}

/* fastpanel: titled and bordered, anchored to a screen corner each
 * frame (not movable), scrolling happens in the inner group. */
int host_ui_flags_fastpanel(void) {
    return NK_WINDOW_BORDER | NK_WINDOW_TITLE | NK_WINDOW_NO_SCROLLBAR;
}

void host_ui_layout_dynamic(struct HostUi *ui, float h, int cols) {
    if (ui) nk_layout_row_dynamic(&ui->ctx, h, cols);
}
void host_ui_label(struct HostUi *ui, const char *text, float r, float g, float b, float a) {
    if (!ui || !text) return;
    nk_label_colored(&ui->ctx, text, NK_TEXT_LEFT, nk_rgba_f(r, g, b, a));
}
/* Use the existing screen-scaled atlas for alerts, not the small debug font. */
void host_ui_alert_label(struct HostUi *ui, const char *text, float r, float g, float b) {
    const struct nk_user_font *saved = ui->ctx.style.font;
    ui->ctx.style.font = &ui->console_font->handle;
    nk_layout_row_dynamic(&ui->ctx, ui->ctx.style.font->height + 2.0f, 1);
    host_ui_label(ui, text, r, g, b, 1.0f);
    ui->ctx.style.font = saved;
}
void host_ui_separator(struct HostUi *ui) {
    if (!ui) return;
    nk_layout_row_dynamic(&ui->ctx, 7.0f, 1);
    struct nk_rect b;
    if (!nk_widget(&b, &ui->ctx)) return;
    struct nk_command_buffer *canvas = nk_window_get_canvas(&ui->ctx);
    float y = (float)(int)(b.y + b.h * 0.5f) + 0.5f;
    nk_stroke_line(canvas, b.x, y, b.x + b.w, y, 1.0f, nk_rgba(255, 255, 255, 90));
}

int host_ui_group_begin(struct HostUi *ui, const char *id, float h) {
    if (!ui) return 0;
    nk_layout_row_dynamic(&ui->ctx, h, 1);
    return nk_group_begin(&ui->ctx, id, NK_WINDOW_BORDER);
}
void host_ui_group_end(struct HostUi *ui, const char *id, int follow_tail) {
    if (!ui) return;
    if (follow_tail) {
        nk_uint sx = 0, sy = 0;
        nk_group_get_scroll(&ui->ctx, id, &sx, &sy);
        nk_group_set_scroll(&ui->ctx, id, sx, 1000000);
    }
    nk_group_end(&ui->ctx);
}

/* Scroll offsets of a named group inside the currently open window. Must be
 * called while only the outer window is open (not inside the group itself):
 * they read/write the same persistent storage nuklear clamps at panel end. */
void host_ui_group_scroll_get(struct HostUi *ui, const char *id, unsigned int *x, unsigned int *y) {
    if (!ui || !id || !x || !y) return;
    nk_group_get_scroll(&ui->ctx, id, (nk_uint *)x, (nk_uint *)y);
}
void host_ui_group_scroll_set(struct HostUi *ui, const char *id, unsigned int x, unsigned int y) {
    if (!ui || !id) return;
    nk_group_set_scroll(&ui->ctx, id, (nk_uint)x, (nk_uint)y);
}

int host_ui_selectable(struct HostUi *ui, const char *label, int selected) {
    if (!ui || !label) return 0;
    nk_bool sel = selected ? nk_true : nk_false;
    int changed = nk_selectable_label(&ui->ctx, label, NK_TEXT_LEFT, &sel);
    return changed || (sel && !selected);
}

/* Command-pin panel widgets (fp_*): each sets its own single row. */
int host_ui_checkbox(struct HostUi *ui, const char *label, int *active) {
    if (!ui || !label || !active) return 0;
    nk_layout_row_dynamic(&ui->ctx, 20.0f, 1);
    nk_bool a = *active ? nk_true : nk_false;
    int changed = nk_checkbox_label(&ui->ctx, label, &a);
    *active = a ? 1 : 0;
    return changed;
}

int host_ui_button_label(struct HostUi *ui, const char *label) {
    if (!ui || !label) return 0;
    nk_layout_row_dynamic(&ui->ctx, 24.0f, 1);
    return nk_button_label(&ui->ctx, label);
}

float host_ui_slide_float(struct HostUi *ui, float min, float val, float max, float step) {
    if (!ui) return val;
    nk_layout_row_dynamic(&ui->ctx, 20.0f, 1);
    return nk_slide_float(&ui->ctx, min, val, max, step);
}

/* `< value >` selector row: -1 / +1 when a side button is clicked, else 0. */
int host_ui_enum_row(struct HostUi *ui, const char *value, float h) {
    if (!ui || !value) return 0;
    nk_layout_row_dynamic(&ui->ctx, h, 3);
    int dir = 0;
    if (nk_button_label(&ui->ctx, "<")) dir = -1;
    nk_label(&ui->ctx, value, NK_TEXT_CENTERED);
    if (nk_button_label(&ui->ctx, ">")) dir = 1;
    return dir;
}

int host_ui_edit(struct HostUi *ui, char *buf, int cap) {
    if (!ui || !buf || cap <= 1) return 0;
    nk_flags flags = NK_EDIT_FIELD | NK_EDIT_SIG_ENTER | NK_EDIT_SELECTABLE | NK_EDIT_CLIPBOARD | NK_EDIT_GOTO_END_ON_ACTIVATE;
    return (int)nk_edit_string_zero_terminated(&ui->ctx, flags, buf, cap, nk_filter_default);
}

int host_ui_edit_committed(void) { return NK_EDIT_COMMITED; }

void host_ui_bar(struct HostUi *ui, int n, const float *x0, const float *x1, const unsigned char *rgba) {
    if (!ui || n < 0) return;
    struct nk_rect b;
    if (nk_widget(&b, &ui->ctx) == NK_WIDGET_INVALID) return;
    struct nk_command_buffer *canvas = nk_window_get_canvas(&ui->ctx);
    nk_fill_rect(canvas, b, 0, nk_rgb(28, 28, 32));
    for (int i = 0; i < n; i++) {
        float a = x0[i];
        float c = x1[i];
        if (c < a) continue;
        struct nk_rect s = b;
        s.x = b.x + a * b.w;
        s.w = (c - a) * b.w;
        if (s.w < 0.5f) continue;
        const unsigned char *col = rgba + i * 4;
        nk_fill_rect(canvas, s, 0, nk_rgba(col[0], col[1], col[2], col[3]));
    }
    nk_stroke_rect(canvas, b, 0, 1.0f, nk_rgb(140, 140, 150));
}

int host_ui_convert(struct HostUi *ui, struct HostUiCmd *cmds, int max_cmds, struct HostUiDraw *out) {
    if (!ui || !out) return 0;
    nk_buffer_clear(&ui->cmds);
    nk_buffer_clear(&ui->vbuf);
    nk_buffer_clear(&ui->ibuf);
    nk_convert(&ui->ctx, &ui->cmds, &ui->vbuf, &ui->ibuf, &ui->config);
    out->verts = nk_buffer_memory_const(&ui->vbuf);
    out->vert_stride = 20;
    out->vert_count = (int)(nk_buffer_total(&ui->vbuf) / 20);
    out->indices = nk_buffer_memory_const(&ui->ibuf);
    out->index_count = (int)(nk_buffer_total(&ui->ibuf) / sizeof(nk_draw_index));
    int n = 0;
    int offset = 0;
    const struct nk_draw_command *cmd;
    nk_draw_foreach(cmd, &ui->ctx, &ui->cmds) {
        if (!cmd->elem_count) continue;
        if (n >= max_cmds) break;
        cmds[n].x = cmd->clip_rect.x;
        cmds[n].y = cmd->clip_rect.y;
        cmds[n].w = cmd->clip_rect.w;
        cmds[n].h = cmd->clip_rect.h;
        cmds[n].elem_count = (int)cmd->elem_count;
        cmds[n].index_offset = offset;
        cmds[n].tex = (int)cmd->texture.id;
        offset += (int)cmd->elem_count;
        n++;
    }
    return n;
}

int host_ui_index_size(void) { return (int)sizeof(nk_draw_index); }

void host_ui_finish(struct HostUi *ui) {
    if (!ui) return;
    nk_clear(&ui->ctx);
}

int host_ui_key_shift(void) { return NK_KEY_SHIFT; }
int host_ui_key_ctrl(void) { return NK_KEY_CTRL; }
int host_ui_key_enter(void) { return NK_KEY_ENTER; }
int host_ui_key_tab(void) { return NK_KEY_TAB; }
int host_ui_key_backspace(void) { return NK_KEY_BACKSPACE; }
int host_ui_key_up(void) { return NK_KEY_UP; }
int host_ui_key_down_key(void) { return NK_KEY_DOWN; }
int host_ui_key_left(void) { return NK_KEY_LEFT; }
int host_ui_key_right(void) { return NK_KEY_RIGHT; }
int host_ui_key_del(void) { return NK_KEY_DEL; }

/* Console font (the screen-scaled one pushed while the console window is
 * open). The console's Rust layout derives its row heights from it. */
float host_ui_console_font_height(struct HostUi *ui) {
    if (!ui || !ui->console_font) return 13.0f;
    return ui->console_font->handle.height;
}

/* Lines `text` occupies at wrap width `avail` under nuklear's word wrap —
 * the same greedy clamp loop nk_widget_text_wrap runs (fill up to the width,
 * break after a space, split an overlong word per glyph), so the count
 * matches what nk_label_colored_wrap draws when its row is tall enough.
 * `avail` is the text column width (the label's widget bounds); the live
 * text padding is applied here exactly like the label does. Never runs the
 * label's height clip, so a row can be sized for every continuation line. */
int host_ui_console_wrap_lines(struct HostUi *ui, const char *text, float avail) {
    if (!ui || !text || !ui->console_font || avail <= 0.0f) return 1;
    const struct nk_user_font *f = &ui->console_font->handle;
    int len = (int)strlen(text);
    if (len <= 0) return 1;
    float line_w = avail - 2.0f * ui->ctx.style.text.padding.x;
    if (line_w <= 0.0f) return 1;
    nk_rune separator = ' ';
    int lines = 1;
    int done = 0;
    int glyphs;
    float width;
    int fitting = nk_text_clamp(f, text, len, line_w, &glyphs, &width, &separator, 1);
    while (done < len) {
        if (fitting <= 0) break;
        done += fitting;
        if (done >= len) break;
        lines++;
        fitting = nk_text_clamp(f, text + done, len - done, line_w, &glyphs,
                                &width, &separator, 1);
    }
    return lines;
}

/* Wrapped label: the caller sets the row height (multiple text lines). */
void host_ui_label_wrap(struct HostUi *ui, const char *text, float r, float g, float b, float a) {
    if (!ui || !text) return;
    nk_label_colored_wrap(&ui->ctx, text, nk_rgba_f(r, g, b, a));
}

/* Full-width console command row of `h` px: the edit field fills the whole
 * row. The row is the console's only keyboard target, so the edit is focused
 * every frame and keeps the keyboard on click frames: a press outside the
 * edit field (log, suggestions, scrollbar, another window) is masked from
 * the edit for that one call, so text and Enter typed on the click frame are
 * not dropped — the clicked widget consumed the press independently, and
 * clicks inside the field still use nuklear's native caret placement and
 * selection. `caret_glyph_index` parks the caret at a glyph index after a
 * programmatic text replacement (nuklear's edit cursor counts glyphs, not
 * bytes — pass the glyph count to place it after the whole text); negative
 * keeps the user's caret. Returns the edit flags (commit = NK_EDIT_COMMITED). */
int host_ui_console_edit(struct HostUi *ui, char *buf, int cap, float h,
                         int caret_glyph_index) {
    if (!ui || !buf || cap <= 1) return 0;
    if (!ui->ctx.current || !ui->ctx.current->layout) return 0;
    struct nk_window *win = ui->ctx.current;
    /* The edit draws its text top-aligned inside the inner area while the
     * caret is centered in it; pad so the text line centers in the
     * caller-provided row height (nk_do_edit then derives its single-line
     * row_height from the inner area again, keeping caret and selection
     * aligned with the glyphs). */
    const struct nk_user_font *f = &ui->console_font->handle;
    float pad_y = (h - f->height) * 0.5f - ui->ctx.style.edit.border;
    if (pad_y < 0.0f) pad_y = 0.0f;
    ui->ctx.style.edit.padding.y = pad_y;
    nk_layout_row_dynamic(&ui->ctx, h, 1);
    nk_edit_focus(&ui->ctx, NK_EDIT_ALWAYS_INSERT_MODE);
    if (caret_glyph_index >= 0) {
        /* Clamp a miscounting caller: past-the-end glyph indices are never
         * drawn by nuklear (neither cursor branch matches). */
        int glyphs = nk_utf_len(buf, (int)strlen(buf));
        int pos = caret_glyph_index < glyphs ? caret_glyph_index : glyphs;
        if (pos < 0) pos = 0;
        win->edit.cursor = pos;
        win->edit.sel_start = pos;
        win->edit.sel_end = pos;
    }
    nk_flags flags = NK_EDIT_FIELD | NK_EDIT_SIG_ENTER | NK_EDIT_SELECTABLE
        | NK_EDIT_CLIPBOARD | NK_EDIT_GOTO_END_ON_ACTIVATE;
    /* nk_begin marks a background window read-only when another window
     * overlaps it (nuklear.h ~20781); scoped to this edit call only, the
     * console keeps keyboard ownership while every other widget of the
     * window stays ROM'd and reads no input. */
    nk_flags saved_layout_flags = win->layout->flags;
    win->layout->flags = saved_layout_flags & ~(nk_flags)NK_WINDOW_ROM;
    /* A press outside the edit field (log, suggestions, scrollbar, another
     * window) must not deactivate the edit on its click frame — that would
     * drop the text and Enter typed on that same frame. The clicked widget
     * consumed the press independently, so mask the click for the edit only
     * and restore it right after; clicks inside the field keep nuklear's
     * native caret placement and selection. */
    struct nk_rect edit_bounds = nk_widget_bounds(&ui->ctx);
    struct nk_input *in = &ui->ctx.input;
    unsigned char saved_click = in->mouse.buttons[NK_BUTTON_LEFT].clicked;
    if (saved_click && !NK_INBOX(in->mouse.pos.x, in->mouse.pos.y,
                                 edit_bounds.x, edit_bounds.y,
                                 edit_bounds.w, edit_bounds.h)) {
        in->mouse.buttons[NK_BUTTON_LEFT].clicked = 0;
    }
    int ret = (int)nk_edit_string_zero_terminated(&ui->ctx, flags, buf, cap,
                                                  nk_filter_default);
    in->mouse.buttons[NK_BUTTON_LEFT].clicked = saved_click;
    win->layout->flags = saved_layout_flags;
    return ret;
}
