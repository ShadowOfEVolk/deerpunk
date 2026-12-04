---
draft: true
---

# deerpunk design language

The visual identity of the documentation site and of every figure in it. Anyone who writes a
page, a component or an infographic for `docs/` follows this file, so that work by different
people reads as one product. This file is a contributor document: `draft: true` keeps it out
of the published site.

## 1. Concept

**A retro engine from a frozen world.** deerpunk is a deer and a machine at once: living
antler and bone fused with rusted iron plates, a single pale cyan eye glowing under hoarfrost.
The engine is GoldSrc in lineage and modern on the GPU, and the design says both: cold steel
surfaces, frost, pixel typography and stepped motion (the retro part), clean layout, fast
search and accurate diagrams (the modern part).

Three materials carry the identity, and each has one job:

| Material | Token | Job in the interface |
|---|---|---|
| Rust | `--dp-rust` | The warm accent. Links, active state, the hot path, the GPU zone. |
| Ice | `--dp-ice` | The cold accent. Data flow, frost highlights, the client zone. |
| Antler bone | `--dp-bone` | The third tone. The server zone, quotes, organic lines. |

Everything else is cold steel: desaturated blue-grey neutrals. The identity lives in the
chrome, in figures and in typography, never in body text, which stays plain and readable.

## 2. Color

All colors are CSS custom properties defined in `src/styles/tokens.css`. Components and
figures use tokens and never hard-code a color. The palette flips with the Starlight theme:

- **Frozen night** (dark): near-black blue-grey background, frost-white text.
- **Snowfield** (light): icy paper background, charcoal text, darker rust and ice so they
  stay readable.

Core tokens:

| Token | Purpose |
|---|---|
| `--dp-bg`, `--dp-surface`, `--dp-surface-2` | Page, panels, raised panels |
| `--dp-border`, `--dp-border-strong` | Lines, stronger lines and strokes |
| `--dp-text`, `--dp-text-muted` | Text |
| `--dp-rust`, `--dp-rust-bright`, `--dp-rust-deep`, `--dp-rust-dim` | Accent and its hover, fill and tint |
| `--dp-ice`, `--dp-ice-bright`, `--dp-ice-deep`, `--dp-ice-dim` | Second accent and its variants |
| `--dp-bone`, `--dp-bone-fill` | Third tone and its fill |
| `--dp-steel` | Machinery shapes, neutral arrows |
| `--dp-snow` | Pixel snow on the landing hero |
| `--dp-amber`, `--dp-ok`, `--dp-danger` | Status lamps |
| `--dp-grain-opacity`, `--dp-scanline` | Strength of the grain and scanline overlays |

Starlight derives its own colors from the `--sl-color-*` variables set in the same file.

Contrast: text and link colors keep at least 4.5:1 against the surface they sit on, in both
themes. Color is never the only carrier of meaning; every zone also has a label.

## 3. Typography

| Role | Font | Used for |
|---|---|---|
| Display | Handjet (variable) | Wordmark, page titles (`h1`, `h2`), card titles, figure label strips |
| Label | ProggyClean, 16px, uppercase | Short labels: sidebar group titles, eyebrows, figure strips, table headers |
| Body | System sans | Prose |
| Code | System monospace | Code and inline code |

ProggyClean is the engine's own host UI font (`crates/engine-renderer/assets/internal/fonts`,
MIT) and is drawn on a 16px bitmap grid, so it is never resized or used for running text.
Handjet comes from the `@fontsource-variable/handjet` package and is self-hosted.

## 4. Surfaces

- **Pixel corners.** Panels, buttons, cards and figure frames are clipped with stepped corners
  (`--dp-corner` is the step). This is the signature retro motif; rounded corners are not used.
- **Grain.** A faint noise overlay (`--dp-grain-opacity`) on the header, the hero and cards.
  Never behind body text.
- **Scanlines.** Thin horizontal lines (`--dp-scanline`) on code blocks and figure canvases.
- **Dashed rules.** Square dashes, like pixels, for separators and table borders.

## 5. Motion

Motion explains; it does not decorate for its own sake.

1. **Mechanical.** Decorative movement is stepped (`steps()`), not eased: tokens advance node
   to node, cursors blink, scanlines sweep.
2. **Meaningful.** Something moves only to show order, direction or transformation.
3. **Short.** Interface transitions take 120–200 ms. Figure loops run 4–8 s.
4. **Considerate.** Every animation stops under `prefers-reduced-motion`, showing its final
   state, pauses while a figure is off screen, and never blocks reading.
5. **Cold.** Highlights are ice glints; the hot path is rust.

## 6. Figures

A figure is any diagram that explains the engine: structure, flow, data format or sequence.

### When to use what

| Need | Use |
|---|---|
| A process with an order (frame loop, handshake, hot reload, cull) | `<Pipeline>`, `<Sequence>` or `<Walkthrough>` |
| A structure (crate map, memory layout, directory tree, render graph) | Bespoke inline SVG in `<Fig>` |
| Prose that must be read in order | Starlight `<Steps>` |

No figure for what the text already says. A diagram earns its place only when it shows
something prose cannot: a bit or byte layout, a topology with branching or several actors,
a spatial arrangement. A grid of cells is a table, a directory is a `text` tree, a straight
line of steps is a list.

### Rules for every figure

- One idea per figure. The label states the takeaway; the caption adds one sentence at most.
- At most eight boxes in a static figure and six stages in a pipeline. Split larger systems.
- Use the real names from the code: crate, function, cvar, MethodDB name.
- Text in SVG is 13–14px at the figure's natural width and never below 12px. Labels are six
  words at most; the explanation lives in the prose around the figure.
- Colors come from tokens. Zones: `server` is bone, `client` is ice, `gpu` is rust, `shared`
  is steel. Data flow is ice, control and the hot path are rust.
- Every animated figure has a static reading: at its final state all boxes, arrows and labels
  are visible.
- Accessible: `role="img"` with an `aria-label` on bespoke SVG; controls are keyboard-operable.
- No emoji as icons. No external images. The one exception is an engine capture produced by
  `docs/scripts/shots.py`: WebP files that live in `figures/` next to the page that uses
  them. A capture that loops has a static reading like any animated figure: a still with
  its key poses replaces the loop under `prefers-reduced-motion: reduce` and in print.

### Bespoke SVG vocabulary

Classes from `src/styles/fig.css` work in both `.md` and `.mdx` files:

| Class | Element | Purpose |
|---|---|---|
| `dp-svg` | `<svg>` | Root: fonts, text color, `viewBox` width 960 or 720 |
| `dp-zone--server` … `dp-zone--shared` | `<g>` | Sets `--dp-zone` for everything inside |
| `dp-box` | `<rect>` | Steel panel; `dp-box--zone` colors it by zone, `dp-box--hot` marks the hot path |
| `dp-arrow`, `dp-arrow--data`, `dp-arrow--control`, `dp-arrow--dashed` | `<path>` | Connectors |
| `dp-flow` | `<path>` | Animated dashes (signal travelling) |
| `dp-label`, `dp-mono`, `dp-dim` | `<text>` | Sans label, ProggyClean label, secondary text |
| `dp-token` | `<rect>` | The square that travels in a bespoke animation |

### Figure kit

MDX pages import the kit from `@/components/fig`. The live reference is the page
`docs/guide/figures.mdx`.

```mdx
import { Fig, Pipeline, Sequence, Walkthrough } from '@/components/fig';

<Fig label="FRAME LOOP" caption="One tick of the host loop.">
  <svg class="dp-svg" viewBox="0 0 960 360" role="img" aria-label="Server, client and GPU in one frame">
    <!-- bespoke drawing -->
  </svg>
</Fig>

<Pipeline
  label="HOST FRAME"
  caption="Each frame walks these stages in order."
  stages={[
    { id: 'sim', label: 'server_frame', hint: 'Authoritative simulation and the physics step.', zone: 'server' },
    { id: 'extract', label: 'Extract', hint: 'World state becomes flat draw lists.', zone: 'client' },
    { id: 'encode', label: 'Encode and present', hint: 'The render graph records and submits.', zone: 'gpu' },
  ]}
/>

<Sequence
  label="JOIN"
  actors={[{ id: 'cl', label: 'Client', zone: 'client' }, { id: 'sv', label: 'Server', zone: 'server' }]}
  messages={[
    { from: 'cl', to: 'sv', label: 'connect', kind: 'control' },
    { from: 'sv', to: 'cl', label: 'PrefabDef', kind: 'data' },
  ]}
/>

<Walkthrough
  label="GPU SCENE"
  steps={[
    { title: 'Slots', body: 'The gamelib keeps scene slots alive.', focus: ['slots'] },
    { title: 'Cull', body: 'A compute pass rejects hidden geometry.', focus: ['cull'] },
  ]}
>
  <svg class="dp-svg" viewBox="0 0 960 420"><!-- groups with id="slots" and id="cull" --></svg>
</Walkthrough>
```

- `Fig`: frame with corner brackets, a ProggyClean label strip and an optional caption.
- `Pipeline`: stages in a row, a token travels through them, the active stage is highlighted
  and its `hint` is shown beneath.
- `Sequence`: lanes per actor; messages appear in order and the diagram loops.
- `Walkthrough`: the drawing stays in view while the reader scrolls the steps; each step
  highlights the groups listed in `focus`.
- `Shot`: the `Fig` frame around an engine capture,
  `import { Shot } from '@/components/fig'`; props `label`, `alt`, `still` (an imported
  WebP), `loop` (an optional animated WebP) and `caption`.

## 7. Pages

- Pages of the manual are MDX files under `docs/guide/<section>/`. There is no second layer
  of reference documents: what a page needs lives in the guide, and the site's sidebar lists
  every page.
- The first `#` heading is the page title; do not repeat it in the body.
- Open with a lead of two or three sentences: what the page explains and when you need it.
- Sections follow the order: how it works (with a figure only where section 6 allows one),
  the details, where it lives in the source, related pages.
- Use Starlight components freely: `<Aside>` for notes and warnings, `<Tabs>` for
  alternatives, `<Steps>` for tutorials, tables for references.
- Links between pages are relative and keep their file extension (`../networking/replication.mdx`);
  the site turns them into page links.
- A page that carries a bespoke 960-unit figure sets `tableOfContents: false` in its frontmatter.
  The content then uses the whole column and the figure renders close to its natural size, while
  running text keeps a narrower measure. Pages without such a figure keep the table of contents.
