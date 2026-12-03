/**
 * Client-side Mermaid rendering for the `pre.mermaid` containers produced by
 * src/plugins/mermaid.mjs. Mermaid is downloaded only when the page contains a diagram, and
 * every render re-reads Starlight's CSS custom properties, so diagrams follow the active
 * light/dark theme and re-render when the theme changes without a reload.
 */

const CONTAINER_SELECTOR = 'pre.mermaid';

// mermaid.run() replaces a container's text content with the rendered SVG, so the original
// source is kept per container to restore it before rendering again after a theme change.
const sources = new WeakMap();

// Serializes renders so overlapping triggers (page load and theme toggle) cannot interleave.
let queued = Promise.resolve();

function readCssVariable(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// Design-language theme: steel outlines on cold surfaces, rust lines for control flow, and
// ice accents for notes and secondary fills. Starlight's gray scale flips direction between
// themes, so the same variables give a subtle fill and a readable outline in both.
function themeVariables() {
  const background = readCssVariable('--sl-color-bg');
  const surface = readCssVariable('--dp-surface');
  const surface2 = readCssVariable('--dp-surface-2');
  const text = readCssVariable('--dp-text');
  const outline = readCssVariable('--dp-steel');
  const rust = readCssVariable('--dp-rust');
  const ice = readCssVariable('--dp-ice');
  const iceDeep = readCssVariable('--dp-ice-deep');
  return {
    background,
    primaryColor: surface,
    primaryTextColor: text,
    primaryBorderColor: outline,
    secondaryColor: surface2,
    secondaryTextColor: text,
    secondaryBorderColor: outline,
    // Cluster and label backgrounds sit at page level so nodes keep their subtle fill.
    tertiaryColor: background,
    tertiaryTextColor: text,
    tertiaryBorderColor: outline,
    // Control and data flow: rust lines, page-level label plates.
    lineColor: rust,
    textColor: text,
    edgeLabelBackground: background,
    labelBackgroundColor: background,
    // Frost notes: the ice accent, filled with its deep tone.
    noteBkgColor: iceDeep,
    noteTextColor: text,
    noteBorderColor: ice,
    // Sequence diagrams: steel actors, rust signals.
    actorBkg: surface2,
    actorBorder: outline,
    actorTextColor: text,
    signalColor: rust,
    signalTextColor: text,
    labelBoxBkgColor: surface2,
    labelBoxBorderColor: outline,
    labelTextColor: text,
    loopTextColor: rust,
    activationBkgColor: surface2,
    activationBorderColor: outline,
  };
}

async function renderDiagrams() {
  const containers = document.querySelectorAll(CONTAINER_SELECTOR);
  if (containers.length === 0) return;

  const { default: mermaid } = await import('mermaid');
  // `--sl-font` is only defined when the site overrides it; this is Starlight's fallback
  // chain (see its props.css).
  mermaid.initialize({
    startOnLoad: false,
    theme: 'base',
    // Mermaid 12 lays flowcharts out with ELK by default; that layout is a further
    // ~460 kB (gzip) of download on every page with a flowchart. Dagre is enough here.
    layout: 'dagre',
    fontFamily: readCssVariable('--sl-font') || readCssVariable('--sl-font-system'),
    themeVariables: themeVariables(),
  });

  for (const container of containers) {
    if (!sources.has(container)) sources.set(container, container.textContent);
    // mermaid.run() skips containers marked `data-processed`, so restore the source and
    // clear the mark to re-render already rendered diagrams with the new theme variables.
    container.textContent = sources.get(container);
    delete container.dataset.processed;
  }

  // Deliberately not caught: Mermaid errors must surface as unhandled rejections.
  await mermaid.run({ nodes: containers });
}

function scheduleRender() {
  const run = queued.then(renderDiagrams);
  // Keep the chain usable after a failed render; the rejection is still reported because
  // nothing handles `run`.
  queued = run.then(() => {}, () => {});
}

document.addEventListener('astro:page-load', scheduleRender);

// Starlight toggles `data-theme` on <html> without a reload; re-render with the new colors.
new MutationObserver(scheduleRender).observe(document.documentElement, {
  attributes: true,
  attributeFilter: ['data-theme'],
});
