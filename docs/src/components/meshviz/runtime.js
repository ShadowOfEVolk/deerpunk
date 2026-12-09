/**
 * Shared runtime for the interactive mesh infographics (guide/rendering/mesh3d).
 *
 * One master clock per figure: Motion's `animate(from, to, { onUpdate })` single-value
 * tween (the vanilla-package form that runs everywhere) drives a `t` in seconds; every
 * layer of the figure (buffer ruler, free list, handle table, event log, hints)
 * re-renders inside the `onUpdate`, so play, pause, scrub, the scene chips and hover
 * details stay in sync by construction — there is no second clock to drift. Rendering
 * is a pure function of `t`, which is what makes scrubbing backwards deterministic.
 *
 * Motion is the animation library of this page (vanilla `motion` package, no React).
 * Colors come from the site tokens only; figures re-render on theme change through the
 * token values, never hard-coded colors.
 */

import { animate } from 'motion';

/** Ease-in-out (cubic-ish), used for block growth and chip moves. */
export const easeInOut = (p) => (p < 0.5 ? 2 * p * p : 1 - (-2 * p + 2) ** 2 / 2);
/** Fast settle, used for list entrances. */
export const easeOut = (p) => 1 - (1 - p) ** 3;
/** Linear mix. */
export const mix = (a, b, p) => a + (b - a) * p;
/** 1234567 → "1,234,567". */
export const fmt = (n) => n.toLocaleString('en-US');

/** Clamp into [0, 1]. */
export const clamp01 = (p) => Math.min(Math.max(p, 0), 1);

/**
 * Wire one figure. `def`:
 * - `scenes`: ordered `{ id, label, dur, hint }`; the runtime assigns each a [t0, t1).
 * - `render(fig, view)` draws one frame from `view = { t, index, scene, p }`; called on
 *   every clock change, on hover changes and once for the initial state.
 * - `build(fig)` (optional) runs once before the first render for programmatic structure.
 *
 * The figure element carries: the SVG, `[data-viz-hint]` (active scene hint),
 * `[data-viz-chips]` (scene buttons, built here), `[data-viz-scrub]` (range input),
 * `[data-dp-action="toggle"|"restart"]` buttons.
 *
 * Lazy init and visibility: the clock only runs while the figure is on screen
 * (IntersectionObserver). `prefers-reduced-motion: reduce` skips autoplay and renders
 * the final state; scrubbing and the chips still work.
 */
export function runViz(fig, def) {
  const total = def.scenes.reduce((sum, sc) => sum + sc.dur, 0);
  let acc = 0;
  const scenes = def.scenes.map((sc) => {
    const s = { ...sc, t0: acc, t1: acc + sc.dur };
    acc = s.t1;
    return s;
  });

  const svg = fig.querySelector('svg');
  const hintEl = fig.querySelector('[data-viz-hint]');
  const chipsEl = fig.querySelector('[data-viz-chips]');
  const scrub = fig.querySelector('[data-viz-scrub]');
  const toggle = fig.querySelector('[data-dp-action="toggle"]');
  const restart = fig.querySelector('[data-dp-action="restart"]');

  const t = { value: 0 }; // the clock, in seconds; every layer renders from it
  let ctl = null;
  let playing = false;
  let userPaused = false;
  let autoPaused = false;
  let visible = false;
  let hover = null;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  // Same contract as the figure kit: controls stay hidden until scripts ran.
  document.documentElement.setAttribute('data-dp-live', '');

  function view() {
    const tv = t.value;
    let index = scenes.findIndex((s) => tv < s.t1);
    if (index < 0) index = scenes.length - 1;
    const scene = scenes[index];
    return { t: tv, index, scene, p: clamp01((tv - scene.t0) / scene.dur) };
  }

  function render() {
    const v = view();
    def.render(fig, v, hover);
    for (const chip of chipsEl?.querySelectorAll('[data-viz-chip]') ?? []) {
      chip.classList.toggle('is-active', Number(chip.dataset.vizChip) === v.index);
    }
    if (hintEl && !hover) {
      hintEl.textContent = v.scene.hint;
    }
    if (scrub && document.activeElement !== scrub) {
      scrub.value = String(v.t);
    }
  }

  function setToggle(on) {
    if (toggle) {
      toggle.textContent = on ? 'Pause' : 'Play';
      toggle.setAttribute('aria-label', on ? 'Pause animation' : 'Play animation');
    }
  }

  function stop() {
    if (ctl) {
      const dead = ctl;
      ctl = null;
      playing = false;
      dead.stop();
    }
    setToggle(false);
  }

  function play() {
    if (reduced) return;
    stop();
    playing = true;
    const remain = Math.max(total - t.value, 0.01);
    const current = animate(t.value, total, {
      duration: remain,
      ease: 'linear',
      onUpdate: (v) => {
        t.value = v;
        render();
      },
    });
    ctl = current;
    setToggle(true);
    // Loop while the figure is on screen and the user has not paused it.
    current.then?.(() => {
      if (ctl === current && playing && visible && !userPaused) {
        t.value = 0;
        play();
      }
    });
  }

  function seek(seconds) {
    const wasPlaying = playing;
    stop();
    t.value = Math.min(Math.max(seconds, 0), total);
    render();
    if (wasPlaying && !autoPaused) play();
  }

  // Scene chips: jump to the scene's start, keep playing if we were playing.
  if (chipsEl) {
    scenes.forEach((scene, index) => {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.dataset.vizChip = String(index);
      chip.className = 'mv-chip';
      chip.textContent = scene.label;
      chip.addEventListener('click', () => seek(scene.t0 + 0.001));
      chipsEl.appendChild(chip);
    });
  }

  toggle?.addEventListener('click', () => {
    userPaused = playing;
    if (playing) stop();
    else {
      userPaused = false;
      if (t.value >= total) t.value = 0;
      play();
    }
  });
  restart?.addEventListener('click', () => {
    userPaused = false;
    seek(0);
    play();
  });
  scrub?.addEventListener('input', () => seek(Number(scrub.value)));
  // Let the keyboard leave the slider without firing a seek storm.
  scrub?.addEventListener('keydown', (e) => e.stopPropagation());

  const wireHover = (el, id, detail) => {
    el.style.cursor = detail ? 'help' : '';
    el.addEventListener('pointerenter', () => {
      hover = id;
      render();
      if (detail && hintEl) hintEl.textContent = detail;
    });
    el.addEventListener('pointerleave', () => {
      hover = null;
      render();
    });
  };

  // Build runs first (it wires hover targets), then the first render draws frame 0.
  def.build?.(fig, { wireHover, hint: hintEl });
  render();

  if (reduced) {
    // Static reading: every layer at its final state.
    t.value = total;
    render();
    return;
  }

  new IntersectionObserver(
    (entries) => {
      visible = entries.some((e) => e.isIntersecting);
      if (visible) {
        if (autoPaused && !userPaused) {
          autoPaused = false;
          play();
        }
      } else if (playing) {
        autoPaused = true;
        stop();
      }
    },
    { threshold: 0.15 },
  ).observe(fig);

  // Autoplay when the figure first scrolls into view.
  new IntersectionObserver(
    (entries, obs) => {
      if (entries.some((e) => e.isIntersecting)) {
        obs.disconnect();
        visible = true;
        play();
      }
    },
    { threshold: 0.35 },
  ).observe(fig);
}

/** Set attributes on an SVG element in one call. */
export function attrs(el, values) {
  for (const [key, value] of Object.entries(values)) {
    if (value === null) el.removeAttribute(key);
    else el.setAttribute(key, String(value));
  }
}

/** Show/hide a `<g>` by opacity, with a common entrance scale. */
export function showGroup(el, alpha, scale = 1) {
  attrs(el, { opacity: alpha, transform: scale === 1 ? null : `scale(${scale})` });
}
