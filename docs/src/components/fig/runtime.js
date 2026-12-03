/**
 * Shared runtime for the animated figures (Pipeline, Sequence): the playback loop,
 * visibility gating, the play/pause/restart controls and the reduced-motion contract from
 * docs/DESIGN.md section 5. Each figure component ships a small script that calls into this
 * module, so every figure on a page shares one behavior.
 */

export function prefersReducedMotion() {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function wireControls(fig, { onToggle, onRestart }) {
  fig.querySelector('[data-dp-action="toggle"]')?.addEventListener('click', onToggle);
  fig.querySelector('[data-dp-action="restart"]')?.addEventListener('click', onRestart);
}

/**
 * Drives one looping figure.
 *
 * `tick(index, trackAnim)` advances the figure to `index` (0-based, wrapping back to 0)
 * every `speed` milliseconds while the figure is on screen, the tab is visible and the
 * reader has not paused it. `trackAnim` registers a Web Animation so pause/resume also
 * covers motion that is already in flight. Under `prefers-reduced-motion: reduce` nothing
 * loops: the figure gets the `is-static` class (the stylesheet turns that into the final
 * state) and `onStatic()` renders the final state in the DOM.
 *
 * Returns a playback controller, or `null` in the static case.
 */
export function figureLoop(fig, { speed, length, tick, onStatic }) {
  // Scripts run: reveal the playback controls (they are hidden until now) and mark every
  // looping figure on the page live in one go.
  document.documentElement.setAttribute('data-dp-live', '');

  if (prefersReducedMotion()) {
    fig.classList.add('is-static');
    onStatic?.();
    return null;
  }

  const toggleBtn = fig.querySelector('[data-dp-action="toggle"]');
  let index = -1;
  let timer = 0;
  let scheduled = false;
  let onScreen = false;
  let paused = false;
  let anims = [];

  const setToggle = (playing) => {
    if (!toggleBtn) return;
    toggleBtn.textContent = playing ? 'Pause' : 'Play';
    toggleBtn.setAttribute('aria-label', playing ? 'Pause animation' : 'Play animation');
  };

  const active = () => onScreen && !paused && !document.hidden;

  const trackAnim = (anim) => {
    anims = anims.filter((a) => a.playState === 'running' || a.playState === 'paused');
    anims.push(anim);
  };

  function schedule() {
    clearTimeout(timer);
    // The first step comes quickly, the loop then settles into the stage cadence.
    timer = window.setTimeout(fire, index < 0 ? Math.min(400, speed) : speed);
    scheduled = true;
  }

  const fire = () => {
    scheduled = false;
    index = (index + 1) % length;
    tick(index, trackAnim);
    if (active()) schedule();
  };

  const sync = () => {
    const playing = active();
    setToggle(playing);
    if (playing) {
      for (const anim of anims) if (anim.playState === 'paused') anim.play();
      if (!scheduled) schedule();
    } else {
      clearTimeout(timer);
      scheduled = false;
      for (const anim of anims) if (anim.playState === 'running') anim.pause();
    }
  };

  const controller = {
    toggle: () => {
      paused = !paused;
      sync();
    },
    restart: () => {
      paused = false;
      clearTimeout(timer);
      scheduled = false;
      index = -1;
      for (const anim of anims) anim.cancel();
      anims = [];
      if (active()) fire();
    },
  };

  wireControls(fig, { onToggle: controller.toggle, onRestart: controller.restart });

  new IntersectionObserver(
    (entries) => {
      onScreen = entries[entries.length - 1].isIntersecting;
      sync();
    },
    { threshold: 0.25 },
  ).observe(fig);
  document.addEventListener('visibilitychange', sync);

  return controller;
}
