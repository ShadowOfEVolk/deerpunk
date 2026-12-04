import { defineConfig } from 'astro/config';
import { copyFile, readdir, readFile, stat } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import starlight from '@astrojs/starlight';
import mdx from '@astrojs/mdx';
import starlightLlmsTxt from 'starlight-llms-txt';
import { unified } from '@astrojs/markdown-remark';
import remarkRepoLinks from './src/plugins/repo-links.mjs';
import remarkStripTitle from './src/plugins/strip-title.mjs';
import {
  LLM_DESCRIPTION,
  LLM_TITLE,
  MANUAL_PAGES,
  PAGE_SEPARATOR,
  pageIndex,
  writePageTwins,
} from './src/markdown-editions.mjs';
import { SIDEBAR } from './src/sidebar.mjs';

const BASE = '/deerpunk';
const SITE = 'https://shadowofevolk.github.io';
/** Root of the published site, base path included: what every Markdown edition links to. */
const SITE_ROOT = `${SITE}${BASE}/`;

/**
 * Expressive Code names its stylesheet after the number of style rules known at the moment a
 * page renders, and writes only the last variant to disk. Pages rendered earlier in the build
 * link to a name that was never written and lose their code styling. The largest stylesheet
 * contains every rule, so it is copied under the missing names.
 */
async function repairCodeStylesheets(outDir) {
  const stylesDir = join(outDir, '_astro');
  const written = [];
  for (const name of await readdir(stylesDir)) {
    if (!/^ec\.[a-z0-9]+\.css$/.test(name)) continue;
    written.push({ name, size: (await stat(join(stylesDir, name))).size });
  }
  if (written.length === 0) return;
  const complete = written.sort((a, b) => b.size - a.size)[0].name;

  const referenced = new Set();
  const collect = async (folder) => {
    for (const entry of await readdir(folder, { withFileTypes: true })) {
      const path = join(folder, entry.name);
      if (entry.isDirectory()) await collect(path);
      else if (entry.name.endsWith('.html')) {
        for (const match of (await readFile(path, 'utf8')).matchAll(/_astro\/(ec\.[a-z0-9]+\.css)/g)) {
          referenced.add(match[1]);
        }
      }
    }
  };
  await collect(outDir);

  for (const name of referenced) {
    if (name !== complete && !written.some((file) => file.name === name)) {
      await copyFile(join(stylesDir, complete), join(stylesDir, name));
    }
  }
}

/** Site-wide glue: the browser-side Mermaid renderer and the post-build steps. */
const siteScripts = {
  name: 'deerpunk-docs-site',
  hooks: {
    'astro:build:done': async ({ dir }) => {
      const outDir = fileURLToPath(dir);
      await repairCodeStylesheets(outDir);
      await writePageTwins(outDir, SITE_ROOT);
    },
  },
};

export default defineConfig({
  site: SITE,
  base: BASE,
  integrations: [
    starlight({
      title: 'deerpunk',
      logo: {
        src: './src/assets/brand/logo.svg',
        alt: 'deerpunk mark: a pixel deer with one bone antler, one rust antler and an ice-blue eye',
      },
      favicon: 'favicon.svg',
      head: [
        {
          tag: 'link',
          attrs: { rel: 'apple-touch-icon', href: `${BASE}/apple-touch-icon.png` },
        },
      ],
      description:
        'Modular game engine: authoritative server simulation, client-side rendering, MethodDB API for game libraries.',
      social: [
        {
          label: 'GitHub',
          icon: 'github',
          href: 'https://github.com/ShadowOfEVolk/deerpunk',
        },
      ],
      editLink: {
        baseUrl: 'https://github.com/ShadowOfEVolk/deerpunk/edit/main/docs/',
      },
      // The built-in 404 route looks up a `404` docs entry, which this content layout does not
      // have and warns about on every build. `src/pages/404.astro` serves the 404 page instead.
      disable404Route: true,
      // The manual lives in `docs/guide/` instead of `src/content/docs/`. `processedDirs`
      // extends Starlight’s Markdown pipeline (asides, heading anchors) to that location; the
      // loader is defined in src/content.config.ts.
      markdown: {
        processedDirs: ['./'],
      },
      sidebar: SIDEBAR,
      customCss: ['./src/styles/tokens.css', './src/styles/custom.css', './src/styles/fig.css'],
      // Markdown editions for LLM readers, written from the rendered pages so that MDX
      // components come out as plain text. `src/markdown-editions.mjs` supplies the page
      // index, fixes the page order and cuts `llms-full.txt` into per-page `.md` twins.
      plugins: [
        starlightLlmsTxt({
          projectName: LLM_TITLE,
          description: LLM_DESCRIPTION,
          details: await pageIndex(SITE_ROOT),
          // The plugin sorts by the number of leading underscores a page is promoted with,
          // so promoting the pages one by one in reading order keeps that order in its output.
          promote: MANUAL_PAGES.map(({ slug }) => slug),
          pageSeparator: PAGE_SEPARATOR,
          // Starlight's "Section titled …" anchor link on every heading and the inline SVG
          // of a drawing carry no prose; a figure keeps its label and caption.
          customSelectors: { all: ['a.sl-anchor-link', '.dp-fig__canvas'] },
        }),
      ],
    }),
    siteScripts,
    mdx(),
  ],
  markdown: {
    // remark/rehype plugins need the unified processor; plugins passed here run before
    // Starlight’s own Markdown transforms and before Expressive Code (which rewrites
    // remaining code fences and disables Astro’s built-in Shiki).
    processor: unified({
      // Technical prose is full of double dashes, straight quotes and ellipses that must
      // stay exactly as written.
      smartypants: false,
      remarkPlugins: [[remarkRepoLinks, { base: BASE }], remarkStripTitle],
    }),
  },
  vite: {
    resolve: {
      // Lets MDX pages import site components as '@/components/...'.
      alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
    },
  },
});
