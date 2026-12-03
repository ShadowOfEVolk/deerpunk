import { defineConfig } from 'astro/config';
import { copyFile, readdir, readFile, stat } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import starlight from '@astrojs/starlight';
import mdx from '@astrojs/mdx';
import { unified } from '@astrojs/markdown-remark';
import remarkMermaid from './src/plugins/mermaid.mjs';
import remarkRepoLinks from './src/plugins/repo-links.mjs';
import remarkStripTitle from './src/plugins/strip-title.mjs';

const BASE = '/deerpunk';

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

/** Site-wide glue: the browser-side Mermaid renderer and the post-build step above. */
const siteScripts = {
  name: 'deerpunk-docs-site',
  hooks: {
    'astro:config:setup': ({ injectScript }) => {
      // `injectScript` takes script source, not a file path: inject an import shim, which
      // Vite resolves against the project root.
      injectScript('page', 'import "/src/scripts/mermaid.js";');
    },
    'astro:build:done': async ({ dir }) => {
      await repairCodeStylesheets(fileURLToPath(dir));
    },
  },
};

export default defineConfig({
  site: 'https://shadowofevolk.github.io',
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
      // The engine docs are loaded from the project root (`docs/*.md`, `docs/shaders/*.md`)
      // instead of `src/content/docs/`. `processedDirs` extends Starlight’s Markdown pipeline
      // (asides, heading anchors) to that location; the loader is defined in src/content.config.ts.
      markdown: {
        processedDirs: ['./'],
      },
      sidebar: [
        {
          label: 'Start here',
          items: [
            { slug: 'guide/intro/introduction', label: 'Introduction' },
            { slug: 'guide/intro/getting-started', label: 'Getting started' },
            { slug: 'guide/intro/creating-a-project', label: 'Creating a project' },
            { slug: 'architecture', label: 'Architecture' },
          ],
        },
        {
          label: 'Game library',
          items: [
            { slug: 'guide/gamelib/lifecycle', label: 'Lifecycle' },
            { slug: 'guide/gamelib/methoddb', label: 'MethodDB in depth' },
            { slug: 'guide/gamelib/components-and-systems', label: 'Components and systems' },
            { slug: 'guide/gamelib/console-and-cvars', label: 'Console and cvars' },
          ],
        },
        {
          label: 'World',
          items: [
            { slug: 'guide/world/world-and-scenes', label: 'Worlds and scenes' },
            { slug: 'guide/world/physics', label: 'Physics' },
            { slug: 'guide/world/particles', label: 'Particles' },
          ],
        },
        {
          label: 'Networking',
          items: [
            { slug: 'guide/networking/replication', label: 'Replication' },
            { slug: 'guide/networking/prediction-and-interpolation', label: 'Prediction and interpolation' },
            { slug: 'guide/networking/user-messages', label: 'User messages' },
            { slug: 'network', label: 'Wire protocol' },
          ],
        },
        {
          label: 'Rendering',
          items: [
            { slug: 'guide/rendering/frame-pipeline', label: 'The frame on the GPU' },
            { slug: 'guide/rendering/gpu-scene', label: 'The GPU scene' },
            { slug: 'guide/rendering/culling', label: 'Culling' },
            { slug: 'guide/rendering/draw-submission', label: 'Draw submission' },
            { slug: 'guide/rendering/lighting-and-post', label: 'Light, tonemap and post FX' },
            { slug: 'renderer', label: 'Renderer' },
          ],
        },
        {
          label: 'Materials and shaders',
          items: [
            { slug: 'guide/materials/materials', label: 'Materials' },
            { slug: 'guide/materials/shader-authoring', label: 'Writing shaders' },
            { slug: 'guide/materials/vertex-layouts', label: 'Vertex layouts' },
            { slug: 'guide/materials/textures', label: 'Textures' },
            { slug: 'shaders/mesh_draw_slot', label: 'Mesh draw slot' },
          ],
        },
        {
          label: 'Assets',
          items: [
            { slug: 'guide/assets/gamedir', label: 'The gamedir' },
            { slug: 'guide/assets/resource-pipeline', label: 'Resources and loaders' },
            { slug: 'guide/assets/meshes', label: 'Meshes' },
            { slug: 'guide/assets/prefabs-and-maps', label: 'Prefabs and maps' },
            { slug: 'assets', label: 'Assets and content' },
          ],
        },
        {
          label: 'Interface',
          items: [
            { slug: 'guide/ui/ui-overview', label: 'User interface' },
            { slug: 'guide/ui/ui-data-and-scripting', label: 'UI data and scripting' },
            { slug: 'guide/audio/audio', label: 'Audio' },
          ],
        },
        {
          label: 'Tooling',
          items: [
            { slug: 'guide/tooling/studio', label: 'Studio' },
            { slug: 'guide/tooling/inspector-and-mcp', label: 'Inspector and MCP' },
            { slug: 'guide/tooling/headless-and-scripts', label: 'Headless mode and scripts' },
            { slug: 'guide/tooling/console-reference', label: 'Console reference' },
          ],
        },
        {
          label: 'Advanced',
          items: [
            { slug: 'guide/advanced/debugging', label: 'Debugging and profiling' },
            { slug: 'guide/advanced/extending', label: 'Extending the engine' },
            { slug: 'api', label: 'MethodDB API' },
          ],
        },
      ],
      customCss: ['./src/styles/tokens.css', './src/styles/custom.css', './src/styles/fig.css'],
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
      remarkPlugins: [[remarkRepoLinks, { base: BASE }], remarkStripTitle, remarkMermaid],
    }),
  },
  vite: {
    resolve: {
      // Lets MDX pages import site components as '@/components/...'.
      alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
    },
  },
});
