import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { unified } from '@astrojs/markdown-remark';
import remarkMermaid from './src/plugins/mermaid.mjs';
import remarkRepoLinks from './src/plugins/repo-links.mjs';
import remarkStripTitle from './src/plugins/strip-title.mjs';

const BASE = '/deerpunk';

/**
 * Injects the client-side Mermaid renderer on every page. The renderer decides per page
 * whether Mermaid itself is downloaded (see src/scripts/mermaid.js).
 */
const mermaidClient = {
  name: 'mermaid-client-renderer',
  hooks: {
    'astro:config:setup': ({ injectScript }) => {
      // `injectScript` takes script source, not a file path: inject an import shim, which
      // Vite resolves against the project root.
      injectScript('page', 'import "/src/scripts/mermaid.js";');
    },
  },
};

export default defineConfig({
  site: 'https://shadowofevolk.github.io',
  base: BASE,
  integrations: [
    starlight({
      title: 'deerpunk',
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
          label: 'Guides',
          items: [
            { slug: 'architecture', label: 'Architecture' },
            { slug: 'network', label: 'Networking' },
            { slug: 'assets', label: 'Assets and content' },
            { slug: 'renderer', label: 'Renderer' },
          ],
        },
        {
          label: 'Reference',
          items: [
            { slug: 'api', label: 'MethodDB API' },
            { slug: 'shaders/mesh_draw_slot', label: 'Mesh draw slot' },
          ],
        },
      ],
      customCss: ['./src/styles/custom.css'],
    }),
    mermaidClient,
  ],
  markdown: {
    // remark/rehype plugins need the unified processor; plugins passed here run before
    // Starlight’s own Markdown transforms and before Expressive Code (which rewrites
    // remaining code fences and disables Astro’s built-in Shiki).
    processor: unified({
      remarkPlugins: [[remarkRepoLinks, { base: BASE }], remarkStripTitle, remarkMermaid],
    }),
  },
});
