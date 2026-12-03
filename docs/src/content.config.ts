import { readFile } from 'node:fs/promises';
import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { docsSchema, i18nSchema } from '@astrojs/starlight/schema';
import { i18nLoader } from '@astrojs/starlight/loaders';

interface LoadedDocsData {
  data: Record<string, unknown>;
  filePath?: string;
  id: string;
}

/**
 * The engine docs live at the project root (`docs/*.md`, `docs/shaders/*.md`) and are edited
 * there directly, so they are loaded in place instead of `src/content/docs/`. They carry no
 * frontmatter, so `title` (required by Starlight) is taken from the first `#` heading before
 * schema validation. Inline code marks are dropped so page titles read as plain text.
 */
function projectDocsLoader() {
  const loader = glob({ pattern: ['*.md', 'shaders/**/*.md', 'guide/**/*.mdx', '!README.md'], base: './' });
  return {
    name: 'deerpunk-docs-loader',
    load: (context) =>
      loader.load({
        ...context,
        parseData: async (args: LoadedDocsData) => {
          if (!args.data.title && args.filePath) {
            const contents = await readFile(args.filePath, 'utf8');
            args.data.title ??= contents.match(/^#\s+(.+?)\s*$/m)?.[1].replaceAll('`', '');
          }
          return context.parseData(args);
        },
      }),
  };
}

export const collections = {
  docs: defineCollection({ loader: projectDocsLoader(), schema: docsSchema() }),
  // Starlight always reads the `i18n` collection, and Astro warns on every build when it is
  // missing or empty. The site is English-only and overrides no UI strings, which is exactly
  // what the empty `src/content/i18n/en.json` declares.
  i18n: defineCollection({ loader: i18nLoader(), schema: i18nSchema() }),
};
