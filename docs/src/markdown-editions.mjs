/**
 * Markdown editions of the manual for LLM readers.
 *
 * The `starlight-llms-txt` plugin renders every page to HTML and converts it back to
 * Markdown, which is what turns MDX components (asides, tabs, steps, code blocks) into
 * plain text. It writes `llms.txt`, `llms-full.txt` and `llms-small.txt`. This module
 * supplies what the plugin leaves to the site: the page index inside `llms.txt`, the page
 * order, and a Markdown twin of every page at `<page path>.md`.
 */
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import matter from 'gray-matter';
import { SIDEBAR } from './sidebar.mjs';

export const LLM_TITLE = 'deerpunk manual';
export const LLM_DESCRIPTION =
  'Manual of the deerpunk game engine for authors of game libraries. Each page is also ' +
  'served as plain Markdown at the address listed below. Read this index first, then fetch ' +
  'only the pages you need.';

/** Boundary the plugin writes between two pages of `llms-full.txt`; the twins are cut along it. */
export const PAGE_SEPARATOR = '\n\n<!-- page -->\n\n';

/** Every page of the manual in reading order. */
export const MANUAL_PAGES = SIDEBAR.flatMap((group) => group.items);

/** Frontmatter and title of a page, resolved the way `src/content.config.ts` resolves them. */
async function readPage(slug) {
  const source = await readFile(new URL(`../${slug}.mdx`, import.meta.url), 'utf8');
  const { data } = matter(source);
  const title = data.title ?? source.match(/^#\s+(.+?)\s*$/m)?.[1].replaceAll('`', '');
  return { description: data.description, title };
}

/** The "Pages" section of `llms.txt`: every page with its description, in reading order. */
export async function pageIndex(root) {
  const sections = [];
  for (const { label, items } of SIDEBAR) {
    const links = [];
    for (const { slug, label: text } of items) {
      const { description } = await readPage(slug);
      links.push(`- [${text}](${root}${slug}.md)${description ? `: ${description}` : ''}`);
    }
    sections.push(`### ${label}\n\n${links.join('\n')}`);
  }
  return `## Pages\n\n${sections.join('\n\n')}`;
}

/**
 * Relinks `llms-full.txt` and `llms-small.txt` and cuts the full file into one twin per
 * page. The plugin writes page links relative to the site root (`/deerpunk/…`), which has
 * no origin once the file is read away from the site.
 */
export async function writePageTwins(outDir, root) {
  const toAbsolute = (text) => text.replaceAll(`](${new URL(root).pathname}`, `](${root}`);
  const full = join(outDir, 'llms-full.txt');
  const text = toAbsolute(await readFile(full, 'utf8'));
  await writeFile(full, text);
  const small = join(outDir, 'llms-small.txt');
  await writeFile(small, toAbsolute(await readFile(small, 'utf8')));
  const parts = text
    .split(PAGE_SEPARATOR)
    .filter((part) => !part.startsWith('<SYSTEM>'));
  for (const [index, { slug }] of MANUAL_PAGES.entries()) {
    const part = parts[index];
    const { title } = await readPage(slug);
    // A part that is not the page it is indexed by would publish one page under another
    // page's address, so the order of `llms-full.txt` is checked against the page titles.
    if (!part?.startsWith(`# ${title}\n`)) {
      throw new Error(`Part ${index} of llms-full.txt is not the page "${slug}" ("${title}")`);
    }
    const file = join(outDir, `${slug}.md`);
    await mkdir(dirname(file), { recursive: true });
    const footer =
      `Figures are not reproduced in Markdown. The page with its drawings: ${root}${slug}/. ` +
      `Index of the manual: ${root}llms.txt.`;
    await writeFile(file, `${part}\n\n---\n${footer}\n`);
  }
}
