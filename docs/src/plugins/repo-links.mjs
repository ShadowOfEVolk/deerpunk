import { existsSync } from 'node:fs';
import { dirname, extname, isAbsolute, relative, resolve, sep } from 'node:path';
import { slug } from 'github-slugger';

const REPO_BLOB_BASE = 'https://github.com/ShadowOfEVolk/deerpunk/blob/main/';

/**
 * Depth-first walk over a node tree, calling `visitor` on every node.
 * Mirrors `unist-util-visit` closely enough for link rewriting without the dependency.
 */
function walk(node, visitor) {
  const children = node?.children;
  if (!Array.isArray(children)) return;
  for (const child of children) {
    visitor(child);
    walk(child, visitor);
  }
}

/** True for absolute URLs (`https:`, `mailto:`) and protocol-relative ones. */
function isExternalUrl(url) {
  return url.startsWith('//') || /^[a-z][a-z0-9+.-]*:/i.test(url);
}

/** A path relative to `root`, or `null` when the target lies outside of it. */
function pathInside(root, target) {
  const relativePath = relative(root, target);
  if (relativePath.startsWith('..') || isAbsolute(relativePath)) return null;
  return relativePath;
}

/**
 * Rewrite the site-only link forms the engine docs use so they resolve on the built site.
 * The Markdown sources keep their relative form and stay usable outside the site.
 *
 * - Docs cross-links (`api.md`, `ARCHITECTURE.md`) become links to the built pages under
 *   `options.base`, slugged the same way Astro slugs content file names.
 * - Source links that leave the docs folder (`../../crates/...`) become GitHub blob links to
 *   the referenced file, when it exists in the repository.
 */
export default function remarkRepoLinks({ base = '' } = {}) {
  return (tree, file) => {
    const sourcePath = file.path ?? file.history?.[0];
    if (!sourcePath) return;
    // The docs project root (`docs/`) sits one level inside the repository.
    const projectRoot = file.cwd ?? process.cwd();
    const repoRoot = resolve(projectRoot, '..');
    const sourceDir = dirname(isAbsolute(sourcePath) ? sourcePath : resolve(projectRoot, sourcePath));

    walk(tree, (node) => {
      if (node.type !== 'link') return;
      const url = node.url;
      if (!url || url.startsWith('#') || isExternalUrl(url)) return;

      const hashIndex = url.indexOf('#');
      const anchor = hashIndex === -1 ? '' : url.slice(hashIndex);
      const target = resolve(sourceDir, hashIndex === -1 ? url : url.slice(0, hashIndex));
      const projectPath = pathInside(projectRoot, target);

      // Docs cross-link: a Markdown file inside the docs project.
      if (projectPath?.endsWith('.md') && existsSync(target)) {
        const pagePath = projectPath
          .slice(0, -extname(projectPath).length)
          .split(sep)
          .map((segment) => slug(segment))
          .join('/');
        node.url = `${base}/${pagePath}/${anchor}`;
        return;
      }

      // Source link to a file elsewhere in the repository.
      const repoPath = pathInside(repoRoot, target);
      if (repoPath && existsSync(target)) {
        node.url = REPO_BLOB_BASE + repoPath.split(sep).join('/');
      }
    });
  };
}
