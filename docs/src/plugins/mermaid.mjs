/**
 * Swaps every ```mermaid code fence for a raw HTML `<pre class="mermaid">` container holding
 * the escaped diagram source. Swapping happens before rehype, so Expressive Code never sees
 * the fence and the source ships as static HTML; Mermaid renders it in the visitor's browser
 * (see src/scripts/mermaid.js).
 *
 * The source is HTML-escaped: the browser decodes character references when it builds the
 * container's text content, which is exactly what Mermaid reads. `data-pagefind-ignore`
 * keeps diagram source text out of the Pagefind search index.
 */

function escapeHtml(source) {
  return source.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

export default function remarkMermaid() {
  return (tree, file) => {
    // MDX has no raw HTML nodes; there the container is emitted as a JSX element instead.
    const isMdx = file.path?.endsWith('.mdx');
    const container = (source) =>
      isMdx
        ? {
            type: 'mdxJsxFlowElement',
            name: 'pre',
            attributes: [
              { type: 'mdxJsxAttribute', name: 'class', value: 'mermaid' },
              { type: 'mdxJsxAttribute', name: 'data-pagefind-ignore', value: true },
            ],
            children: [{ type: 'text', value: source }],
          }
        : { type: 'html', value: `<pre class="mermaid" data-pagefind-ignore>${escapeHtml(source)}</pre>` };
    const swapFences = (node) => {
      const children = node.children;
      if (!Array.isArray(children)) return;
      for (let index = 0; index < children.length; index++) {
        const child = children[index];
        if (child.type === 'code' && child.lang === 'mermaid') {
          children[index] = container(child.value);
        } else {
          swapFences(child);
        }
      }
    };
    swapFences(tree);
  };
}
