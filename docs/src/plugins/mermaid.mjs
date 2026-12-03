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
  return (tree) => {
    const swapFences = (node) => {
      const children = node.children;
      if (!Array.isArray(children)) return;
      for (let index = 0; index < children.length; index++) {
        const child = children[index];
        if (child.type === 'code' && child.lang === 'mermaid') {
          children[index] = {
            type: 'html',
            value: `<pre class="mermaid" data-pagefind-ignore>${escapeHtml(child.value)}</pre>`,
          };
        } else {
          swapFences(child);
        }
      }
    };
    swapFences(tree);
  };
}
