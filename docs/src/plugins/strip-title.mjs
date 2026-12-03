/**
 * Removes the first level-1 heading of a document.
 *
 * The engine docs open with an H1 and carry no frontmatter; the content loader turns that
 * heading into the page title (see src/content.config.ts). Starlight prints the page title
 * itself, so the heading is dropped from the body to avoid showing it twice.
 */
export default function remarkStripTitle() {
  return (tree) => {
    const firstTitle = tree.children.findIndex((node) => node.type === 'heading' && node.depth === 1);
    if (firstTitle !== -1) tree.children.splice(firstTitle, 1);
  };
}
