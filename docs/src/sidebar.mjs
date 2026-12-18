/**
 * Navigation of the manual. Starlight renders it as the sidebar; the Markdown editions for
 * LLM readers (`src/markdown-editions.mjs`) read the same list, so they list the same
 * pages in the same groups and order.
 */
export const SIDEBAR = [
  {
    label: 'Start here',
    items: [
      { slug: 'guide/intro/introduction', label: 'Introduction' },
      { slug: 'guide/intro/getting-started', label: 'Getting started' },
      { slug: 'guide/intro/creating-a-project', label: 'Creating a project' },
      { slug: 'guide/intro/architecture', label: 'Architecture' },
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
    label: 'Signals',
    items: [
      { slug: 'guide/signals/signals', label: 'The signal bus' },
      { slug: 'guide/signals/signals-api', label: 'Signal API' },
    ],
  },
  {
    label: 'World',
    items: [
      { slug: 'guide/world/world-and-scenes', label: 'Worlds and scenes' },
      { slug: 'guide/world/physics', label: 'Physics' },
      { slug: 'guide/world/particles', label: 'Particles' },
      { slug: 'guide/world/animation', label: 'Skinning and animation' },
    ],
  },
  {
    label: 'Network',
    items: [
      { slug: 'guide/networking/replication', label: 'Replication' },
      { slug: 'guide/networking/predict', label: 'Predict' },
      { slug: 'guide/networking/prediction-and-interpolation', label: 'Prediction and interpolation' },
      { slug: 'guide/networking/user-messages', label: 'User messages' },
      { slug: 'guide/networking/voice', label: 'Voice' },
    ],
  },
  {
    label: 'Rendering',
    items: [
      { slug: 'guide/rendering/frame-pipeline', label: 'The frame on the GPU' },
      { slug: 'guide/rendering/cameras', label: 'Cameras and views' },
      { slug: 'guide/rendering/gpu-scene', label: 'The GPU scene' },
      { slug: 'guide/rendering/culling', label: 'Culling' },
      { slug: 'guide/rendering/draw-submission', label: 'Draw submission' },
      { slug: 'guide/rendering/mesh3d', label: 'Meshes on entities' },
      { slug: 'guide/rendering/lighting-and-post', label: 'Light, tonemap and post FX' },
      { slug: 'guide/rendering/light-grid', label: 'The light grid' },
    ],
  },
  {
    label: 'Materials and shaders',
    items: [
      { slug: 'guide/materials/materials', label: 'Materials' },
      { slug: 'guide/materials/shader-authoring', label: 'Writing shaders' },
      { slug: 'guide/materials/vertex-layouts', label: 'Vertex layouts' },
      { slug: 'guide/materials/textures', label: 'Textures' },
    ],
  },
  {
    label: 'Assets',
    items: [
      { slug: 'guide/assets/gamedir', label: 'The gamedir' },
      { slug: 'guide/assets/resource-pipeline', label: 'Resources and loaders' },
      { slug: 'guide/assets/meshes', label: 'Meshes' },
      { slug: 'guide/assets/prefabs-and-maps', label: 'Prefabs and maps' },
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
      { slug: 'guide/tooling/headless-and-scripts', label: 'Headless mode and checks' },
      { slug: 'guide/tooling/console-reference', label: 'Console reference' },
    ],
  },
  {
    label: 'Advanced',
    items: [
      { slug: 'guide/advanced/debugging', label: 'Debugging and profiling' },
      { slug: 'guide/advanced/extending', label: 'Extending the engine' },
      { slug: 'guide/gamelib/methoddb-api', label: 'MethodDB API' },
    ],
  },
];
