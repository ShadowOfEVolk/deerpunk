# deerpunk documentation

Documentation for game and tool authors using the engine. Every page is an MDX file under
`guide/`; the navigation order below is the one the site's sidebar uses.

| Section | Pages |
|---------|-------|
| [intro](guide/intro/introduction.mdx) | [Introduction](guide/intro/introduction.mdx) · [Getting started](guide/intro/getting-started.mdx) · [Creating a project](guide/intro/creating-a-project.mdx) · [Architecture](guide/intro/architecture.mdx) |
| [gamelib](guide/gamelib/lifecycle.mdx) | [Game library lifecycle](guide/gamelib/lifecycle.mdx) · [MethodDB in depth](guide/gamelib/methoddb.mdx) · [Components and systems](guide/gamelib/components-and-systems.mdx) · [Console commands and cvars](guide/gamelib/console-and-cvars.mdx) |
| [world](guide/world/world-and-scenes.mdx) | [Worlds and scenes](guide/world/world-and-scenes.mdx) · [Physics](guide/world/physics.mdx) · [Particles](guide/world/particles.mdx) · [Skinning and skeletal animation](guide/world/animation.mdx) |
| [network](guide/networking/replication.mdx) | [Replication](guide/networking/replication.mdx) · [Predict](guide/networking/predict.mdx) · [Prediction and interpolation](guide/networking/prediction-and-interpolation.mdx) · [User messages](guide/networking/user-messages.mdx) |
| [rendering](guide/rendering/frame-pipeline.mdx) | [The frame on the GPU](guide/rendering/frame-pipeline.mdx) · [The GPU scene](guide/rendering/gpu-scene.mdx) · [Culling](guide/rendering/culling.mdx) · [Draw submission](guide/rendering/draw-submission.mdx) · [Light, tonemap and post FX](guide/rendering/lighting-and-post.mdx) |
| [materials](guide/materials/materials.mdx) | [Materials](guide/materials/materials.mdx) · [Writing shaders](guide/materials/shader-authoring.mdx) · [Vertex layouts](guide/materials/vertex-layouts.mdx) · [Textures](guide/materials/textures.mdx) |
| [assets](guide/assets/gamedir.mdx) | [The gamedir](guide/assets/gamedir.mdx) · [Resources and loaders](guide/assets/resource-pipeline.mdx) · [Meshes](guide/assets/meshes.mdx) · [Prefabs and maps](guide/assets/prefabs-and-maps.mdx) |
| [ui](guide/ui/ui-overview.mdx) | [User interface](guide/ui/ui-overview.mdx) · [UI data and scripting](guide/ui/ui-data-and-scripting.mdx) |
| [audio](guide/audio/audio.mdx) | [Audio](guide/audio/audio.mdx) |
| [tooling](guide/tooling/studio.mdx) | [Studio](guide/tooling/studio.mdx) · [Inspector and MCP](guide/tooling/inspector-and-mcp.mdx) · [Headless mode and scripts](guide/tooling/headless-and-scripts.mdx) · [Console reference](guide/tooling/console-reference.mdx) |
| [advanced](guide/advanced/debugging.mdx) | [Debugging and profiling](guide/advanced/debugging.mdx) · [Extending the engine](guide/advanced/extending.mdx) · [MethodDB API reference](guide/gamelib/methoddb-api.mdx) |

Game code lives in a **game library** (`cdylib`). The engine loads it and exposes services only through **MethodDB** string names resolved at init time. Safe Rust wrappers live in `crates/engine-api`.

## Documentation site

The pages are published as a website built with [Starlight](https://starlight.astro.build/): <https://shadowofevolk.github.io/deerpunk/>. The site reads the MDX files in place; this `README.md` is not published. [DESIGN.md](DESIGN.md) is the design language of the site and is not published either.

```sh
cd docs
npm install
npm run dev
```

## Markdown editions

Every page is also published as plain Markdown for LLM readers. It is generated at build time
by [`starlight-llms-txt`](https://github.com/delucis/starlight-llms-txt) from the rendered pages,
so MDX components come out as plain text.

| Address | Content |
|---------|---------|
| `llms.txt` | Index of the manual: every page with its description, in sidebar order |
| `<page path>.md` | One page as Markdown, for example `guide/gamelib/methoddb.md` |
| `llms-full.txt` | The whole manual in one file |
| `llms-small.txt` | The manual without notes, tips and collapsible details |

Drawings are not reproduced; a figure keeps its label and caption. The per-page files are cut
from `llms-full.txt` after the build (`src/markdown-editions.mjs`), so they exist in the build
output only, not under `npm run dev`.
