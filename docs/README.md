# deerpunk documentation

Documentation for game and tool authors using the engine.

## Reference (root pages)

| Document | Contents |
|----------|----------|
| [api.md](api.md) | **MethodDB** — every `v1:*` method, source file, and DLL scope |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Process model, host loop, client vs server, rendering |
| [network.md](network.md) | Wire protocol, replication, user messages, sounds |
| [assets.md](assets.md) | `gamedir`, materials, meshes, resources |
| [renderer.md](renderer.md) | GPU pipeline: extract, prepare, cull, mesh allocators, indirect draw |
| [shaders/mesh_draw_slot.md](shaders/mesh_draw_slot.md) | Required `instance_index` draw-slot include for mesh shaders |

## Manual (`guide/`)

Task-oriented chapters; each page links back to the reference pages above.

| Section | Pages |
|---------|-------|
| [intro](guide/intro/introduction.mdx) | [Introduction](guide/intro/introduction.mdx) · [Getting started](guide/intro/getting-started.mdx) · [Creating a project](guide/intro/creating-a-project.mdx) |
| [gamelib](guide/gamelib/lifecycle.mdx) | [Game library lifecycle](guide/gamelib/lifecycle.mdx) · [MethodDB in depth](guide/gamelib/methoddb.mdx) · [Components and systems](guide/gamelib/components-and-systems.mdx) · [Console commands and cvars](guide/gamelib/console-and-cvars.mdx) |
| [world](guide/world/world-and-scenes.mdx) | [Worlds and scenes](guide/world/world-and-scenes.mdx) · [Physics](guide/world/physics.mdx) · [Particles](guide/world/particles.mdx) |
| [networking](guide/networking/replication.mdx) | [Replication](guide/networking/replication.mdx) · [Prediction and interpolation](guide/networking/prediction-and-interpolation.mdx) · [User messages](guide/networking/user-messages.mdx) |
| [rendering](guide/rendering/frame-pipeline.mdx) | [The frame on the GPU](guide/rendering/frame-pipeline.mdx) · [The GPU scene](guide/rendering/gpu-scene.mdx) · [Culling](guide/rendering/culling.mdx) · [Draw submission](guide/rendering/draw-submission.mdx) · [Light, tonemap and post FX](guide/rendering/lighting-and-post.mdx) |
| [materials](guide/materials/materials.mdx) | [Materials](guide/materials/materials.mdx) · [Writing shaders](guide/materials/shader-authoring.mdx) · [Vertex layouts](guide/materials/vertex-layouts.mdx) · [Textures](guide/materials/textures.mdx) |
| [assets](guide/assets/gamedir.mdx) | [The gamedir](guide/assets/gamedir.mdx) · [Resources and loaders](guide/assets/resource-pipeline.mdx) · [Meshes](guide/assets/meshes.mdx) · [Prefabs and maps](guide/assets/prefabs-and-maps.mdx) |
| [ui](guide/ui/ui-overview.mdx) | [User interface](guide/ui/ui-overview.mdx) · [UI data and scripting](guide/ui/ui-data-and-scripting.mdx) |
| [audio](guide/audio/audio.mdx) | [Audio](guide/audio/audio.mdx) |
| [tooling](guide/tooling/studio.mdx) | [Studio](guide/tooling/studio.mdx) · [Inspector and MCP](guide/tooling/inspector-and-mcp.mdx) · [Headless mode and scripts](guide/tooling/headless-and-scripts.mdx) · [Console reference](guide/tooling/console-reference.mdx) |
| [advanced](guide/advanced/debugging.mdx) | [Debugging and profiling](guide/advanced/debugging.mdx) · [Extending the engine](guide/advanced/extending.mdx) |

Game code lives in a **game library** (`cdylib`). The engine loads it and exposes services only through **MethodDB** string names resolved at init time. Safe Rust wrappers live in `crates/engine-api`.

## Documentation site

The same pages are published as a website built with [Starlight](https://starlight.astro.build/): <https://shadowofevolk.github.io/deerpunk/>. The site reads the Markdown and MDX files above in place; this `README.md` is not published.

```sh
cd docs
npm install
npm run dev
```
