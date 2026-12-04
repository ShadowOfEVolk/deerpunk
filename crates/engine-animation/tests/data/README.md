# Test fixtures

Pre-built ozz `.ozz` archives used by the `deerpunk-engine-animation` tests,
imported from the Khronos glTF sample model **Fox** with
`examples/showcase/tools/ozz_import.sh` (ozz-animation 0.17.0 importer).

| File | Contents |
| --- | --- |
| `fox_skeleton.ozz` | Skeleton, 24 joints, depth-first order |
| `fox_walk.ozz` | "Walk" clip, 24 tracks, 0.708 s |
| `fox_run.ozz` | "Run" clip, 24 tracks, 1.158 s |

Regenerate from a downloaded `Fox.glb`:

```sh
curl -sL https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Models/master/2.0/Fox/glTF-Binary/Fox.glb -o /tmp/Fox.glb
examples/showcase/tools/ozz_import.sh /tmp/Fox.glb /tmp/fox-ozz
cp /tmp/fox-ozz/Fox_skeleton.ozz crates/engine-animation/tests/data/fox_skeleton.ozz
cp /tmp/fox-ozz/Walk.ozz crates/engine-animation/tests/data/fox_walk.ozz
cp /tmp/fox-ozz/Run.ozz crates/engine-animation/tests/data/fox_run.ozz
```

## Credits

- Low poly fox model by [PixelMannen](https://opengameart.org/content/fox-and-shiba),
  [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
- Rigging and animation by [@tomkranis on Sketchfab](https://sketchfab.com/models/371dea88d7e04a76af5763f2a36866bc),
  [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- glTF conversion by [@AsoboStudio and @scurest](https://github.com/KhronosGroup/glTF-Sample-Models/pull/150#issuecomment-406300118).

The `.ozz` archives here are derived data of the above and inherit the same
attribution requirements; the skeleton topology itself carries the CC-BY 4.0
rig, so keep this credit block when copying the fixtures.
