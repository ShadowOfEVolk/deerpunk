#!/usr/bin/env python3
"""Prepare the Amazon Bistro interior (wine-cellar hall) renderer test scene.

Same source and pipeline as `examples/showcase/prepare_bistro.py`, for the
`BistroInterior_Wine` file of qian-o's glTF conversion (CC-BY 4.0, Amazon
Lumberyard / NVIDIA ORCA): a large bounded single-building interior, the GI /
clustered-light testbed for the showcase. The heavy machinery (download,
KTX-Software tool discovery, Basis extraction, GPU encoding) is imported from
`prepare_bistro` so both scenes stay on one reproducible pipeline; only the
file set and the glTF rewrite live here.

    python3 examples/showcase/tools/prepare_interior.py            # everything, idempotent
    python3 examples/showcase/tools/prepare_interior.py --no-fetch # textures already in place

Output (all git-ignored): examples/showcase/gamedir/scenes/interior/
    BistroInterior_Wine.gltf  patched, standard glTF 2.0 (image URIs stay .png)
    BistroInterior_Wine.bin   geometry (unchanged)
    Textures/*.png            RGBA8 fallback, long edge at most --max-size
    Textures/*.ktx2           GPU blocks next to each PNG (sibling convention)
    LICENSE.txt               upstream license / attribution

The interior file has the same authoring quirks as the exterior (Basis KTX2
images, the packed metallic-roughness texture sitting in the
`KHR_materials_specular` slot, constant `roughnessFactor`), so the rewrite
mirrors `prepare_bistro.patch_gltf`; `KHR_materials_transmission` is kept
(the engine renders it as alpha-blend glass).

Run `python3 examples/showcase/tools/interior_lights.py` afterwards to author
the room's point lights into the patched glTF.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import sys
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXAMPLE_DIR))
import prepare_bistro as bistro  # noqa: E402  (shared download / encode machinery)

SCENE_DIR = EXAMPLE_DIR / "gamedir" / "scenes" / "interior"
GLTF_NAME = "BistroInterior_Wine.gltf"
BIN_NAME = "BistroInterior_Wine.bin"

# Top-level files: glTF + license come from the repo itself, the .bin is a
# Git LFS pointer there and this serves the real bytes (as in prepare_bistro).
DOWNLOADS = [
    (GLTF_NAME, bistro.SOURCE_RAW),
    (BIN_NAME, bistro.SOURCE_LFS),
    ("LICENSE.txt", bistro.SOURCE_RAW),
]


def download() -> None:
    for name, base in DOWNLOADS:
        url = f"{base}/{name}"
        bistro.fetch(url, SCENE_DIR / name)
        print(f"  {name}: {os.path.getsize(SCENE_DIR / name)} bytes")
    with open(SCENE_DIR / GLTF_NAME, encoding="utf-8") as f:
        uris = sorted({image["uri"] for image in json.load(f)["images"]})
    with futures.ThreadPoolExecutor(max_workers=12) as pool:
        for done, _ in enumerate(
            pool.map(lambda uri: bistro.fetch(f"{bistro.SOURCE_RAW}/{uri}", SCENE_DIR / uri), uris),
            1,
        ):
            if done % 50 == 0 or done == len(uris):
                print(f"  textures: {done}/{len(uris)}")


def convert(tools: dict[str, Path], env: dict[str, str], max_size: int) -> None:
    """The two-pass texture pipeline of `prepare_bistro.convert`, pointed at
    the interior's texture directory."""
    textures = SCENE_DIR / "Textures"
    passes: list[list[tuple]] = [[], []]
    # Pass 1: freshly downloaded Basis sources → extract PNG + overwrite the
    # Basis file in place with our GPU-ready encoding.
    for basis in sorted(textures.glob("*.ktx2")):
        if bistro.read_vk_format(basis) in bistro.OUR_TARGET_FORMATS:
            continue  # already ours; the PNG pass owns it
        srgb = basis.stem.endswith("_BaseColor")
        passes[0].append((tools, env, basis.with_suffix(".png"), basis, basis, max_size, srgb, basis.name))
    # Pass 2: PNGs whose sibling encoding is missing, stale or not ours.
    for png in sorted(textures.glob("*.png")):
        srgb = png.stem.endswith("_BaseColor")
        passes[1].append((tools, env, png, png.with_suffix(".ktx2"), None, max_size, srgb, png.name))

    counts = {"kept": 0, "encoded": 0, "skipped": 0, "failed": 0}
    failures = []
    done = 0
    total = sum(len(chunk) for chunk in passes)
    for chunk in passes:
        with futures.ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
            for result, message in pool.map(bistro.convert_one, chunk):
                done += 1
                counts[result] += 1
                if message:
                    failures.append(message)
                if done % 50 == 0 or done == total:
                    print(f"  textures: {done}/{total} ({counts['encoded']} encoded, {counts['kept']} kept, {counts['skipped']} skipped as unaligned, {counts['failed']} failed)")
    for failure in failures:
        print(f"  FAILED {failure}")
    if counts["failed"]:
        sys.exit(f"{counts['failed']} textures failed to prepare")
    print(f"  {len(list(textures.glob('*.png')))} PNG / {len(list(textures.glob('*.ktx2')))} KTX2 in {textures}")


def patch_gltf() -> None:
    """Rewrite the downloaded file into a plain spec-conformant glTF.

    Mirrors `prepare_bistro.patch_gltf`: .ktx2 URIs → .png (the loader picks
    the GPU-ready .ktx2 siblings up on its own), Basis extension removed, the
    packed metallic-roughness texture moved out of the `KHR_materials_specular`
    slot (red channel is zero everywhere, so an occlusion reading on it would
    shade everything black), constant factors reset, stale PNGs dropped.
    `KHR_materials_transmission` is kept: the loader maps it to blend glass.
    """
    path = SCENE_DIR / GLTF_NAME
    with open(path, encoding="utf-8") as f:
        gltf = json.load(f)

    for image in gltf["images"]:
        if image["uri"].endswith(".ktx2"):
            image["uri"] = image["uri"][: -len(".ktx2")] + ".png"
    for texture in gltf["textures"]:
        basisu = texture.get("extensions", {}).pop("KHR_texture_basisu", None)
        if basisu is not None:
            texture["source"] = basisu["source"]

    moved = 0
    for material in gltf["materials"]:
        extensions = material.get("extensions", {})
        pbr = material.setdefault("pbrMetallicRoughness", {})
        specular = extensions.get("KHR_materials_specular", {}).get("specularTexture")
        if specular is not None and "metallicRoughnessTexture" not in pbr:
            pbr["metallicRoughnessTexture"] = specular
            pbr["metallicFactor"] = 1.0
            pbr["roughnessFactor"] = 1.0
            moved += 1
        occlusion = material.get("occlusionTexture")
        if occlusion is not None and occlusion == pbr.get("metallicRoughnessTexture"):
            del material["occlusionTexture"]
        extensions.pop("KHR_materials_specular", None)
        if "extensions" in material and not material["extensions"]:
            del material["extensions"]
    for name in ("KHR_texture_basisu", "KHR_materials_specular"):
        for key in ("extensionsUsed", "extensionsRequired"):
            gltf[key] = [used for used in gltf.get(key, []) if used != name]
            if not gltf[key]:
                gltf.pop(key)

    # Textures the file does not reference only take disk space (the KTX2
    # siblings go with their PNGs).
    uris = {image["uri"] for image in gltf["images"]}
    for stale in list((SCENE_DIR / "Textures").glob("*.png")):
        if stale.relative_to(SCENE_DIR).as_posix() not in uris:
            stale.unlink(missing_ok=True)
            stale.with_suffix(".ktx2").unlink(missing_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(gltf, f, separators=(",", ":"))
    print(f"  patched {path.name}: {moved} packed textures moved to metallicRoughness")


README_TEXT = """\
# Bistro interior (`test interior`)

Amazon Bistro **interior** (`BistroInterior_Wine.gltf` — the building's
wine-cellar hall), the showcase's global-illumination / clustered-point-light
testbed: a bounded single-building interior lit by the time-of-day sun
through the windows plus point lights authored into the glTF
(`tools/interior_lights.py`). The engine has no global illumination, so
lamps' direct pools are visible while their indirect bounces are exactly as
missing as the renderer's GI — that absence is what this scene is for.

## Files

- `BistroInterior_Wine.gltf` — rewritten to a plain spec-conformant file
  (PNG image URIs, packed metallic-roughness texture moved out of the
  `KHR_materials_specular` slot, `KHR_texture_basisu` dropped,
  `KHR_materials_transmission` kept as alpha-blend glass, and the
  `KHR_lights_punctual` room lights added by `tools/interior_lights.py`).
- `BistroInterior_Wine.bin` — geometry, unchanged from the source.
- `Textures/` — RGBA8 PNG (long edge {max_size}) with GPU-ready ASTC 4x4
  `.ktx2` siblings (the client prefers the sibling).
- `LICENSE.txt` — the upstream license, shipped unmodified.

## Source and license

Amazon Lumberyard Bistro, interior portion — original assets
(c) 2016 Amazon Lumberyard, glTF conversion (c) 2020 NVIDIA Corporation /
Morgan McGuire, repack by qian-o
(`https://github.com/qian-o/GLTF-Assets`, commit `{commit}`) — all under
**CC-BY 4.0** (`LICENSE.txt` in this directory; full attribution text in
`examples/showcase/README.md`). The scene downloads from the pinned commit
only, so its content cannot change under the renderer tests.
"""


def write_readme(max_size: int) -> None:
    """Recreate the scene README; the directory is git-ignored, so the
    attribution must be (re)written together with the assets."""
    path = SCENE_DIR / "README.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(README_TEXT.format(max_size=max_size, commit=bistro.SOURCE_COMMIT))
    print(f"  wrote {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-fetch", action="store_true", help="skip the download (raw files already in place)")
    parser.add_argument("--max-size", type=int, default=1024, help="longest texture edge after unpacking (default 1024)")
    parser.add_argument("--ktx", help="directory containing the `ktx` and `toktx` executables (default: unpack the KTX-Software pkg into .tools/)")
    args = parser.parse_args()

    if not args.no_fetch:
        print("downloading Bistro interior")
        download()
    print("preparing textures (extract, resize, GPU-encode)")
    tools, env = bistro.find_ktx(args.ktx)
    convert(tools, env, args.max_size)
    print("rewriting glTF")
    patch_gltf()
    write_readme(args.max_size)


if __name__ == "__main__":
    main()
