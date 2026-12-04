#!/usr/bin/env python3
"""Fetch the Khronos Fox renderer test scene for `examples/showcase`.

Downloads the Khronos glTF-Sample-Assets Fox (the skinned-mesh test model:
one mesh with JOINTS_0 / WEIGHTS_0, one 24-joint skin, three animations) into
`gamedir/scenes/fox/`, converts the animations into ozz `.ozz` archives
(`tools/ozz_import.sh` — the runtime the engine's AnimationPlayer samples),
and writes the attribution the README's "Test scenes and licenses" section
points at.

    python3 examples/showcase/prepare_fox.py    # everything, idempotent

Output (git-ignored): examples/showcase/gamedir/scenes/fox/
    Fox.gltf           spec-conformant glTF 2.0 (loads with the loader
                       defaults except the unit scale — the model is authored
                       in centimetres; `client/src/scenes.rs` scales the root
                       0.01)
    Fox.bin            geometry (unchanged)
    Texture.png        the fox fur texture (unchanged)
    LICENSE.txt        upstream license / attribution
    Fox_skeleton.ozz   ozz skeleton archive (24 joints)
    Survey.ozz         ozz clip archive (3.417 s)
    Walk.ozz           ozz clip archive (0.708 s)
    Run.ozz            ozz clip archive (1.158 s)
"""

from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parent
SCENE_DIR = EXAMPLE_DIR / "gamedir" / "scenes" / "fox"

# Pinned so the scene cannot change under the renderer tests (main at the
# time of writing).
SOURCE_COMMIT = "e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea"
SOURCE_RAW = (
    f"https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/"
    f"{SOURCE_COMMIT}/Models/Fox/glTF"
)

FILES = {
    "Fox.gltf": f"{SOURCE_RAW}/Fox.gltf",
    "Fox.bin": f"{SOURCE_RAW}/Fox.bin",
    "Texture.png": f"{SOURCE_RAW}/Texture.png",
}

# Verbatim summary of the upstream LICENSE.md (see the file for the full
# text): the model is dual/triple licensed, and every part of it is available
# under CC-BY 4.0, which is the license this example relies on.
ATTRIBUTION = """Khronos Fox, from KhronosGroup/glTF-Sample-Assets (commit
{commit}, https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Fox).

License (upstream LICENSE.md):
- 3D model "Fox" by PixelMannen — Creative Commons Zero (CC0 1.0)
- Rigging and animation by tomkranis — CC BY 4.0
- glTF conversion by Asobo Studio and scurest — CC BY 4.0
  (https://github.com/KhronosGroup/glTF-Sample-Models/pull/150)

The files in this directory are redistributed unmodified. Relying on the
CC BY 4.0 grant: attribution travels with this example (README.md,
"Test scenes and licenses"). Full license text:
https://creativecommons.org/licenses/by/4.0/legalcode
""".format(commit=SOURCE_COMMIT)


def fetch(url: str, out: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "deerpunk-prepare_fox"})
    with urllib.request.urlopen(req, timeout=60) as response:
        data = response.read()
    out.write_bytes(data)
    print(f"fetched {out.name} ({len(data)} bytes)")


def import_ozz() -> None:
    """Run the ozz importer unless all `.ozz` archives already exist."""
    archives = ["Fox_skeleton.ozz", "Survey.ozz", "Walk.ozz", "Run.ozz"]
    if all((SCENE_DIR / name).is_file() for name in archives):
        print("already present: ozz archives")
        return
    tool = EXAMPLE_DIR / "tools" / "ozz_import.sh"
    subprocess.run(
        ["bash", str(tool), str(SCENE_DIR / "Fox.gltf"), str(SCENE_DIR)],
        check=True,
    )


def main() -> int:
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        out = SCENE_DIR / name
        if out.is_file() and out.stat().st_size > 0:
            print(f"already present: {name}")
            continue
        fetch(url, out)
    license_path = SCENE_DIR / "LICENSE.txt"
    if not license_path.is_file():
        license_path.write_text(ATTRIBUTION, encoding="utf-8")
        print("wrote LICENSE.txt")
    import_ozz()
    return 0


if __name__ == "__main__":
    sys.exit(main())
