#!/usr/bin/env python3
"""Author KHR_lights_punctual point lights into the prepared Bistro interior.

Same approach as `examples/showcase/bistro_lights.py` (which is imported for
the shared colour probe): every mesh node whose primitive uses an emissive
material (Paris ceiling lamps, ceiling fans, wall sconces, building lanterns)
gets a child node carrying a point light at that primitive's centre — in mesh
units, which the scene's root transform maps to metres; `range` stays metres,
matching how the engine consumes ranges. The light colour is the mean colour
of the emissive texture's lit texels, normalised so the largest channel is 1.

    python3 examples/showcase/tools/interior_lights.py

Run `examples/showcase/tools/prepare_interior.py` first (this patches its
output in place). Idempotent: previously generated `Light_*` nodes are
replaced, not duplicated.

Numbers (same engine model as the Bistro's: the loader maps glTF candela to
engine intensity as `cd × 0.001` and the shader scores irradiance as
`color × intensity × 0.35 × window²` with `window = (1 − (d/range)⁴)⁺`): a
ceiling lamp reads ≈ 0.08 on the table 2 m below it — about 14× the engine's
moonlit night level, so lamp pools and their bounce potential are clearly
visible while the `day` sun (irradiance 1.0 through the windows) still
dominates the direct lighting.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXAMPLE_DIR))
from bistro_lights import EXTENSION, LIGHT_NODE_PREFIX, mean_lit_color  # noqa: E402

try:
    from PIL import Image, ImageChops, ImageStat  # noqa: F401  (bistro_lights needs Pillow too)
except ImportError:  # pragma: no cover - environment problem, not a code path
    sys.exit("interior_lights.py needs Pillow (python3 -m pip install Pillow)")

SCENE_DIR = EXAMPLE_DIR / "gamedir" / "scenes" / "interior"
GLTF_PATH = SCENE_DIR / "BistroInterior_Wine.gltf"

# Material-name prefix → (label, intensity in candela, range in metres).
# First matching prefix wins; anything else falls back to the default.
LIGHT_CLASSES = [
    ("Paris_Ceiling_Lamp", "ceiling lamps", 240, 9.0),
    ("Paris_CeilingFan", "ceiling fans", 180, 8.0),
    ("Paris_Wall_Light_Interior", "wall lights", 110, 5.0),
    ("MASTER_Interior_01_Paris_Lantern1", "lanterns", 140, 6.0),
]
DEFAULT_CLASS = ("default", 120, 6.0)


def class_for(material_name: str) -> tuple[str, int | float, float]:
    for prefix, label, intensity, light_range in LIGHT_CLASSES:
        if material_name.startswith(prefix):
            return label, intensity, light_range
    label, intensity, light_range = DEFAULT_CLASS
    return label, intensity, light_range


def primitive_centre(primitive: dict, accessors: list[dict]) -> list[float] | None:
    """Centre of the primitive's POSITION AABB (accessor min/max, mesh units)."""
    accessor = accessors[primitive["attributes"]["POSITION"]]
    bounds_min, bounds_max = accessor.get("min"), accessor.get("max")
    if bounds_min is None or bounds_max is None:
        return None
    return [(lo + hi) * 0.5 for lo, hi in zip(bounds_min, bounds_max)]


def rebuild(doc: dict) -> tuple[dict[str, int], list[tuple[str, tuple[float, float, float]]]]:
    """Replace generated lights with a fresh pass.

    Returns per-class light counts and the resolved colour per emissive
    material (for the summary print).
    """
    materials = doc["materials"]
    meshes = doc["meshes"]
    accessors = doc["accessors"]
    nodes = doc["nodes"]

    # Emissive materials: colour from the emissive texture.
    material_colors: dict[int, tuple[float, float, float]] = {}
    for index, material in enumerate(materials):
        texture = material.get("emissiveTexture")
        if texture is None:
            continue
        image = doc["images"][doc["textures"][texture["index"]]["source"]]
        material_colors[index] = mean_lit_color(SCENE_DIR / image["uri"])

    # Drop previously generated light nodes: strip them from their parents
    # and from the node array, remapping every surviving node index.
    generated = {
        index
        for index, node in enumerate(nodes)
        if node.get("name", "").startswith(LIGHT_NODE_PREFIX)
        and EXTENSION in node.get("extensions", {})
    }
    if generated:
        remap = {old: new for new, old in enumerate(i for i in range(len(nodes)) if i not in generated)}
        for node in nodes:
            if "children" in node:
                node["children"] = [remap[c] for c in node["children"] if c not in generated]
                if not node["children"]:
                    del node["children"]
        for scene in doc.get("scenes", []):
            scene["nodes"] = [remap[r] for r in scene["nodes"] if r not in generated]
        nodes[:] = [node for i, node in enumerate(nodes) if i not in generated]

    # Keep lights that surviving nodes still reference; ours are gone with
    # their nodes. References reindex to the compacted array.
    old_lights = doc.get("extensions", {}).get(EXTENSION, {}).get("lights", [])
    keep: dict[int, int] = {}
    for node in nodes:
        light_index = node.get("extensions", {}).get(EXTENSION, {}).get("light")
        if light_index is not None and light_index not in keep:
            keep[light_index] = len(keep)
    lights = [old_lights[old] for old in sorted(keep)]
    for node in nodes:
        light_index = node.get("extensions", {}).get(EXTENSION, {}).get("light")
        if light_index is not None:
            node["extensions"][EXTENSION]["light"] = keep[light_index]

    counts: dict[str, int] = {}
    per_material_counter: dict[int, int] = {}
    for node in nodes:
        mesh_index = node.get("mesh")
        if mesh_index is None:
            continue
        for primitive in meshes[mesh_index]["primitives"]:
            material_index = primitive.get("material")
            if material_index not in material_colors:
                continue
            centre = primitive_centre(primitive, accessors)
            if centre is None:
                print(
                    f"  skip {node.get('name', '?')} primitive: POSITION accessor has no min/max"
                )
                continue
            material_name = materials[material_index].get("name", f"material_{material_index}")
            label, intensity, light_range = class_for(material_name)
            ordinal = per_material_counter.get(material_index, 0)
            per_material_counter[material_index] = ordinal + 1
            light_name = f"{LIGHT_NODE_PREFIX}{re.sub(r'[^A-Za-z0-9_]', '_', material_name)}_{ordinal}"
            light_index = len(lights)
            lights.append(
                {
                    "name": light_name,
                    "type": "point",
                    "color": list(material_colors[material_index]),
                    "intensity": intensity,
                    "range": light_range,
                }
            )
            nodes.append(
                {
                    "name": light_name,
                    "translation": centre,
                    "extensions": {EXTENSION: {"light": light_index}},
                }
            )
            node.setdefault("children", []).append(len(nodes) - 1)
            counts[label] = counts.get(label, 0) + 1

    if lights:
        extensions = doc.setdefault("extensions", {})
        extensions[EXTENSION] = {"lights": lights}
    else:
        doc.get("extensions", {}).pop(EXTENSION, None)
        if not doc.get("extensions"):
            doc.pop("extensions", None)
    for key in ("extensionsUsed", "extensionsRequired"):
        names = sorted(set(doc.get(key, [])) | {EXTENSION} if lights else set(doc.get(key, [])))
        if names:
            doc[key] = names
        else:
            doc.pop(key, None)
    summary = [
        (materials[index].get("name", f"material_{index}"), color)
        for index, color in sorted(material_colors.items())
    ]
    return counts, summary


def main() -> None:
    if not GLTF_PATH.exists():
        sys.exit(f"{GLTF_PATH} not found; run tools/prepare_interior.py first")
    with open(GLTF_PATH, encoding="utf-8") as f:
        doc = json.load(f)

    counts, summary = rebuild(doc)

    with open(GLTF_PATH, "w", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"))

    total = sum(counts.values())
    print(f"authored {total} point lights into {GLTF_PATH.name}:")
    print("  class            lights  intensity    range")
    rows = {
        label: (intensity, light_range)
        for _, label, intensity, light_range in LIGHT_CLASSES
    }
    rows[DEFAULT_CLASS[0]] = (DEFAULT_CLASS[1], DEFAULT_CLASS[2])
    for label, (intensity, light_range) in rows.items():
        if counts.get(label):
            print(f"  {label:<16} {counts[label]:>6}  {intensity:>8} cd  {light_range:>4} m")
    print("  colours are the mean lit texels of each material's emissive texture:")
    for name, color in summary:
        print(f"    {name:<44} {color}")


if __name__ == "__main__":
    main()
