#!/usr/bin/env python3
"""Generate `gamedir/scenes/cornell/CornellBox.gltf` — the canonical Cornell
box, procedural, no external assets: the diffuse-GI testbed (red / green wall
interreflection onto white boxes shows up the moment the engine gets GI).

Five untextured slabs form the room, two rotated white boxes sit inside, and
a `KHR_lights_punctual` point light takes the place of the classic ceiling
area light. Room 5.5 x 5.5 x 5.5 m, the camera side open.

Layout, seen from the start pose (engine Z-up, yaw 0 = glTF -Z): the room
spans x -2.75..2.75, floor at y=0, ceiling at y=5.5, back wall at z=-2.75;
the front (z=+2.75) is open and the camera looks through it. Red wall on
+x (camera right), green wall on -x. glTF is Y-up; the loader's root fix
turns it into engine Z-up, glTF -Z → engine +Y (the yaw-0 view direction).

Run from the showcase folder:  python3 tools/make_cornell_scene.py
"""

import json
import math
import struct
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "gamedir" / "scenes" / "cornell"

FACES = [
    # normal, four corners (counter-clockwise seen from outside)
    ((0, 0, 1), [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]),
    ((0, 0, -1), [(0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5)]),
    ((0, 1, 0), [(-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)]),
    ((0, -1, 0), [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)]),
    ((1, 0, 0), [(0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5)]),
    ((-1, 0, 0), [(-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5)]),
]

# Ceiling point light (the classic light-patch position). Intensity in
# candela; the engine reads glTF candela through a 0.001 heuristic
# (`LIGHT_INTENSITY_SCALE`), so 1000 cd ≈ engine 1.0.
LIGHT_INTENSITY = 1500.0
LIGHT_RANGE = 20.0

VERTEX_STRIDE = 32


def cube_bytes():
    """Interleaved position f32x3, normal f32x3, uv f32x2 + 36 u32 indices."""
    verts, indices = [], []
    for normal, corners in FACES:
        base = len(verts)
        uvs = [(0, 0), (1, 0), (1, 1), (0, 1)]
        for (x, y, z), (u, v) in zip(corners, uvs):
            verts.append(struct.pack("<8f", x, y, z, *normal, u, v))
        indices += [base, base + 1, base + 2, base, base + 2, base + 3]
    return b"".join(verts), struct.pack("<36I", *indices)


class Scene:
    def __init__(self):
        self.bin = bytearray()
        self.views, self.accessors, self.meshes, self.materials, self.nodes = [], [], [], [], []

    def _view(self, data, stride=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        offset = len(self.bin)
        self.bin += data
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if stride is not None:
            # Interleaved vertex attributes: without the stride the accessors
            # would read their neighbours' channels as positions.
            view["byteStride"] = stride
        self.views.append(view)
        return len(self.views) - 1

    def box(self, name, center, size, color, yaw=0.0):
        """One cuboid: centre and full extents in glTF metres, optional yaw
        about up (radians)."""
        vertex_bytes, index_bytes = cube_bytes()
        v_view, i_view = self._view(vertex_bytes, VERTEX_STRIDE), self._view(index_bytes)
        self.accessors += [
            {"bufferView": v_view, "componentType": 5126, "count": 24, "type": "VEC3",
             "min": [-0.5] * 3, "max": [0.5] * 3},  # POSITION (offset 0)
            {"bufferView": v_view, "byteOffset": 12, "componentType": 5126, "count": 24,
             "type": "VEC3"},  # NORMAL
            {"bufferView": v_view, "byteOffset": 24, "componentType": 5126, "count": 24,
             "type": "VEC2"},  # TEXCOORD_0
        ]
        pos, nrm, uv = len(self.accessors) - 3, len(self.accessors) - 2, len(self.accessors) - 1
        self.accessors.append({"bufferView": i_view, "componentType": 5125, "count": 36, "type": "SCALAR"})
        idx = len(self.accessors) - 1
        self.materials.append({
            "name": f"{name} mat",
            "pbrMetallicRoughness": {"baseColorFactor": [*color, 1.0], "metallicFactor": 0.0,
                                     "roughnessFactor": 1.0},
        })
        self.meshes.append({"name": name, "primitives": [{
            "attributes": {"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": uv},
            "indices": idx, "material": len(self.materials) - 1, "mode": 4}]})
        node = {"name": name, "mesh": len(self.meshes) - 1,
                "translation": list(center), "scale": list(size)}
        if yaw:
            half = yaw / 2
            # Quaternion about glTF +Y (up).
            node["rotation"] = [0.0, math.sin(half), 0.0, math.cos(half)]
        self.nodes.append(node)
        return len(self.nodes) - 1

    def write(self):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "CornellBox.bin").write_bytes(self.bin)
        gltf = {
            "asset": {"version": "2.0", "generator": "tools/make_cornell_scene.py"},
            "scene": 0,
            "scenes": [{"name": "cornell", "nodes": list(range(len(self.nodes)))}],
            "nodes": self.nodes, "meshes": self.meshes, "materials": self.materials,
            "accessors": self.accessors, "bufferViews": self.views,
            "extensionsUsed": ["KHR_lights_punctual"],
            "extensions": {"KHR_lights_punctual": {"lights": [
                {"type": "point", "color": [1.0, 1.0, 1.0],
                 "intensity": LIGHT_INTENSITY, "range": LIGHT_RANGE},
            ]}},
            "buffers": [{"uri": "CornellBox.bin", "byteLength": len(self.bin)}],
        }
        (OUT / "CornellBox.gltf").write_text(json.dumps(gltf, separators=(",", ":")))
        return len(self.meshes)


def build():
    """Room 5.5 x 5.5 x 5.5 m in glTF Y-up: x left-right (+x is on the
    camera's right → the red wall), y up, z depth; the front (camera side,
    glTF +Z / engine +Y) is open."""
    s = Scene()
    white = [0.7, 0.7, 0.7]
    green = [0.15, 0.5, 0.15]
    red = [0.5, 0.15, 0.15]
    box_white = [0.75, 0.75, 0.75]

    # Room slabs (thin boxes; interior surface sits on the ±2.75 planes).
    s.box("floor", (0.0, -0.05, 0.0), (5.5, 0.1, 5.5), white)
    s.box("ceiling", (0.0, 5.55, 0.0), (5.5, 0.1, 5.5), white)
    s.box("back wall", (0.0, 2.75, -2.8), (5.5, 5.5, 0.1), white)
    s.box("left wall (green)", (-2.8, 2.75, 0.0), (0.1, 5.5, 5.5), green)
    s.box("right wall (red)", (2.8, 2.75, 0.0), (0.1, 5.5, 5.5), red)

    # The two classic blocks, rotated ~10° about up; tall left of centre,
    # short right. Rotation quaternions are (0, sin/2, 0, cos/2) on glTF +Y.
    s.box("tall box", (-1.1, 1.5, -0.75), (1.5, 3.0, 1.5), box_white, math.radians(10.0))
    s.box("short box", (1.2, 0.75, -0.4), (1.5, 1.5, 1.5), box_white, math.radians(10.0))

    # Ceiling point light — stands in for the classic ceiling area light.
    s.nodes.append({"name": "ceiling light", "translation": [0.0, 5.3, 0.0],
                    "extensions": {"KHR_lights_punctual": {"light": 0}}})
    return s


if __name__ == "__main__":
    count = build().write()
    print(f"wrote {OUT / 'CornellBox.gltf'}: {count} meshes")
