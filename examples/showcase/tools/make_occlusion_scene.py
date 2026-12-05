#!/usr/bin/env python3
"""Generate `gamedir/scenes/occlusion/Occlusion.gltf` — a tiny textured-free
scene for checking occlusion culling by eye and by counters.

Every object is its own node (its own scene slot, so `r_speeds` counts it),
a unit cube scaled by the node. Boxes come in distinct colours, so a wrongly
culled object shows as a missing colour. With `r_occlusion 0` and `1` the
picture must be identical; `hiz-occluded` must drop the boxes that sit
entirely behind walls.

Layout, seen from the start pose `cam 0 -9 1.7 0 0` (engine Z-up, yaw 0 =
glTF -Z). glTF axes here: +Y up, the camera at (0, 1.7, 9) looking down -Z.

  pillars  (x -11)  a row of pillars narrower than their gaps; small cubes
                    behind the gaps, a back wall behind those
  hidden   (x -3.5)  a solid wall with a 5x3 grid of cubes behind it and the
                    same grid in front
  window   (x +3.5)  a wall with a window opening; a red cube inside the room
                    is visible only through it, three more are fully hidden
  big box  (x +11)   a large box; small cubes tucked just inside and just
                    outside its silhouette edges
  poles    (x -7.5, 0, +7.5)  thin poles right in front of medium cubes

Run from the showcase folder:  python3 tools/make_occlusion_scene.py
"""

import colorsys
import json
import math
import struct
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "gamedir" / "scenes" / "occlusion"
VERTS_PER_CUBE = 24  # six faces x four corners; the index list has 36
FACES = [
    # normal, four corners (counter-clockwise seen from outside)
    ((0, 0, 1), [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]),
    ((0, 0, -1), [(0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5)]),
    ((0, 1, 0), [(-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)]),
    ((0, -1, 0), [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)]),
    ((1, 0, 0), [(0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5)]),
    ((-1, 0, 0), [(-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5)]),
]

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
        self.tint = 0

    def unique_color(self):
        """Next well-separated colour (golden-angle hue walk)."""
        r, g, b = colorsys.hls_to_rgb((self.tint * 137.508) % 360 / 360, 0.5, 0.8)
        self.tint += 1
        return [round(r, 3), round(g, 3), round(b, 3)]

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

    def box(self, name, center, size, color=None):
        """One cuboid: centre and full extents in glTF metres."""
        if color is None:
            color = self.unique_color()
        vertex_bytes, index_bytes = cube_bytes()
        v_view, i_view = self._view(vertex_bytes, VERTEX_STRIDE), self._view(index_bytes)
        self.accessors += [
            {"bufferView": v_view, "componentType": 5126, "count": VERTS_PER_CUBE, "type": "VEC3",
             "min": [-0.5] * 3, "max": [0.5] * 3},  # POSITION (offset 0)
            {"bufferView": v_view, "byteOffset": 12, "componentType": 5126, "count": VERTS_PER_CUBE,
             "type": "VEC3"},  # NORMAL
            {"bufferView": v_view, "byteOffset": 24, "componentType": 5126, "count": VERTS_PER_CUBE,
             "type": "VEC2"},  # TEXCOORD_0
        ]
        pos, nrm, uv = len(self.accessors) - 3, len(self.accessors) - 2, len(self.accessors) - 1
        self.accessors.append({"bufferView": i_view, "componentType": 5125, "count": 36, "type": "SCALAR"})
        idx = len(self.accessors) - 1
        self.materials.append({
            "name": f"{name} mat",
            "pbrMetallicRoughness": {"baseColorFactor": [*color, 1.0], "metallicFactor": 0.0,
                                     "roughnessFactor": 0.8},
        })
        self.meshes.append({"name": name, "primitives": [{
            "attributes": {"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": uv},
            "indices": idx, "material": len(self.materials) - 1, "mode": 4}]})
        self.nodes.append({"name": name, "mesh": len(self.meshes) - 1,
                           "translation": list(center), "scale": list(size)})

    def write(self):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "Occlusion.bin").write_bytes(self.bin)
        gltf = {
            "asset": {"version": "2.0", "generator": "tools/make_occlusion_scene.py"},
            "scene": 0,
            "scenes": [{"name": "occlusion", "nodes": list(range(len(self.nodes)))}],
            "nodes": self.nodes, "meshes": self.meshes, "materials": self.materials,
            "accessors": self.accessors, "bufferViews": self.views,
            "buffers": [{"uri": "Occlusion.bin", "byteLength": len(self.bin)}],
        }
        (OUT / "Occlusion.gltf").write_text(json.dumps(gltf, separators=(",", ":")))
        return len(self.nodes)


def build():
    s = Scene()
    grey = [0.35, 0.35, 0.37]
    slate = [0.25, 0.27, 0.32]
    s.box("ground", (0, -0.05, -4), (60, 0.1, 60), grey)

    # Pillars: gaps of 0.3 between 0.5-wide pillars, cubes of 0.25 behind the gaps.
    px = -11
    for i in range(7):
        s.box(f"pillar {i}", (px + (i - 3) * 0.8, 2.0, -2.0), (0.5, 4.0, 0.5),
              slate if i % 2 else [0.32, 0.3, 0.27])
    s.box("pillar back wall", (px, 2.0, -3.8), (8.0, 4.0, 0.3), [0.18, 0.2, 0.24])
    for gap in range(6):
        for row, y in enumerate((0.6, 1.6, 2.6)):
            s.box(f"gap cube {gap}.{row}", (px + (gap - 2.5) * 0.8, y, -3.0), (0.25, 0.25, 0.25))

    # Solid wall: a grid of cubes behind it, the same grid in front.
    wx = -3.5
    s.box("grid wall", (wx, 1.5, -3.0), (5.0, 3.0, 0.3), [0.2, 0.3, 0.5])
    for row in range(3):
        for col in range(5):
            x, y = wx + (col - 2) * 0.9, 0.45 + row * 0.9
            s.box(f"hidden cube {row}.{col}", (x, y, -4.2), (0.5, 0.5, 0.5))
            s.box(f"front cube {row}.{col}", (x, y, -1.9), (0.5, 0.5, 0.5))

    # Room with a window: the red cube is visible only through the opening.
    rx = 3.5
    wall = [0.55, 0.55, 0.58]
    s.box("window wall left", (rx - 1.55, 1.5, -3.0), (1.9, 3.0, 0.3), wall)
    s.box("window wall right", (rx + 1.55, 1.5, -3.0), (1.9, 3.0, 0.3), wall)
    s.box("window wall bottom", (rx, 0.55, -3.0), (1.2, 1.1, 0.3), wall)
    s.box("window wall top", (rx, 2.75, -3.0), (1.2, 0.5, 0.3), wall)
    s.box("room back", (rx, 1.5, -5.6), (5.0, 3.0, 0.2), wall)
    s.box("room left", (rx - 2.5, 1.5, -4.3), (0.2, 3.0, 2.6), wall)
    s.box("room right", (rx + 2.5, 1.5, -4.3), (0.2, 3.0, 2.6), wall)
    s.box("room roof", (rx, 3.1, -4.3), (5.0, 0.2, 2.6), wall)
    s.box("cube in window", (rx, 1.6, -4.4), (0.6, 0.6, 0.6), [0.9, 0.1, 0.1])
    s.box("room cube low left", (rx - 1.7, 0.4, -4.6), (0.6, 0.6, 0.6), [0.95, 0.85, 0.1])
    s.box("room cube low right", (rx + 1.7, 0.4, -4.6), (0.6, 0.6, 0.6), [0.1, 0.9, 0.9])
    s.box("room cube high left", (rx - 1.7, 2.6, -4.6), (0.6, 0.6, 0.6), [0.9, 0.1, 0.9])

    # Big box: cubes tucked just inside (hidden) and just outside (visible) its
    # silhouette seen from the camera at (0, 1.7, 9); the box spans z -7..-1.
    bx = 11.0
    s.box("big box", (bx, 2.25, -4.0), (6.0, 4.5, 6.0), [0.2, 0.6, 0.25])
    for i, dx in enumerate((-4.6, -4.3, -3.6, 3.6, 4.3, 4.6)):
        s.box(f"edge cube side {i}", (bx + dx, 2.2, -6.5), (0.4, 0.4, 0.4))
    for i, dy in enumerate((2.65, 2.95, 3.7)):
        s.box(f"edge cube top {i}", (bx, 2.25 + dy, -6.5), (0.4, 0.4, 0.4))

    # Thin poles right in front of medium cubes: pole pixels inside the cubes' rects.
    for i, x in enumerate((-7.5, 0.0, 7.5)):
        s.box(f"pole {i}", (x, 1.5, -1.5), (0.08, 3.0, 0.08), [0.1, 0.1, 0.1])
        s.box(f"pole cube {i}", (x, 1.0, -3.0), (0.7, 0.7, 0.7))
    return s


if __name__ == "__main__":
    count = build().write()
    print(f"wrote {OUT / 'Occlusion.gltf'}: {count} boxes")
