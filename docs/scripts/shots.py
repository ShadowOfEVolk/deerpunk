#!/usr/bin/env python3
"""Engine captures for the manual.

Runs the showcase game headless and assembles the images that pages of the manual
use, so a capture can be re-shot with one command when the renderer or an asset
changes:

    python3 docs/scripts/shots.py               # every target
    python3 docs/scripts/shots.py fox-run-loop  # one target
    python3 docs/scripts/shots.py --gif         # also write a GIF next to each loop

Needs a built engine (`target/debug/deerpunk`, or `$DEERPUNK_BIN`), the showcase
game libraries installed in `examples/showcase/gamedir/dlls/` and the Fox scene
(`python3 examples/showcase/prepare_fox.py`). Pillow assembles the frames.

The engine takes the frames itself. For every target the script writes a cfg file
and replays it with `+exec`; its commands seek the animation, place the camera and
call `shot`, one file per frame. A log hook waits for the scene, and a frame hook
ends the process if the scene never loads.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
GAMEDIR = ROOT / "examples" / "showcase" / "gamedir"
FIGURES = ROOT / "docs" / "guide" / "world" / "figures"

SCENE = "test fox"
# The glTF loader's line once the Fox has its player.
SCENE_READY = "animation player attached"
# Side view of the Fox: the whole body, head to tail, over the four legs.
CAMERA = "cam 1.9 0 0.45 -90 -5"
SETTLE_FRAMES = 40
# Between a seek and its shot: the new pose is in the palette next frame.
PAUSE_FRAMES = 2
# Ends the run when the scene never loads.
WATCHDOG_FRAMES = 6000
# Length of the Fox's Run clip; the ozz importer prints it with the archives.
RUN_SECONDS = 1.158


@dataclass(frozen=True)
class Target:
    """One output image: poses sampled from the Run clip.

    `centre_x`, `centre_y` and `width` place the crop in the capture, as fractions
    of its size; the crop's height follows from `size`, the output size of one
    frame. `fps` turns the frames into a loop; without it they lie side by side in
    one still strip.
    """

    name: str
    frames: int
    fps: float | None
    centre_x: float
    centre_y: float
    width: float
    size: tuple[int, int]

    def times(self) -> list[float]:
        return [index * RUN_SECONDS / self.frames for index in range(self.frames)]

    def crop(self, capture: tuple[int, int]) -> tuple[int, int, int, int]:
        crop_width = round(self.width * capture[0])
        crop_height = round(crop_width * self.size[1] / self.size[0])
        left = round(self.centre_x * capture[0] - crop_width / 2)
        top = round(self.centre_y * capture[1] - crop_height / 2)
        return left, top, left + crop_width, top + crop_height


TARGETS = [
    Target(
        "fox-run-strip", frames=4, fps=None,
        centre_x=0.512, centre_y=0.44, width=0.56, size=(640, 384),
    ),
    Target(
        "fox-run-loop", frames=28, fps=24,
        centre_x=0.512, centre_y=0.44, width=0.56, size=(720, 405),
    ),
]


def capture(target: Target, folder: Path, engine: Path) -> list[Path]:
    """Runs the engine once and returns the captured frames, in order."""
    frames = [folder / f"{index:03}.png" for index in range(target.frames)]
    steps = [
        f"wait {SETTLE_FRAMES}",
        CAMERA,
        "anim pause",
        *(
            f"anim at run {seconds:.4f}; wait {PAUSE_FRAMES}; shot {frame}"
            for seconds, frame in zip(target.times(), frames)
        ),
        "quit",
    ]
    # A hook command is one quoted token, so the body holds no double quotes.
    cfg = folder / "shots.cfg"
    cfg.write_text(
        f'hook log "{SCENE_READY}" "{"; ".join(steps)}" -once\n'
        f'hook after {WATCHDOG_FRAMES} "quit"\n'
        f"{SCENE}\n",
        encoding="utf-8",
    )
    command = [
        str(engine), "--headless", f"+exec {cfg}",
        "--gamedir", str(GAMEDIR),
        "--cllib", str(GAMEDIR / "dlls" / "client" / "client_amd64.dylib"),
        "--svlib", str(GAMEDIR / "dlls" / "server" / "showcase_amd64.dylib"),
    ]
    log = folder / "engine.log"
    with log.open("wb") as stream:
        code = subprocess.run(
            command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
        ).returncode
    missing = [frame for frame in frames if not frame.is_file()]
    if code != 0 or missing:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        raise SystemExit(
            f"{target.name}: the engine exited with {code} and left "
            f"{len(missing)} of {len(frames)} frames uncaught.\n" + "\n".join(tail)
        )
    return frames


def tiles_of(
    frames: list[Path], box: tuple[int, int, int, int], size: tuple[int, int]
) -> list[Image.Image]:
    """Every frame cut to `box` and scaled to `size`."""
    return [
        Image.open(frame).convert("RGB").crop(box).resize(size, Image.LANCZOS)
        for frame in frames
    ]


def write_strip(frames: list[Path], target: Target) -> list[Path]:
    with Image.open(frames[0]) as first:
        box = target.crop(first.size)
    tiles = tiles_of(frames, box, target.size)
    strip = Image.new("RGB", (target.size[0] * len(tiles), target.size[1]))
    for index, tile in enumerate(tiles):
        strip.paste(tile, (index * target.size[0], 0))
    out = FIGURES / f"{target.name}.webp"
    strip.save(out, quality=82, method=6)
    return [out]


def write_loop(frames: list[Path], target: Target, gif: bool) -> list[Path]:
    with Image.open(frames[0]) as first:
        box = target.crop(first.size)
    tiles = tiles_of(frames, box, target.size)
    duration = round(1000 / (target.fps or 24))
    out = FIGURES / f"{target.name}.webp"
    tiles[0].save(
        out, save_all=True, append_images=tiles[1:], duration=duration, loop=0,
        quality=78, method=6,
    )
    written = [out]
    if gif:
        out = FIGURES / f"{target.name}.gif"
        tiles[0].save(
            out, save_all=True, append_images=tiles[1:], duration=duration, loop=0,
            optimize=True,
        )
        written.append(out)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Shoot the engine captures the manual uses.")
    parser.add_argument("target", nargs="*", help="targets to shoot; default: every one")
    parser.add_argument("--gif", action="store_true", help="also write a GIF next to each loop")
    args = parser.parse_args()

    names = sorted(target.name for target in TARGETS)
    unknown = [name for name in args.target if name not in names]
    if unknown:
        parser.error(f"unknown targets {unknown}; known: {', '.join(names)}")
    engine = Path(os.environ.get("DEERPUNK_BIN") or ROOT / "target" / "debug" / "deerpunk")
    if not engine.is_file():
        parser.error(f"no engine at {engine}")
    if not (GAMEDIR / "scenes" / "fox" / "Fox.gltf").is_file():
        raise SystemExit(f"no Fox scene in {GAMEDIR}: run examples/showcase/prepare_fox.py first")
    FIGURES.mkdir(parents=True, exist_ok=True)

    for target in TARGETS:
        if args.target and target.name not in args.target:
            continue
        with tempfile.TemporaryDirectory(prefix="deerpunk-shots-") as tmp:
            frames = capture(target, Path(tmp), engine)
            written = (
                write_loop(frames, target, args.gif)
                if target.fps is not None
                else write_strip(frames, target)
            )
        for out in written:
            print(f"{out.relative_to(ROOT)}  {out.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
