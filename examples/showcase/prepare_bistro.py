#!/usr/bin/env python3
"""Prepare the Amazon Bistro (exterior) renderer test scene for `examples/showcase`.

Downloads qian-o's glTF conversion of Bistro (CC-BY 4.0, Amazon Lumberyard / NVIDIA ORCA),
re-encodes the Basis-compressed KTX2 textures into GPU-ready ASTC 4×4 (macOS) / BC7
(otherwise) KTX2 with full mip chains, and rewrites the glTF into a plain,
spec-conformant file that `deerpunk-engine-gltf` can load without special cases.

    python3 examples/showcase/prepare_bistro.py            # everything, idempotent
    python3 examples/showcase/prepare_bistro.py --no-fetch # textures already in place

Output (all git-ignored): examples/showcase/gamedir/scenes/bistro/
    BistroExterior.gltf   patched, standard glTF 2.0 (image URIs stay .png)
    BistroExterior.bin    geometry (unchanged)
    Textures/*.png        RGBA8 fallback, long edge at most --max-size
    Textures/*.ktx2       GPU blocks next to each PNG; the glTF loader picks
                          them up via GltfLoadOptions::prefer_ktx2 (sibling
                          convention: <name>.png -> <name>.ktx2)
    LICENSE.txt           upstream license / attribution

Texture encoding (reproducible; run with --ktx on machines without the pkg):
  macOS (Metal / Apple GPUs) — ASTC 4×4:
      toktx --t2 --genmipmap --encode astc --astc_blk_d 4x4 --astc_quality fast \
          --assign_oetf srgb|linear out.ktx2 in.png
  Windows / Linux desktop GPUs — BC7 (via Basis UASTC + transcode, two steps):
      toktx --t2 --genmipmap --encode uastc --assign_oetf srgb|linear tmp.ktx2 in.png
      ktx transcode --target bc7 tmp.ktx2 out.ktx2
  `*_BaseColor` textures get `--assign_oetf srgb` (sRGB); everything else
  (normals, packed metallic-roughness) stays linear. The BC7 branch is written
  from the KTX-Software docs and was only machine-verified for the transcode
  step itself, not on a Windows host.

What the source file looks like and why it is rewritten:
  * every image is `.ktx2` with `KHR_texture_basisu` (Basis LZ, 2048^2 mostly);
  * the packed metallic-roughness texture (G = roughness, B = metallic; the red
    channel is zero everywhere and is not an occlusion map) sits in the wrong
    slot, `KHR_materials_specular.specularTexture`; no material has a
    metallicRoughness or occlusion texture, and `roughnessFactor` is a constant 0.553
    that would darken the roughness channel once the texture is used;
  * the root node (`BistroExterior`) already carries the unit scale (0.016) and
    the Y-up fix, so the file loads with the glTF loader's defaults.

Tools: `ktx` + `toktx` from KTX-Software (https://github.com/KhronosGroup/KTX-Software,
Apache-2.0) release package, unpacked into examples/showcase/.tools/ without installing
anything, and Pillow for the resize. macOS arm64 / x86_64 only (the pkg layout); on
other systems install the tools and pass their directory with --ktx.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import shutil
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

try:
    from PIL import Image
except ImportError:  # pragma: no cover - environment problem, not a code path
    sys.exit("prepare_bistro.py needs Pillow (python3 -m pip install Pillow)")

EXAMPLE_DIR = Path(__file__).resolve().parent
SCENE_DIR = EXAMPLE_DIR / "gamedir" / "scenes" / "bistro"
TOOLS_DIR = EXAMPLE_DIR / ".tools"

# Pinned so the scene cannot change under the renderer tests.
SOURCE_COMMIT = "816a1d6533c55787b3fabc9b75660c0d0c57ebc6"
SOURCE_RAW = f"https://raw.githubusercontent.com/qian-o/GLTF-Assets/{SOURCE_COMMIT}/Bistro"
# The .bin is a Git LFS pointer in the repo; this serves the real bytes.
SOURCE_LFS = "https://media.githubusercontent.com/media/qian-o/GLTF-Assets/main/Bistro"
KTX_VERSION = "4.4.2"
KTX_PKG_URL = f"https://github.com/KhronosGroup/KTX-Software/releases/download/v{KTX_VERSION}/KTX-Software-{KTX_VERSION}-Darwin-{{arch}}.pkg"

# vkFormats this pipeline produces (the engine's KTX2 reader accepts these
# and nothing else). ASTC 4x4 UNORM/SRGB = 157/158, BC7 UNORM/SRGB = 145/146.
OUR_TARGET_FORMATS = (145, 146, 157, 158)

# Encoder flags, kept in one place so the result is reproducible (see module
# docstring for the full commands).
GENMIPMAP_FLAGS = ["--t2", "--genmipmap"]
# `fast` (quality 10): `medium` costs minutes per 1024² texture on
# photographic content; `fast` keeps the full-scene encode to minutes.
ASTC_FLAGS = ["--encode", "astc", "--astc_blk_d", "4x4", "--astc_quality", "fast"]
UASTC_FLAGS = ["--encode", "uastc"]


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as src, open(tmp, "wb") as out:
        shutil.copyfileobj(src, out)
    tmp.replace(dest)


def download() -> None:
    for name in FILES:
        url = f"{SOURCE_RAW}/{name}" if name.endswith((".gltf", ".txt")) else f"{SOURCE_LFS}/{name}"
        fetch(url, SCENE_DIR / name)
        print(f"  {name}: {os.path.getsize(SCENE_DIR / name)} bytes")
    with open(SCENE_DIR / "BistroExterior.gltf", encoding="utf-8") as f:
        images = [image["uri"] for image in json.load(f)["images"]]
    with futures.ThreadPoolExecutor(max_workers=12) as pool:
        for done, _ in enumerate(pool.map(lambda uri: fetch(f"{SOURCE_RAW}/{uri}", SCENE_DIR / uri), images), 1):
            if done % 100 == 0 or done == len(images):
                print(f"  textures: {done}/{len(images)}")


def find_ktx(path: str | None) -> tuple[dict[str, Path], dict[str, str]]:
    """Locate the KTX-Software tools (`ktx`, `toktx`) and their library env."""
    def env_for(binary_dir: Path) -> dict[str, str]:
        return {**os.environ, "DYLD_LIBRARY_PATH": str(binary_dir)}

    if path:
        given = Path(path)
        if given.is_dir():
            binary_dir = given
        else:
            binary_dir = given.parent
        tools = {name: binary_dir / name for name in ("ktx", "toktx")}
        missing = [name for name, tool in tools.items() if not tool.exists()]
        if missing:
            sys.exit(f"--ktx directory is missing tools: {', '.join(missing)} (looked in {binary_dir})")
        return tools, env_for(binary_dir)
    machine = os.uname().machine
    arch = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x86_64"}.get(machine)
    if arch is None:
        sys.exit(f"no KTX-Software pkg for {machine}: install the tools and pass --ktx <dir>")
    unpacked = TOOLS_DIR / "ktx"
    binary_dir = unpacked / f"KTX-Software-{KTX_VERSION}-Darwin-{arch}-tools.pkg" / "Payload" / "usr" / "local" / "bin"
    if not (binary_dir / "ktx").exists():
        TOOLS_DIR.mkdir(parents=True, exist_ok=True)
        pkg = TOOLS_DIR / "ktx.pkg"
        print(f"  fetching KTX-Software {KTX_VERSION} ({arch})")
        fetch(KTX_PKG_URL.format(arch=arch), pkg)
        shutil.rmtree(unpacked, ignore_errors=True)
        subprocess.run(["pkgutil", "--expand-full", str(pkg), str(unpacked)], check=True)
        # The tools link `@rpath/libktx.4.dylib`, shipped in the library package.
        lib_dir = unpacked / f"KTX-Software-{KTX_VERSION}-Darwin-{arch}-library.pkg" / "Payload" / "usr" / "local" / "lib"
        for lib in lib_dir.glob("libktx*.dylib"):
            shutil.copy2(lib, binary_dir)
    tools = {name: binary_dir / name for name in ("ktx", "toktx")}
    missing = [name for name, tool in tools.items() if not tool.exists()]
    if missing:
        sys.exit(f"KTX-Software pkg is missing tools: {', '.join(missing)}")
    return tools, env_for(binary_dir)


def ktx2_complete(path: Path) -> bool:
    """Whether a KTX2 file's payload is fully present: every level index
    entry fits in the file (level 0's data sits at the tail, so a run
    killed mid-write truncates there)."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            header = f.read(72)
            if len(header) < 72 or header[:12] != b"\xabKTX 20\xbb\r\n\x1a\n":
                return False
            levels = struct.unpack_from("<I", header, 40)[0]
            width, height = struct.unpack_from("<II", header, 20)
            if levels == 0 or width == 0 or height == 0:
                return False
            # The level index follows the 80-byte header (the spec's sgd
            # offset/length are UInt64).
            f.seek(80)
            index = f.read(24 * levels)
    except OSError:
        return False
    if len(index) < 24 * levels:
        return False
    # Level 0's data sits at the file end, so every entry must fit.
    for i in range(levels):
        offset, length = struct.unpack_from("<QQ", index, 24 * i)
        if offset + length > size:
            return False
    return True


def read_vk_format(path: Path) -> int | None:
    """vkFormat of a KTX2 file (u32 at byte 12), `None` when unreadable."""
    try:
        with open(path, "rb") as f:
            header = f.read(16)
    except OSError:
        return None
    if len(header) < 16 or header[:12] != b"\xabKTX 20\xbb\r\n\x1a\n":
        return None
    return struct.unpack_from("<I", header, 12)[0]


def encode_ktx2(tools: dict[str, Path], env: dict[str, str], png: Path, out: Path, srgb: bool) -> None:
    """Encode one PNG into a GPU-ready KTX2 with a full mip chain.

    ASTC 4×4 on macOS (Metal), BC7 elsewhere (UASTC + transcode; untested on
    a Windows host — see the module docstring).
    """
    oetf = ["--assign_oetf", "srgb" if srgb else "linear"]
    if sys.platform == "darwin":
        subprocess.run(
            [str(tools["toktx"]), *GENMIPMAP_FLAGS, *ASTC_FLAGS, *oetf, str(out), str(png)],
            env=env, check=True, capture_output=True,
        )
        return
    # Desktop GPUs: BC7. toktx cannot emit BC7 directly, so encode UASTC
    # first and transcode (both steps are CPU-side).
    tmp = out.with_suffix(".ktx2.uastc.tmp")
    try:
        subprocess.run(
            [str(tools["toktx"]), *GENMIPMAP_FLAGS, *UASTC_FLAGS, *oetf, str(tmp), str(png)],
            env=env, check=True, capture_output=True,
        )
        subprocess.run(
            [str(tools["ktx"]), "transcode", "--target", "bc7", str(tmp), str(out)],
            env=env, check=True, capture_output=True,
        )
    finally:
        tmp.unlink(missing_ok=True)


def convert_one(job: tuple) -> tuple[str, str]:
    tools, env, png, ktx, basis, max_size, srgb, label = job
    try:
        return _convert_one(tools, env, png, ktx, basis, max_size, srgb), ""
    except (subprocess.CalledProcessError, OSError) as error:
        return "failed", f"{label}: {error}"


def _convert_one(tools: dict[str, Path], env: dict[str, str], png: Path, ktx: Path, basis: Path | None, max_size: int, srgb: bool) -> str:
    # Pass 1 only: extract a freshly downloaded Basis source into the PNG.
    # Our own encodings (vkFormat ASTC/BC7) are never extraction sources.
    if (
        basis is not None
        and read_vk_format(basis) not in OUR_TARGET_FORMATS
        and (not png.exists() or png.stat().st_mtime < basis.stat().st_mtime)
    ):
        tmp_png = png.with_suffix(".png.extract.tmp")
        try:
            subprocess.run([str(tools["ktx"]), "extract", str(basis), str(tmp_png)], env=env, check=True, capture_output=True)
        except subprocess.CalledProcessError:
            # Not a valid Basis file (e.g. an intermediate a killed run left
            # half-written). The PNG pass re-encodes from the PNG; without a
            # PNG there is nothing to recover from, so drop the file loudly.
            print(f"  WARNING {basis.name}: not a Basis/KTX2 source, removing")
            basis.unlink(missing_ok=True)
            return "kept"
        try:
            with Image.open(tmp_png) as image:
                image = image.convert("RGBA")
                if max(image.size) > max_size:
                    ratio = max_size / max(image.size)
                    # Whole 4×4 blocks: the engine's GPU copies address
                    # compressed textures in whole blocks only.
                    nw = max(4, round(image.width * ratio) // 4 * 4)
                    nh = max(4, round(image.height * ratio) // 4 * 4)
                    image = image.resize((nw, nh), Image.LANCZOS)
                image.save(png, optimize=False, compress_level=1)
        finally:
            tmp_png.unlink(missing_ok=True)
    if not png.exists():
        return "kept"  # nothing to encode from
    with Image.open(png) as image:
        aligned = image.width % 4 == 0 and image.height % 4 == 0
    if not aligned:
        # Blocks cover whole 4×4 texels, and toktx writes a 1-pixel-high
        # image as 1D (pixelHeight 0), which the engine rejects. Without a
        # sibling the engine decodes the PNG instead.
        ktx.unlink(missing_ok=True)
        return "skipped"
    # Encode when the sibling is missing, is not our GPU encoding (a Basis
    # file waiting to be overwritten), is truncated, or is older than the
    # PNG.
    needs_encode = (
        not ktx.exists()
        or read_vk_format(ktx) not in OUR_TARGET_FORMATS
        or not ktx2_complete(ktx)
        or ktx.stat().st_mtime < png.stat().st_mtime
    )
    if not needs_encode:
        return "kept"
    encode_ktx2(tools, env, png, ktx, srgb)
    return "encoded"


def convert(tools: dict[str, Path], env: dict[str, str], max_size: int) -> None:
    textures = SCENE_DIR / "Textures"
    # Two sequential passes: a Basis download is extracted and re-encoded in
    # place before any PNG-driven encode touches the same file again.
    passes: list[list[tuple]] = [[], []]
    # Pass 1: freshly downloaded Basis sources → extract PNG + overwrite the
    # Basis file in place with our GPU-ready encoding.
    for basis in sorted(textures.glob("*.ktx2")):
        if read_vk_format(basis) in OUR_TARGET_FORMATS:
            continue  # already ours; the PNG pass owns it
        srgb = basis.stem.endswith("_BaseColor")
        passes[0].append((tools, env, basis.with_suffix(".png"), basis, basis, max_size, srgb, basis.name))
    # Pass 2: PNGs whose sibling encoding is missing, stale or not ours (a
    # previous run may have deleted the Basis sources; the PNG is then the
    # source of truth).
    for png in sorted(textures.glob("*.png")):
        srgb = png.stem.endswith("_BaseColor")
        passes[1].append((tools, env, png, png.with_suffix(".ktx2"), None, max_size, srgb, png.name))

    counts = {"kept": 0, "encoded": 0, "skipped": 0, "failed": 0}
    failures = []
    done = 0
    total = sum(len(chunk) for chunk in passes)
    for chunk in passes:
        with futures.ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
            for result, message in pool.map(convert_one, chunk):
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
    path = SCENE_DIR / "BistroExterior.gltf"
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
        # The source has no occlusion maps and the packed texture's red channel
        # is zero everywhere (only G = roughness, B = metallic are meaningful):
        # an occlusion left on it would shade everything black.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-fetch", action="store_true", help="skip the download (raw files already in place)")
    parser.add_argument("--max-size", type=int, default=1024, help="longest texture edge after unpacking (default 1024)")
    parser.add_argument("--ktx", help="directory containing the `ktx` and `toktx` executables (default: unpack the KTX-Software pkg into .tools/)")
    args = parser.parse_args()

    if not args.no_fetch:
        print("downloading Bistro exterior")
        download()
    print("preparing textures (extract, resize, GPU-encode)")
    tools, env = find_ktx(args.ktx)
    convert(tools, env, args.max_size)
    print("rewriting glTF")
    patch_gltf()


if __name__ == "__main__":
    main()

