"""Procedural PNG textures for the bag library.

Every texture is made with numpy and pillow from a fixed seed, so the library
needs no downloads. Most textures are close to white and get their color from
the material rgba, because MuJoCo multiplies the texture color by the material
color. The cardboard, tape and label textures carry their own colors. Files
are written once to TEX_DIR and reused.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from holdfast.paths import BAG_ASSETS

TEX_DIR = BAG_ASSETS / "textures"  # generated on first use (renders only)

# Recipe version, part of every file name, so a changed recipe writes new files.
TEX_VERSION = 4


def _value_noise(rng: np.random.Generator, size: int, cells: int) -> np.ndarray:
    """Smooth tileable value noise in [0, 1] on a size x size grid."""
    grid = rng.random((cells, cells))
    t = np.arange(size) * cells / size
    i0 = np.floor(t).astype(int)
    f = t - i0
    f = f * f * (3.0 - 2.0 * f)
    i1 = (i0 + 1) % cells
    a = grid[i0][:, i0]
    b = grid[i0][:, i1]
    c = grid[i1][:, i0]
    d = grid[i1][:, i1]
    fx = f[None, :]
    fy = f[:, None]
    top = a * (1 - fx) + b * fx
    bot = c * (1 - fx) + d * fx
    return top * (1 - fy) + bot * fy


def _fractal_noise(rng: np.random.Generator, size: int, base_cells: int = 4, octaves: int = 5) -> np.ndarray:
    """Sum of value-noise octaves (cells doubling, amplitude halving), normalized to [0, 1]."""
    out = np.zeros((size, size))
    amp, total = 1.0, 0.0
    cells = base_cells
    for _ in range(octaves):
        if cells > size:
            break
        out += amp * _value_noise(rng, size, cells)
        total += amp
        amp *= 0.5
        cells *= 2
    return out / total


def _save(arr: np.ndarray, name: str) -> Path:
    """Write an image array as <name>_v<TEX_VERSION>.png unless the file exists, and return the path."""
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    path = TEX_DIR / f"{name}_v{TEX_VERSION}.png"
    if not path.exists():
        img = np.clip(arr, 0, 255).astype(np.uint8)
        Image.fromarray(img).save(path)
    return path


def plastic_texture(size: int = 512) -> Path:
    """Fine pebble finish of a polycarbonate or ABS shell, near white."""
    rng = np.random.default_rng(11)
    pebble = _fractal_noise(rng, size, base_cells=64, octaves=3)
    mottle = _fractal_noise(rng, size, base_cells=4, octaves=4)
    v = 236 + 10 * (pebble - 0.5) + 10 * (mottle - 0.5)
    arr = np.repeat(v[:, :, None], 3, axis=2)
    return _save(arr, "plastic_pebble")


def fabric_texture(size: int = 512, threads: int = 64) -> Path:
    """Ballistic nylon style basket weave, near white with heather noise."""
    rng = np.random.default_rng(23)
    y, x = np.mgrid[0:size, 0:size]
    period = size / threads
    u = (x % period) / period
    w = (y % period) / period
    cx = (x // period).astype(int)
    cy = (y // period).astype(int)
    over = ((cx // 2 + cy // 2) % 2) == 0
    warp = 0.5 + 0.5 * np.cos(2 * np.pi * (w - 0.5)) * 0.0 + 0.5 * np.sin(np.pi * u)
    weft = 0.5 + 0.5 * np.sin(np.pi * w)
    shade = np.where(over, warp, weft)
    heather = _fractal_noise(rng, size, base_cells=32, octaves=3)
    slub = _value_noise(rng, size, 8)
    v = 196 + 42 * shade + 18 * (heather - 0.5) + 10 * (slub - 0.5)
    arr = np.repeat(v[:, :, None], 3, axis=2)
    return _save(arr, "fabric_weave")


def ripstop_texture(size: int = 512, cells: int = 16) -> Path:
    """Ripstop grid used on duffels and golf covers, near white."""
    rng = np.random.default_rng(31)
    y, x = np.mgrid[0:size, 0:size]
    period = size / cells
    gx = np.abs(((x % period) / period) - 0.5)
    gy = np.abs(((y % period) / period) - 0.5)
    line = np.maximum(np.exp(-(((0.5 - gx) * period / 1.4) ** 2)), np.exp(-(((0.5 - gy) * period / 1.4) ** 2)))
    fine = _fractal_noise(rng, size, base_cells=128, octaves=2)
    mottle = _fractal_noise(rng, size, base_cells=4, octaves=4)
    v = 228 - 22 * line + 14 * (fine - 0.5) + 12 * (mottle - 0.5)
    arr = np.repeat(v[:, :, None], 3, axis=2)
    return _save(arr, "fabric_ripstop")


def cardboard_texture(size: int = 512) -> Path:
    """Kraft cardboard with fibers, mottling and faint flute lines (own color)."""
    rng = np.random.default_rng(41)
    base = np.array([176.0, 132.0, 86.0])
    mottle = _fractal_noise(rng, size, base_cells=4, octaves=5)
    fibers = rng.random((size, size))
    # stretch the fiber noise along x to get short streaks
    kernel = np.ones(9) / 9.0
    streak = np.apply_along_axis(
        lambda r: np.convolve(np.concatenate([r[-8:], r, r[:8]]), kernel, "same")[8:-8], 1, fibers
    )
    y = np.arange(size)[:, None]
    flutes = 0.5 + 0.5 * np.sin(2 * np.pi * y / (size / 48.0))
    v = 1.0 + 0.10 * (mottle - 0.5) + 0.10 * (streak - 0.5) + 0.025 * (flutes - 0.5)
    arr = base[None, None, :] * v[:, :, None]
    specks = rng.random((size, size)) > 0.9985
    arr[specks] *= 0.55
    return _save(arr, "cardboard")


def tape_texture(size: int = 256) -> Path:
    """Brown packing tape: tan with long streaks and darker edges (own color)."""
    rng = np.random.default_rng(53)
    base = np.array([196.0, 160.0, 104.0])
    streak = rng.random(size)
    streak = np.convolve(np.concatenate([streak[-4:], streak, streak[:4]]), np.ones(5) / 5, "same")[4:-4]
    v = 1.0 + 0.06 * (streak[None, :] - 0.5) + 0.04 * (_fractal_noise(rng, size, 8, 3) - 0.5)
    arr = base[None, None, :] * v[:, :, None]
    return _save(arr, "tape")


def label_texture(code: str = "HFT", seed: int = 7) -> Path:
    """Airline style bag tag: white strip, big airport code and barcodes."""
    rng = np.random.default_rng(seed)
    w, h = 1024, 256
    img = Image.new("RGB", (w, h), (246, 246, 240))
    draw = ImageDraw.Draw(img)
    # barcode blocks on both ends
    for x0 in (30, w - 250):
        x = x0
        while x < x0 + 220:
            bw = int(rng.integers(2, 7))
            if rng.random() > 0.45:
                draw.rectangle([x, 40, x + bw, 200], fill=(20, 20, 20))
            x += bw
    # thick block letters for the airport code, drawn with rectangles
    _block_text(draw, code, (300, 62), 2.6, (25, 25, 25))
    draw.rectangle([290, 205, 720, 222], fill=(60, 60, 60))
    draw.rectangle([0, 0, w - 1, 14], fill=(200, 40, 40))
    draw.rectangle([0, h - 15, w - 1, h - 1], fill=(200, 40, 40))
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    path = TEX_DIR / f"label_{code}_v{TEX_VERSION}.png"
    if not path.exists():
        img.save(path)
    return path


def sticker_texture(seed: int = 3) -> Path:
    """Shipping label for cartons: white sheet with text lines and a barcode."""
    rng = np.random.default_rng(seed)
    w, h = 512, 384
    img = Image.new("RGB", (w, h), (245, 245, 238))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, w - 9, h - 9], outline=(30, 30, 30), width=4)
    for i in range(6):
        y = 30 + i * 28
        ln = int(rng.integers(150, 420))
        draw.rectangle([30, y, 30 + ln, y + 12], fill=(40, 40, 40))
    x = 40
    while x < w - 40:
        bw = int(rng.integers(2, 8))
        if rng.random() > 0.45:
            draw.rectangle([x, 220, x + bw, 340], fill=(15, 15, 15))
        x += bw
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    path = TEX_DIR / f"sticker_{seed}_v{TEX_VERSION}.png"
    if not path.exists():
        img.save(path)
    return path


def floor_texture(size: int = 1024) -> Path:
    """Gray painted concrete for the render floor."""
    rng = np.random.default_rng(61)
    mottle = _fractal_noise(rng, size, base_cells=4, octaves=6)
    fine = _fractal_noise(rng, size, base_cells=128, octaves=3)
    v = 128 + 26 * (mottle - 0.5) + 12 * (fine - 0.5)
    arr = np.stack([v, v * 1.0, v * 1.02], axis=2)
    return _save(arr, "floor_concrete")


# Block font for the tag code: rows of on (1) and off (0) cells per letter.
_FONT = {
    "A": ["0110", "1001", "1111", "1001", "1001"],
    "B": ["1110", "1001", "1110", "1001", "1110"],
    "C": ["0111", "1000", "1000", "1000", "0111"],
    "D": ["1110", "1001", "1001", "1001", "1110"],
    "E": ["1111", "1000", "1110", "1000", "1111"],
    "F": ["1111", "1000", "1110", "1000", "1000"],
    "G": ["0111", "1000", "1011", "1001", "0111"],
    "H": ["1001", "1001", "1111", "1001", "1001"],
    "I": ["111", "010", "010", "010", "111"],
    "J": ["0011", "0001", "0001", "1001", "0110"],
    "K": ["1001", "1010", "1100", "1010", "1001"],
    "L": ["1000", "1000", "1000", "1000", "1111"],
    "M": ["10001", "11011", "10101", "10001", "10001"],
    "N": ["1001", "1101", "1011", "1001", "1001"],
    "O": ["0110", "1001", "1001", "1001", "0110"],
    "P": ["1110", "1001", "1110", "1000", "1000"],
    "R": ["1110", "1001", "1110", "1010", "1001"],
    "S": ["0111", "1000", "0110", "0001", "1110"],
    "T": ["11111", "00100", "00100", "00100", "00100"],
    "U": ["1001", "1001", "1001", "1001", "0110"],
    "W": ["10001", "10001", "10101", "11011", "10001"],
    "X": ["1001", "1001", "0110", "1001", "1001"],
    "Y": ["10001", "01010", "00100", "00100", "00100"],
}


def _block_text(draw: ImageDraw.ImageDraw, text: str, origin, scale: float, fill) -> None:
    """Draw text in the block font _FONT at origin (pixels). Unknown characters leave a gap."""
    x0, y0 = origin
    px = int(round(9 * scale))
    for ch in text:
        rows = _FONT.get(ch.upper())
        if rows is None:
            x0 += 3 * px
            continue
        for r, row in enumerate(rows):
            for c, bit in enumerate(row):
                if bit == "1":
                    draw.rectangle([x0 + c * px, y0 + r * px, x0 + (c + 1) * px - 1, y0 + (r + 1) * px - 1], fill=fill)
        x0 += (len(rows[0]) + 1) * px


def all_textures() -> dict[str, Path]:
    """Create (or reuse) every texture and return a dict from texture key to PNG path."""
    return {
        "plastic": plastic_texture(),
        "fabric": fabric_texture(),
        "ripstop": ripstop_texture(),
        "cardboard": cardboard_texture(),
        "tape": tape_texture(),
        "label": label_texture(),
        "sticker": sticker_texture(),
        "floor": floor_texture(),
    }
