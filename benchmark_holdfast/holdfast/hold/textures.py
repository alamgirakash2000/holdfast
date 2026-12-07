"""Procedural textures for the cargo hold scene.

Every texture is made with numpy and pillow from a fixed seed, so the PNG
files are the same on every machine. The files live in assets/hold_textures/
and are written again only when a file is missing, when the recipe version
changes or when force=True.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from holdfast.paths import ASSETS

TEXTURE_DIR = ASSETS / "hold_textures"  # generated on first use (renders only)

# Recipe version, stored in TEXTURE_DIR/VERSION. A different stored version rewrites all PNG files.
TEXTURE_VERSION = 6


def _noise(shape, rng, beta=2.0, aniso=(1.0, 1.0)):
    """Tileable fractal noise in [0, 1] made by filtering white noise in the Fourier domain.

    The power spectrum falls as 1 / f^beta. aniso stretches the spectrum along (rows, cols).
    """
    h, w = shape
    white = rng.standard_normal((h, w))
    fy = np.fft.fftfreq(h)[:, None] * aniso[0]
    fx = np.fft.fftfreq(w)[None, :] * aniso[1]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    spec = np.fft.fft2(white) / f ** (beta / 2.0)
    spec[0, 0] = 0.0
    out = np.real(np.fft.ifft2(spec))
    out -= out.min()
    out /= max(out.max(), 1e-9)
    return out


def _to_img(rgb):
    """RGB pillow image from a float array, clipped to 0..255."""
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


def _scale_color(base, field):
    """(h, w, 3) array of the base rgb color scaled by a (h, w) brightness field."""
    return np.asarray(base, float)[None, None, :] * field[..., None]


def _fasteners(draw, size, n_per_edge, inset, r, rng, dark=(70, 66, 60), light=(196, 190, 178)):
    """Small screw heads along the four edges of a panel image (supersampled)."""
    pts = []
    for k in range(n_per_edge):
        t = (k + 0.5) / n_per_edge * size
        pts += [(t, inset), (t, size - inset), (inset, t), (size - inset, t)]
    for x, y in pts:
        x += rng.uniform(-1, 1)
        y += rng.uniform(-1, 1)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=dark)
        rr = r * 0.55
        draw.ellipse([x - rr, y - rr, x + rr, y + rr], fill=light)
        draw.line([x - rr, y, x + rr, y], fill=dark, width=max(1, int(r * 0.25)))


def make_liner(seed=1, size=512, base=(214, 205, 184), grime=0.10, scuffs=40, fasteners=True):
    """One sidewall liner panel image of size x size pixels.

    Matte fiberglass with a fine weave, light mottling, grime toward the lower
    half, scuff marks and fastener heads along the edges. The texture is
    stretched once over each panel face.
    """
    rng = np.random.default_rng(seed)
    ss = 2
    n = size * ss
    mott = _noise((n, n), rng, beta=3.0)
    fine = _noise((n, n), rng, beta=0.6)
    yy, xx = np.mgrid[0:n, 0:n] / n
    weave = 0.5 + 0.25 * np.sin(2 * np.pi * xx * 140) * np.sin(2 * np.pi * yy * 140)
    field = 0.94 + 0.07 * mott + 0.035 * (fine - 0.5) + 0.012 * (weave - 0.5)
    # grime: low frequency stains, stronger in one half (the lower edge of a wall panel)
    stain = _noise((n, n), rng, beta=3.4)
    stain = np.clip((stain - 0.55) * 3.0, 0, 1)
    field *= 1.0 - grime * stain * (0.4 + 0.6 * yy)
    rgb = _scale_color(base, field)
    img = _to_img(rgb)
    d = ImageDraw.Draw(img)
    # scuff marks from bags: short soft streaks, mostly horizontal
    for _ in range(scuffs):
        x0 = rng.uniform(0, n)
        y0 = rng.uniform(0.25 * n, n)
        ln = rng.uniform(0.03, 0.18) * n
        ang = rng.normal(0, 0.25)
        x1, y1 = x0 + ln * np.cos(ang), y0 + ln * np.sin(ang)
        g = int(rng.uniform(150, 185))
        d.line([x0, y0, x1, y1], fill=(g, g - 4, g - 12), width=int(rng.uniform(1, 3) * ss))
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    d = ImageDraw.Draw(img)
    # panel border: a thin dark gasket line and a lighter bevel inside it
    b = 5 * ss
    d.rectangle([0, 0, n - 1, n - 1], outline=(120, 112, 98), width=b)
    d.rectangle([b, b, n - 1 - b, n - 1 - b], outline=(226, 219, 202), width=ss)
    if fasteners:
        _fasteners(d, n, 6, 16 * ss, 4.0 * ss, rng)
    return img.resize((size, size), Image.LANCZOS)


def make_tile(seed=2, size=512, base=(206, 198, 178)):
    """Tileable liner fabric that repeats without visible edges, used where panels are large (end walls)."""
    rng = np.random.default_rng(seed)
    mott = _noise((size, size), rng, beta=3.0)
    fine = _noise((size, size), rng, beta=0.6)
    yy, xx = np.mgrid[0:size, 0:size] / size
    weave = 0.5 + 0.5 * np.sin(2 * np.pi * xx * 64) * np.sin(2 * np.pi * yy * 64)
    field = 0.95 + 0.06 * mott + 0.03 * (fine - 0.5) + 0.015 * (weave - 0.5)
    return _to_img(_scale_color(base, field))


def make_floor(seed=3, size=1024):
    """One floor panel image of worn aluminium.

    Brushed grain along the loading direction, light patina, faint rubber
    marks, fine scratches and rivet rows on all edges.
    """
    rng = np.random.default_rng(seed)
    ss = 2
    n = size * ss
    brushed = _noise((n, n), rng, beta=1.0, aniso=(10.0, 0.3))
    patina = _noise((n, n), rng, beta=3.2)
    fine = _noise((n, n), rng, beta=0.3)
    field = 0.86 + 0.10 * brushed + 0.06 * patina + 0.04 * (fine - 0.5)
    dirt = _noise((n, n), rng, beta=3.8)
    dirt = np.clip((dirt - 0.62) * 2.0, 0, 1)
    field *= 1.0 - 0.10 * dirt
    base = np.array([150, 155, 161], float)
    rgb = _scale_color(base, field)
    img = _to_img(rgb)
    d = ImageDraw.Draw(img)
    # fine scratches, mostly along u (the hold x axis)
    for _ in range(300):
        x0 = rng.uniform(0, n)
        y0 = rng.uniform(0, n)
        ln = rng.lognormal(np.log(0.05 * n), 0.6)
        ang = rng.normal(0, 0.08) if rng.random() < 0.85 else rng.uniform(0, np.pi)
        x1, y1 = x0 + ln * np.cos(ang), y0 + ln * np.sin(ang)
        g = int(rng.choice([rng.uniform(170, 190), rng.uniform(118, 132)]))
        d.line([x0, y0, x1, y1], fill=(g, g + 2, g + 5), width=ss)
    # faint rubber marks from bag wheels
    for _ in range(10):
        x0 = rng.uniform(0, n)
        y0 = rng.uniform(0, n)
        ln = rng.uniform(0.05, 0.2) * n
        ang = rng.normal(0, 0.06)
        x1, y1 = x0 + ln * np.cos(ang), y0 + ln * np.sin(ang)
        g = int(rng.uniform(100, 120))
        d.line([x0, y0, x1, y1], fill=(g, g + 1, g + 3), width=int(rng.uniform(3, 6) * ss))
    img = img.filter(ImageFilter.GaussianBlur(1.2))
    d = ImageDraw.Draw(img)
    # panel edge and rivet rows
    d.rectangle([0, 0, n - 1, n - 1], outline=(70, 73, 77), width=3 * ss)
    d.rectangle([3 * ss, 3 * ss, n - 1 - 3 * ss, n - 1 - 3 * ss], outline=(190, 194, 198), width=ss)
    inset = 22 * ss
    pitch = 46 * ss
    r = 4.2 * ss
    for k in range(int((n - 2 * inset) // pitch) + 1):
        t = inset + k * pitch
        for x, y in [(t, inset), (t, n - inset), (inset, t), (n - inset, t)]:
            d.ellipse([x - r - ss, y - r - ss, x + r + ss, y + r + ss], fill=(88, 91, 95))
            d.ellipse([x - r, y - r, x + r, y + r], fill=(168, 172, 177))
            d.ellipse([x - r * 0.45 - ss, y - r * 0.45 - ss, x + r * 0.1, y + r * 0.1], fill=(222, 225, 229))
    return img.resize((size, size), Image.LANCZOS)


def make_hazard(seed=4, w=512, h=128):
    """Worn yellow and black stripes for the door sill guard."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    stripe = ((xx + yy) // 48) % 2 == 0
    rgb = np.where(stripe[..., None], np.array([222, 178, 34], float), np.array([34, 32, 30], float))
    wear = _noise((h, w), rng, beta=1.0)
    worn = wear > 0.72
    rgb[worn] = 0.6 * rgb[worn] + 0.4 * np.array([150, 150, 150])
    rgb *= (0.9 + 0.15 * _noise((h, w), rng, beta=2.5))[..., None]
    return _to_img(rgb)


def make_placard(lines, w=512, h=256, bg=(236, 232, 220), fg=(30, 30, 30), border=(200, 40, 30)):
    """A simple printed placard with one text line per item of `lines`.

    The default pillow font is drawn at twice the size and scaled down for
    clean edges.
    """
    big = Image.new("RGB", (w * 2, h * 2), bg)
    d = ImageDraw.Draw(big)
    d.rectangle([6, 6, 2 * w - 7, 2 * h - 7], outline=border, width=16)
    try:
        from PIL import ImageFont

        font = ImageFont.load_default(size=int(2 * h / (len(lines) + 1.2)))
    except Exception:  # older pillow without sized default font
        font = None
    y = 2 * h / (len(lines) + 1) * 0.55
    for line in lines:
        if font is not None:
            tw = d.textlength(line, font=font)
        else:
            tw = 6 * len(line)
        d.text(((2 * w - tw) / 2, y), line, fill=fg, font=font)
        y += 2 * h / (len(lines) + 0.6)
    return big.resize((w, h), Image.LANCZOS)


def make_outside(seed=5, w=512, h=512):
    """Blurred daylight view through the open door: sky, a far terminal building and the apron.

    It is used on an emissive card outside the door.
    """
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, h)[:, None] * np.ones((1, w))
    sky = np.array([206, 219, 236], float)[None, None, :] * (1.0 - 0.15 * (1 - yy[..., None]))
    rgb = sky.copy()
    horizon = 0.42
    # terminal block with windows
    bld = (yy > horizon - 0.16) & (yy < horizon)
    rgb[bld] = np.array([150, 152, 158])
    xx = np.linspace(0, 1, w)[None, :] * np.ones((h, 1))
    win = bld & (np.sin(xx * 90) > 0.4) & (yy > horizon - 0.12) & (yy < horizon - 0.05)
    rgb[win] = np.array([96, 110, 128])
    # apron
    ap = yy >= horizon
    rgb[ap] = np.array([132, 132, 128])
    rgb[ap] *= (0.85 + 0.25 * (yy[ap] - horizon) / (1 - horizon))[:, None]
    # painted guide line
    line = ap & (np.abs(xx - (0.5 + 0.9 * (yy - horizon))) < 0.012)
    rgb[line] = np.array([214, 182, 60])
    rgb *= (0.96 + 0.08 * _noise((h, w), rng, beta=2.5))[..., None]
    return _to_img(rgb).filter(ImageFilter.GaussianBlur(5))


# Texture recipes by name. Each function returns a pillow image.
TEXTURES = {
    "liner": lambda: make_liner(seed=11),
    "liner_low": lambda: make_liner(seed=12, base=(178, 175, 166), grime=0.22, scuffs=90),
    "ceiling": lambda: make_liner(seed=13, base=(222, 216, 200), grime=0.05, scuffs=6),
    "liner_tile": lambda: make_tile(seed=14),
    "floor": lambda: make_floor(seed=15),
    "hazard": lambda: make_hazard(seed=16),
    "placard_load": lambda: make_placard(["CARGO COMPT", "MAX FLOOR LOAD", "SEE W&B MANUAL"]),
    "placard_net": lambda: make_placard(
        ["NET MUST BE", "INSTALLED", "FOR FLIGHT"], bg=(240, 214, 60), border=(30, 30, 30)
    ),
    "outside": lambda: make_outside(seed=17),
}


def ensure_textures(force: bool = False) -> dict[str, Path]:
    """Write the texture PNG files that are missing (all of them if stale or force) and return their paths by name."""
    TEXTURE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = TEXTURE_DIR / "VERSION"
    stale = force or not stamp.exists() or stamp.read_text().strip() != str(TEXTURE_VERSION)
    paths = {}
    for name, fn in TEXTURES.items():
        p = TEXTURE_DIR / f"{name}.png"
        if stale or not p.exists():
            fn().save(p)
        paths[name] = p
    if stale:
        stamp.write_text(str(TEXTURE_VERSION))
    return paths


if __name__ == "__main__":
    for k, v in ensure_textures(force=True).items():
        print(k, v)
