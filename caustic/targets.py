"""Target images: load any image file, or generate a built-in test target.

Wall irradiance is linear in power, so an sRGB-encoded picture is first
decoded to linear light (option ``gamma``), then converted to luminance
(Rec. 709 weights).  The image is resampled with its aspect ratio kept so that
the longer side has ``resolution`` pixels.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def _srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0.04045) + 0.055) / 1.055) ** 2.4)


def _fit_shape(h, w, resolution):
    if w >= h:
        return max(int(round(resolution * h / w)), 8), resolution
    return resolution, max(int(round(resolution * w / h)), 8)


def _resize_linear(A: np.ndarray, resolution: int) -> np.ndarray:
    """Resize a linear-light 2-D array (Lanczos) so the longer side is ``resolution``."""
    ny, nx = _fit_shape(*A.shape, resolution)
    R = np.asarray(Image.fromarray(A.astype(np.float32), mode="F").resize((nx, ny), Image.LANCZOS))
    return np.clip(R, 0, None)


def load_image_rgb(path: str, resolution: int = 256, gamma: str = "srgb", invert: bool = False) -> np.ndarray:
    """Load an image file as linear RGB (ny, nx, 3), values 0..1, row 0 at the bottom.

    Greyscale files give three equal channels.  Transparent pixels become black.
    """
    im = Image.open(path)
    im.load()
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(im, float); arr = arr / max(arr.max(), 1)
        rgb = np.repeat(arr[..., None], 3, -1); alpha = None
    else:
        im = im.convert("RGBA")
        a = np.asarray(im, float) / 255.0
        rgb, alpha = a[..., :3], a[..., 3]
    lin = _srgb_to_linear(rgb) if gamma == "srgb" else rgb
    if alpha is not None:
        lin = lin * alpha[..., None]
    if invert:
        lin = lin.max() - lin
    out = np.stack([_resize_linear(lin[..., k], resolution) for k in range(3)], -1)
    return np.flipud(out / max(out.max(), 1e-12))


def load_image(path: str, resolution: int = 256, gamma: str = "srgb", invert: bool = False) -> np.ndarray:
    """Load an image file as a linear-luminance target array (ny, nx), values 0..1.

    gamma : "srgb" (decode sRGB to linear light; right for normal photos and
            drawings) or "linear" (use pixel values as irradiance).
    invert : swap black and white.
    Transparent pixels become black (no light).
    """
    im = Image.open(path)
    im.load()
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(im, float); arr = arr / max(arr.max(), 1)
        rgb = np.repeat(arr[..., None], 3, -1); alpha = None
    else:
        im = im.convert("RGBA")
        a = np.asarray(im, float) / 255.0
        rgb, alpha = a[..., :3], a[..., 3]
    lin = _srgb_to_linear(rgb) if gamma == "srgb" else rgb
    Y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    if alpha is not None:
        Y = Y * alpha
    if invert:
        Y = Y.max() - Y
    ny, nx = _fit_shape(*Y.shape, resolution)
    Yr = np.asarray(Image.fromarray(Y.astype(np.float32), mode="F").resize((nx, ny), Image.LANCZOS))
    Yr = np.clip(Yr, 0, None)
    # image row 0 is the top; flip so that row 0 is -y on the wall
    return np.flipud(Yr / max(Yr.max(), 1e-12))


# ----------------------------------------------------------------------------
# built-in targets (all generated here, public domain / Unlicense)
# ----------------------------------------------------------------------------
def _supersampled(draw_fn, n, ss=4):
    im = Image.new("L", (n * ss, n * ss), 0)
    draw_fn(ImageDraw.Draw(im), n * ss)
    im = im.resize((n, n), Image.LANCZOS)
    return np.asarray(im, float) / 255.0


def target_lineart(n=256):
    """High-contrast line drawing: sun with rays over waves, plus a star."""
    def draw(d, N):
        c = N * 0.5; s = N / 256.0
        # sun disc and ring
        d.ellipse([c - 40 * s, 70 * s, c + 40 * s, 150 * s], fill=255)
        d.ellipse([c - 52 * s, 58 * s, c + 52 * s, 162 * s], outline=255, width=int(5 * s))
        for k in range(12):
            a = 2 * np.pi * k / 12
            r0, r1 = 62 * s, 88 * s
            cy = 110 * s
            d.line([c + r0 * np.cos(a), cy + r0 * np.sin(a), c + r1 * np.cos(a), cy + r1 * np.sin(a)],
                   fill=255, width=int(6 * s))
        # waves
        xx = np.linspace(12 * s, N - 12 * s, 400)
        for j, y0 in enumerate([190, 212, 234]):
            yy = y0 * s + 7 * s * np.sin(xx / (N / 256) / 14.0 + j)
            d.line(list(zip(xx, yy)), fill=255, width=int(5 * s))
        # five-point star, upper left
        sx, sy, R, r = 44 * s, 40 * s, 24 * s, 10 * s
        pts = []
        for k in range(10):
            a = -np.pi / 2 + np.pi * k / 5
            rr = R if k % 2 == 0 else r
            pts.append((sx + rr * np.cos(a), sy + rr * np.sin(a)))
        d.polygon(pts, fill=255)
        # crescent, upper right
        d.ellipse([196 * s, 18 * s, 238 * s, 60 * s], fill=255)
        d.ellipse([206 * s, 12 * s, 246 * s, 52 * s], fill=0)
    return _supersampled(draw, n)


def target_chart(n=256):
    """Greyscale test chart: 8-step grey wedge, Siemens star, smooth gradient disc."""
    y, x = np.mgrid[0:n, 0:n] / n
    img = np.zeros((n, n))
    # grey wedge along the top (linear irradiance steps 1/8 .. 8/8)
    band = (y < 0.18)
    step = np.minimum((x * 8).astype(int), 7)
    img[band] = ((step + 1) / 8.0)[band]
    # Siemens star, 24 spokes, lower left
    cx, cy, R = 0.30, 0.60, 0.25
    rr = np.hypot(x - cx, y - cy); th = np.arctan2(y - cy, x - cx)
    star = (rr < R) & (np.sin(12 * th) > 0)
    img[star] = 1.0
    # smooth radial gradient disc, lower right
    cx, cy, R = 0.76, 0.62, 0.20
    rr = np.hypot(x - cx, y - cy)
    disc = rr < R
    img[disc] = (0.5 + 0.5 * np.cos(np.pi * rr / R))[disc]
    # thin frame
    f = 0.012
    img[(x < f) | (x > 1 - f) | (y > 1 - f)] = 0.6
    # supersample-free: mild anti-alias
    from scipy import ndimage
    img = ndimage.gaussian_filter(img, 0.5)
    return img


def target_camera(n=256):
    """scikit-image 'camera' photo (CC0, photographer Lav Varshney)."""
    from skimage import data
    Y = _srgb_to_linear(data.camera() / 255.0)
    Yr = np.asarray(Image.fromarray(Y.astype(np.float32), mode="F").resize((n, n), Image.LANCZOS))
    return np.clip(Yr, 0, None) / Yr.max()


def _hsv_to_rgb(h, s, v):
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    choices = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = np.zeros(h.shape + (3,))
    for k, (r, g, b) in enumerate(choices):
        m = i == k
        out[m, 0], out[m, 1], out[m, 2] = r[m], g[m], b[m]
    return out


def target_colourchart(n=256):
    """Colour test chart (linear sRGB): primary and secondary bars, a hue wheel, and a grey ramp."""
    y, x = np.mgrid[0:n, 0:n] / n
    img = np.zeros((n, n, 3))
    bars = [(1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0.2, 0.2, 0.2)]
    top = y < 0.2
    k = np.minimum((x * 8).astype(int), 7)
    for j, c in enumerate(bars):
        m = top & (k == j)
        img[m] = c
    # hue wheel: hue = angle, saturation = radius, value 1
    cx, cy, R = 0.32, 0.6, 0.26
    rr = np.hypot(x - cx, y - cy); th = (np.arctan2(y - cy, x - cx) / (2 * np.pi)) % 1.0
    m = rr < R
    img[m] = _srgb_to_linear(_hsv_to_rgb(th, np.clip(rr / R, 0, 1), np.ones_like(th)))[m]
    # horizontal grey ramp and a warm-to-cool ramp, lower right
    m = (x > 0.66) & (x < 0.96) & (y > 0.36) & (y < 0.52)
    ramp = (y - 0.36) / 0.16
    img[m] = np.stack([ramp, ramp, ramp], -1)[m]
    m = (x > 0.66) & (x < 0.96) & (y > 0.62) & (y < 0.9)
    t = (x - 0.66) / 0.30
    img[m] = _srgb_to_linear(np.stack([1 - 0.8 * t, 0.55 + 0 * t, 0.2 + 0.8 * t], -1))[m]
    from scipy import ndimage
    return np.stack([ndimage.gaussian_filter(img[..., c], 0.5) for c in range(3)], -1)


def _skimage_rgb(name, n):
    from skimage import data
    rgb = _srgb_to_linear(getattr(data, name)() / 255.0)
    out = np.stack([_resize_linear(rgb[..., k], n) for k in range(3)], -1)
    return out / out.max()


def target_coffee(n=256):
    """scikit-image 'coffee' photo (CC0, photographer Rachel Michetti), 2:3 aspect."""
    return _skimage_rgb("coffee", n)


def target_chelsea(n=256):
    """scikit-image 'chelsea' photo of a cat (CC0, photographer Stefan van der Walt)."""
    return _skimage_rgb("chelsea", n)


BUILTIN_TARGETS = {"lineart": target_lineart, "chart": target_chart, "camera": target_camera,
                   "colourchart": target_colourchart, "coffee": target_coffee, "chelsea": target_chelsea}
COLOUR_TARGETS = {"colourchart", "coffee", "chelsea"}


def luminance(rgb_linear: np.ndarray) -> np.ndarray:
    """Rec. 709 luminance of linear RGB."""
    return rgb_linear @ np.array([0.2126, 0.7152, 0.0722])


def builtin_target_rgb(name: str, resolution: int = 256) -> np.ndarray:
    """Built-in target as linear RGB (ny, nx, 3), row 0 at the bottom (-y)."""
    img = BUILTIN_TARGETS[name](resolution)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, -1)
    return np.flipud(img)


def builtin_target(name: str, resolution: int = 256) -> np.ndarray:
    """Built-in target as a linear-luminance array, row 0 at the bottom (-y)."""
    img = BUILTIN_TARGETS[name](resolution)
    if img.ndim == 3:
        img = luminance(img)
    return np.flipud(img / img.max())
