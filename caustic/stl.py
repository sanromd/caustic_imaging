"""Binary STL export of the lens block (units: mm)."""
import numpy as np
from scipy.interpolate import RectBivariateSpline


def _tri_block(Z, xs, ys, zb):
    """Triangles of a closed block: freeform top Z(y, x) on corner grid, flat bottom at zb."""
    ny, nx = Z.shape
    X, Y = np.meshgrid(xs, ys)
    V = np.stack([X, Y, Z], -1)
    a = V[:-1, :-1]; b = V[:-1, 1:]; c = V[1:, 1:]; d = V[1:, :-1]
    top = np.concatenate([np.stack([a, b, c], -2).reshape(-1, 3, 3),
                          np.stack([a, c, d], -2).reshape(-1, 3, 3)])
    Vb = V.copy(); Vb[..., 2] = zb
    a = Vb[:-1, :-1]; b = Vb[:-1, 1:]; c = Vb[1:, 1:]; d = Vb[1:, :-1]
    bot = np.concatenate([np.stack([a, c, b], -2).reshape(-1, 3, 3),
                          np.stack([a, d, c], -2).reshape(-1, 3, 3)])
    sides = []
    # boundary loop, counter-clockwise seen from +z
    loop = np.concatenate([V[0, :], V[1:, -1], V[-1, -2::-1], V[-2:0:-1, 0]])
    for k in range(len(loop)):
        p, q = loop[k], loop[(k + 1) % len(loop)]
        pb, qb = p.copy(), q.copy(); pb[2] = zb; qb[2] = zb
        sides.append([p, pb, qb]); sides.append([p, qb, q])
    return np.concatenate([top, bot, np.array(sides)])


def write_stl(path, design, upsample: int = 1):
    """Write the lens as a closed solid.  Light enters the flat face (z = bottom)
    and leaves through the freeform face (top)."""
    x0, x1, y0, y1 = design.extent
    ny, nx = design.height.shape
    spl = RectBivariateSpline(design.ys, design.xs, design.height, kx=3, ky=3, s=0, bbox=[y0, y1, x0, x1])
    xs = np.linspace(x0, x1, nx * upsample + 1)
    ys = np.linspace(y0, y1, ny * upsample + 1)
    Z = spl(ys, xs)
    tris = _tri_block(Z * 1e3, xs * 1e3, ys * 1e3, design.back_face_z * 1e3).astype(np.float32)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = nrm; rec["v"] = tris
    with open(path, "wb") as f:
        f.write(b"caustic lens, units mm".ljust(80, b" "))
        f.write(np.uint32(len(tris)).tobytes())
        f.write(rec.tobytes())
    return len(tris)
