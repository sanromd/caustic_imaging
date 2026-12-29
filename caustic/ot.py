"""Optimal transport on a regular grid with the back-and-forth method (BFM).

Reference: M. Jacobs and F. Leger, "A fast approach to optimal transport: the
back-and-forth method", Numerische Mathematik 146, 513-544 (2020).

Both densities live on the same rectangle, discretised as an (ny, nx) grid of
square cells with spacing ``h`` (cell-centred).  The cost is |x - y|^2 / 2, so the
optimal map is the gradient of a convex function (Brenier).  This is the property
that makes the refractive surface integrable.
"""
from __future__ import annotations

import numpy as np
from scipy import fft, ndimage


# ----------------------------------------------------------------------------
# grid helpers
# ----------------------------------------------------------------------------
class Grid:
    """Cell-centred grid on [0, nx*h] x [0, ny*h]."""

    def __init__(self, ny: int, nx: int, h: float | None = None):
        self.ny, self.nx = ny, nx
        self.h = h if h is not None else 1.0 / max(nx, ny)
        self.x = (np.arange(nx) + 0.5) * self.h
        self.y = (np.arange(ny) + 0.5) * self.h
        self.X, self.Y = np.meshgrid(self.x, self.y)  # shape (ny, nx)
        self.cell = self.h * self.h
        # Neumann Laplacian eigenvalues for the DCT-II basis
        kx = np.arange(nx)
        ky = np.arange(ny)
        lx = (2.0 - 2.0 * np.cos(np.pi * kx / nx)) / self.h**2
        ly = (2.0 - 2.0 * np.cos(np.pi * ky / ny)) / self.h**2
        self.lap_eig = ly[:, None] + lx[None, :]

    def normalise(self, rho: np.ndarray) -> np.ndarray:
        rho = np.asarray(rho, dtype=float)
        return rho / (rho.sum() * self.cell)


def inv_neg_laplacian(f: np.ndarray, grid: Grid) -> np.ndarray:
    """Solve -Lap u = f with homogeneous Neumann BC; mean(u) = 0."""
    fh = fft.dctn(f, type=2, norm="ortho")
    with np.errstate(divide="ignore", invalid="ignore"):
        uh = fh / grid.lap_eig
    uh[0, 0] = 0.0
    return fft.idctn(uh, type=2, norm="ortho")


try:  # optional fast path: linear-time Legendre transform (Lucet 1997) with numba
    import numba

    @numba.njit(parallel=True, cache=True)
    def _llt_rows(F, s, p):
        m, npts = F.shape
        ns = s.size
        out = np.empty((m, ns))
        for r in numba.prange(m):
            hull = np.empty(npts, np.int64)
            k = 0
            for j in range(npts):  # lower convex hull of (p_j, F_j)
                while k >= 2:
                    a = hull[k - 2]; b = hull[k - 1]
                    if (F[r, b] - F[r, a]) * (p[j] - p[b]) >= (F[r, j] - F[r, b]) * (p[b] - p[a]):
                        k -= 1
                    else:
                        break
                hull[k] = j
                k += 1
            i = 0
            for q in range(ns):
                while i < k - 1 and (F[r, hull[i + 1]] - F[r, hull[i]]) <= s[q] * (p[hull[i + 1]] - p[hull[i]]):
                    i += 1
                out[r, q] = s[q] * p[hull[i]] - F[r, hull[i]]
        return out

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False


def _legendre_1d(F: np.ndarray, s: np.ndarray, p: np.ndarray, chunk: int = 64) -> np.ndarray:
    """Discrete Legendre transform along the last axis.

    G[..., k] = max_j ( s_k * p_j - F[..., j] ).  Brute force O(n^2) per line,
    vectorised in chunks.  Exact for the discrete problem.
    """
    if HAVE_NUMBA:
        return _llt_rows(np.ascontiguousarray(F, dtype=np.float64), s.astype(np.float64), p.astype(np.float64))
    out = np.empty(F.shape[:-1] + (s.size,), dtype=float)
    sp = s[:, None] * p[None, :]  # (ns, np)
    for i0 in range(0, F.shape[0], chunk):
        Fi = F[i0:i0 + chunk]  # (c, np)
        out[i0:i0 + chunk] = (sp[None, :, :] - Fi[:, None, :]).max(axis=-1)
    return out


def legendre_2d(g: np.ndarray, grid: Grid, out_grid: Grid | None = None) -> np.ndarray:
    """g*(x) = max_y x.y - g(y), y on ``grid``, x on ``out_grid``; separable in the axes."""
    og = out_grid or grid
    # inner max over y_x (last axis), for each row y_y
    tmp = _legendre_1d(g, og.x, grid.x)  # (ny_in, nx_out)
    # outer max over y_y (axis 0): G(xy, xx) = max_yy xy*yy + tmp(yy, xx)
    G = _legendre_1d(np.ascontiguousarray((-tmp).T), og.y, grid.y).T
    return np.ascontiguousarray(G)


def c_transform(phi: np.ndarray, grid: Grid, refine: int = 1) -> np.ndarray:
    """phi^c(x) = min_y |x-y|^2/2 - phi(y), x and y on ``grid``.

    With refine > 1, phi is interpolated (bicubic) to a grid ``refine`` times
    finer before the minimisation, so the map is not restricted to the coarse
    cell centres.
    """
    r2 = 0.5 * (grid.X**2 + grid.Y**2)
    if refine > 1:
        fine = Grid(grid.ny * refine, grid.nx * refine, grid.h / refine)
        phif = _upsample(phi, refine, order=3)
        gstar = legendre_2d(0.5 * (fine.X**2 + fine.Y**2) - phif, fine, grid)
    else:
        gstar = legendre_2d(r2 - phi, grid)
    return r2 - gstar


def map_from_potential(psi: np.ndarray, grid: Grid):
    """T(x) = x - grad psi(x).  Returns (Tx, Ty) arrays."""
    dpy, dpx = np.gradient(psi, grid.h)
    return grid.X - dpx, grid.Y - dpy


def pushforward(mass: np.ndarray, Tx: np.ndarray, Ty: np.ndarray, grid: Grid) -> np.ndarray:
    """Push cell masses to the target grid with bilinear (cloud-in-cell) splatting.

    Returns a density (mass per area) on the target grid.
    """
    ny, nx, h = grid.ny, grid.nx, grid.h
    u = np.clip(Tx / h - 0.5, 0.0, nx - 1.0)
    v = np.clip(Ty / h - 0.5, 0.0, ny - 1.0)
    i0 = np.minimum(np.floor(u).astype(int), nx - 2) if nx > 1 else np.zeros_like(u, int)
    j0 = np.minimum(np.floor(v).astype(int), ny - 2) if ny > 1 else np.zeros_like(v, int)
    fu = u - i0
    fv = v - j0
    m = mass.ravel()
    i0 = i0.ravel(); j0 = j0.ravel(); fu = fu.ravel(); fv = fv.ravel()
    out = np.zeros(ny * nx)
    for dj, wj in ((0, 1 - fv), (1, fv)):
        for di, wi in ((0, 1 - fu), (1, fu)):
            idx = (j0 + dj) * nx + (i0 + di)
            out += np.bincount(idx, weights=m * wi * wj, minlength=ny * nx)
    return out.reshape(ny, nx) / grid.cell


def _upsample(A: np.ndarray, s: int, order: int = 1) -> np.ndarray:
    """Bilinear values of a cell-centred array at the centres of s x s sub-cells."""
    if s == 1:
        return A
    ny, nx = A.shape
    sub = (np.arange(s) + 0.5) / s - 0.5
    jj = (np.arange(ny)[:, None] + sub[None, :]).ravel()
    ii = (np.arange(nx)[:, None] + sub[None, :]).ravel()
    J, I = np.meshgrid(jj, ii, indexing="ij")
    return ndimage.map_coordinates(A, [J, I], order=order, mode="nearest")


def pushforward_ss(mass: np.ndarray, Tx: np.ndarray, Ty: np.ndarray, grid: Grid, s: int) -> np.ndarray:
    """Pushforward with s x s supersampling of each source cell.

    Needed where the map expands (dark target regions): without it the cell
    masses land on isolated target cells and the density estimate has holes.
    """
    if s == 1:
        return pushforward(mass, Tx, Ty, grid)
    m = np.repeat(np.repeat(mass, s, 0), s, 1) / (s * s)
    # splat on the fine grid's coordinates but accumulate on the coarse grid
    Txs, Tys = _upsample(Tx, s), _upsample(Ty, s)
    return pushforward(m, Txs, Tys, grid)


def solve_ot(mu: np.ndarray, nu: np.ndarray, grid: Grid, iters: int = 200,
             tol: float = 1e-3, sigma: float | None = None, verbose: bool = False,
             supersample: int | None = None, stall: int = 20, refine: int = 1):
    """Back-and-forth method for quadratic optimal transport from mu to nu.

    Parameters
    ----------
    mu, nu : densities on ``grid`` (they are renormalised to unit mass).
    Returns
    -------
    dict with psi (source potential), phi (target potential), Tx, Ty (map at
    source cell centres), history (list of transport error per iteration).
    The map is T(x) = x - grad psi(x) = grad( |x|^2/2 - psi ).
    """
    mu = grid.normalise(mu)
    nu = grid.normalise(nu)
    mmu = mu * grid.cell
    mnu = nu * grid.cell
    if sigma is None:
        sigma = 1.0 / max(mu.max(), nu.max())
    if supersample is None:
        # sub-samples per cell so that an expanding cell still covers its area
        s_t = int(np.ceil(np.sqrt(mu.max() / max(nu.min(), 1e-12))))
        s_s = int(np.ceil(np.sqrt(nu.max() / max(mu.min(), 1e-12))))
        supersample = (min(max(s_t, 1), 8), min(max(s_s, 1), 8))
    elif np.isscalar(supersample):
        supersample = (int(supersample), int(supersample))
    s_t, s_s = supersample
    phi = np.zeros_like(nu)
    psi = c_transform(phi, grid, refine)

    def J(phi_, psi_):  # dual objective, phi on target, psi = phi^c on source
        return (phi_ * mnu).sum() + (psi_ * mmu).sum()

    hist = []
    Jold = J(phi, psi)
    for it in range(iters):
        # ---- ascent on phi (target side) ----
        Tx, Ty = map_from_potential(psi, grid)
        rho = pushforward_ss(mmu, Tx, Ty, grid, s_t)
        err = 0.5 * np.abs(rho - nu).sum() * grid.cell  # fraction of misplaced mass
        hist.append(err)
        if verbose and (it % 10 == 0):
            print(f"  BFM it {it:4d}  misplaced mass {err:.4e}  sigma {sigma:.3e}")
        if err < tol:
            break
        if stall and it >= stall and err > (1.0 - 0.002) * min(hist[-stall:-1] or [np.inf]):
            break  # no 0.2 % improvement over the last `stall` iterations
        g = inv_neg_laplacian(nu - rho, grid)
        g2 = ((nu - rho) * g).sum() * grid.cell
        phi_new = phi + sigma * g
        psi_new = c_transform(phi_new, grid, refine)
        Jnew = J(phi_new, psi_new)
        sigma = _update_sigma(sigma, Jnew - Jold, g2)
        phi, psi, Jold = phi_new, psi_new, Jnew

        # ---- ascent on psi (source side) ----
        Sx, Sy = map_from_potential(phi, grid)  # map target -> source
        rho_s = pushforward_ss(mnu, Sx, Sy, grid, s_s)
        g = inv_neg_laplacian(mu - rho_s, grid)
        g2 = ((mu - rho_s) * g).sum() * grid.cell
        psi_new = psi + sigma * g
        phi_new = c_transform(psi_new, grid, refine)
        Jnew = J(phi_new, psi_new)
        sigma = _update_sigma(sigma, Jnew - Jold, g2)
        psi, phi, Jold = psi_new, phi_new, Jnew
        # keep psi exactly the c-transform of phi for the map
        psi = c_transform(phi, grid, refine)
        Jold = J(phi, psi)

    Tx, Ty = map_from_potential(psi, grid)
    return dict(psi=psi, phi=phi, Tx=Tx, Ty=Ty, history=np.array(hist), sigma=sigma,
                supersample=supersample)


def _update_sigma(sigma, dJ, g2, lower=0.1, upper=0.9, scale=0.95):
    if g2 <= 0:
        return sigma
    r = dJ / (sigma * g2)
    if r > upper:
        return sigma / scale
    if r < lower:
        return sigma * scale
    return sigma
