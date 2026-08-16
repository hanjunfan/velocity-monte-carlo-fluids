"""grid_smoke3d.py —— 3D 浮力烟的确定性网格基准（collocated，对齐 MC 版 smoke3d.py 结构）。

速度/浓度/温度都在 cell 中心；浮力直接加到 cell 速度；投影用 7 点压力矩阵
（确定性，对应 MC 的体积项+伪边界项）。
每步顺序（对齐 smoke3d.step()）：
    平流 -> 烟源注入 -> 浮力 -> 扩散(高斯) -> 投影
"""
from __future__ import annotations

import time
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg


class GridSmoke3DSolver:
    def __init__(self, grid_res=12, domain_size=3.0, dt=0.02,
                 concentration_rate=2.0, temperature_rate=3.0,
                 buoyancy_beta=1.0, gravity=(0.0, -1.0, 0.0),
                 sg_v=0.36, sg_c=0.11, sg_t=0.11,
                 projection_relax=1.0,
                 smoke_center=(0.0, -1.25, 0.0), smoke_half=(0.125, 0.125, 0.125)):
        if np.isscalar(grid_res):
            grid_res = (int(grid_res),) * 3
        self.nx, self.ny, self.nz = (int(g) for g in grid_res)
        self.h = float(domain_size) / self.nx
        self.dt = float(dt)
        self.c_rate = float(concentration_rate)
        self.t_rate = float(temperature_rate)
        self.beta = float(buoyancy_beta)
        self.g = np.asarray(gravity, dtype=np.float64)
        self.sg_v = float(sg_v)
        self.sg_c = float(sg_c)
        self.sg_t = float(sg_t)
        self.relax = float(projection_relax)
        self.smoke_center = np.asarray(smoke_center, dtype=np.float64)
        self.smoke_half = np.asarray(smoke_half, dtype=np.float64)

        # collocated 场：(nx, ny, nz)
        self.u = np.zeros((self.nx, self.ny, self.nz))
        self.v = np.zeros((self.nx, self.ny, self.nz))
        self.w = np.zeros((self.nx, self.ny, self.nz))
        self.c = np.zeros((self.nx, self.ny, self.nz))
        self.T = np.zeros((self.nx, self.ny, self.nz))
        self.step_count = 0
        self.time = 0.0

    # ------------------------------------------------------------------ #
    def _cell_centers(self):
        i = (np.arange(self.nx) - (self.nx - 1) / 2.0) * self.h
        j = (np.arange(self.ny) - (self.ny - 1) / 2.0) * self.h
        k = (np.arange(self.nz) - (self.nz - 1) / 2.0) * self.h
        return i, j, k

    @staticmethod
    def _interp(field, coords_idx):
        return ndimage.map_coordinates(field, coords_idx.T, order=1, mode="nearest")

    def _vel_grid(self):
        return np.stack([self.u, self.v, self.w])

    def _backtrace_idx(self, coords_idx, vel):
        pos = coords_idx.astype(np.float64)
        s = self.dt / self.h
        v1 = np.stack([self._interp(vel[c], pos) for c in range(3)], axis=1)
        p1 = pos - 0.5 * s * v1
        v2 = np.stack([self._interp(vel[c], p1) for c in range(3)], axis=1)
        p2 = pos - 0.75 * s * v2
        v3 = np.stack([self._interp(vel[c], p2) for c in range(3)], axis=1)
        return pos - s * (2.0 / 9.0 * v1 + 1.0 / 3.0 * v2 + 4.0 / 9.0 * v3)

    def _advect(self):
        vel = self._vel_grid()
        ii, jj, kk = np.meshgrid(np.arange(self.nx), np.arange(self.ny),
                                 np.arange(self.nz), indexing="ij")
        pos = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(np.float64)
        xb = self._backtrace_idx(pos, vel)
        self.u = self._interp(self.u, xb).reshape(self.nx, self.ny, self.nz)
        self.v = self._interp(self.v, xb).reshape(self.nx, self.ny, self.nz)
        self.w = self._interp(self.w, xb).reshape(self.nx, self.ny, self.nz)
        self.c = self._interp(self.c, xb).reshape(self.nx, self.ny, self.nz)
        self.T = self._interp(self.T, xb).reshape(self.nx, self.ny, self.nz)

    # ------------------------------------------------------------------ #
    def _apply_source(self):
        i, j, k = self._cell_centers()
        X, Y, Z = np.meshgrid(i, j, k, indexing="ij")
        rel = np.stack([X, Y, Z], axis=-1) - self.smoke_center
        m = ((np.abs(rel[..., 0]) <= self.smoke_half[0])
             & (np.abs(rel[..., 1]) <= self.smoke_half[1])
             & (np.abs(rel[..., 2]) <= self.smoke_half[2]))
        self.c[m] = np.minimum(self.c[m] + self.dt * self.c_rate, 1.0)
        self.T[m] = self.T[m] + (1.0 - np.exp(-self.t_rate * self.dt)) * (1.0 - self.T[m])

    def _apply_buoyancy(self):
        accel = -self.beta * self.T  # scalar, = -beta*T
        self.u += self.dt * accel * self.g[0]
        self.v += self.dt * accel * self.g[1]
        self.w += self.dt * accel * self.g[2]

    def _diffuse(self):
        self.u = ndimage.gaussian_filter(self.u, sigma=self.sg_v, mode="reflect")
        self.v = ndimage.gaussian_filter(self.v, sigma=self.sg_v, mode="reflect")
        self.w = ndimage.gaussian_filter(self.w, sigma=self.sg_v, mode="reflect")
        self.c = ndimage.gaussian_filter(self.c, sigma=self.sg_c, mode="reflect")
        self.T = ndimage.gaussian_filter(self.T, sigma=self.sg_t, mode="reflect")

    # ------------------------------------------------------------------ #
    # 投影（collocated，7 点 Poisson，Neumann 边界，CG 求解）
    # ------------------------------------------------------------------ #
    def _project(self):
        nx, ny, nz = self.nx, self.ny, self.nz
        inv = 1.0 / self.h
        div = np.zeros((nx, ny, nz))
        div[1:-1] += (self.u[2:] - self.u[:-2]) * 0.5 * inv
        div[:, 1:-1] += (self.v[:, 2:] - self.v[:, :-2]) * 0.5 * inv
        div[:, :, 1:-1] += (self.w[:, :, 2:] - self.w[:, :, :-2]) * 0.5 * inv
        N = nx * ny * nz
        idx = np.arange(N).reshape(nx, ny, nz)
        h2 = self.h ** 2
        rows, cols, vals = [], [], []
        for di, dj, dk in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]:
            ni = np.clip(np.arange(nx)[:, None, None] + di, 0, nx - 1)
            nj = np.clip(np.arange(ny)[None, :, None] + dj, 0, ny - 1)
            nk = np.clip(np.arange(nz)[None, None, :] + dk, 0, nz - 1)
            rows.append(idx.ravel())
            cols.append(idx[ni, nj, nk].ravel())
            vals.append(np.full(N, -1.0 / h2))
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        vals = np.concatenate(vals)
        A = coo_matrix((vals, (rows, cols)), shape=(N, N)).tolil()
        A.setdiag(6.0 / h2)
        A[0, :] = 0
        A[0, 0] = 1.0
        b = -div.ravel().copy()
        b[0] = 0.0
        p, _ = cg(A.tocsr(), b, rtol=1e-6, maxiter=5000)
        p = p.reshape(nx, ny, nz)
        self.u[1:-1] -= self.relax * (p[2:] - p[:-2]) * 0.5 * inv
        self.v[:, 1:-1] -= self.relax * (p[:, 2:] - p[:, :-2]) * 0.5 * inv
        self.w[:, :, 1:-1] -= self.relax * (p[:, :, 2:] - p[:, :, :-2]) * 0.5 * inv

    # ------------------------------------------------------------------ #
    def step(self):
        self._advect()
        self._apply_source()
        self._apply_buoyancy()
        self._diffuse()
        self._project()
        self.step_count += 1
        self.time += self.dt

    def run(self, n_steps, save_every=0, out_dir=None):
        import os
        if save_every > 0 and out_dir:
            os.makedirs(out_dir, exist_ok=True)
        for _ in range(n_steps):
            self.step()
            if save_every > 0 and self.step_count % save_every == 0 and out_dir:
                np.save(os.path.join(out_dir, f"conc_{self.step_count:05d}.npy"), self.c)
                umax = float(np.abs(self._vel_grid()).max())
                print(f"  t={self.time:.2f} step={self.step_count} |u|max={umax:.3f}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    solver = GridSmoke3DSolver(grid_res=12, dt=0.02, sg_v=0.36, sg_c=0.11, sg_t=0.11,
                               projection_relax=0.15)
    solver.run(600, save_every=50, out_dir="results/smoke3d_grid12_mac")
    print(f"总耗时 {time.perf_counter() - t0:.1f}s")
