"""vortex_gpu.py —— GPU 涡量平流求解器（CPU 两个二维模型的 GPU 移植）。

复现 CPU（velmc2024/solver/mc_solver.py 的 advect_vorticity=True 模式）的涡量平流法：

每步：
    1) 平流涡量标量场 ω（RK3 半拉格朗日，保涡核强度）
    2) Biot-Savart 确定性求积从 ω 重建无散速度 u
    3) 障碍内部速度/浓度置固体
    4) 平流浓度 c（RK3，允许负值：红+1/蓝-1 两团）
    5) 投影（MC：体积项 + 盒边界项 + 障碍边界项 + VPL）
    6) 障碍内部硬约束清零

支持两种障碍：
    - Circle2D（圆，复用 karman_gpu 的解析投影）→ CylinderCollision 场景
    - Polygon2D（六边形，通用多边形投影）→ Cohomology 场景

与 CPU 版的对应关系：
    - CPU _compute_initial_vorticity  →  _compute_initial_vorticity
    - CPU reconstruct_velocity_from_vorticity → biot_savart_reconstruct
    - CPU project_grid_vpl_batched（use_box_boundary=True）→ _project
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .karman_gpu import (
    Circle2D,
    backtrace2d,
    make_interpolator2d,
    project2d_batch,
    pseudo_boundary_term_batch,
    vpl_construct_gpu,
    volume_term_batch,
)


def make_interpolator2d_cr(grid: torch.Tensor, Lx: float, Ly: float):
    """三次（bicubic）插值器，近似 CPU 的 Catmull-Rom，减少涡核耗散。

    与 make_interpolator2d 相同，只是 grid_sample mode 用 bicubic（4x4 三次样条）。
    """
    C, ny, nx = grid.shape
    g = grid.unsqueeze(0)
    sx = nx / (nx - 1.0)
    sy = ny / (ny - 1.0)

    def f(points: torch.Tensor) -> torch.Tensor:
        M = points.shape[0]
        coords = points.clone()
        coords[:, 0] = points[:, 0] * (2.0 / Lx) * sx
        coords[:, 1] = points[:, 1] * (2.0 / Ly) * sy
        flow = coords.reshape(1, 1, M, 2)
        out = F.grid_sample(g, flow, mode="bicubic", align_corners=True,
                            padding_mode="border")
        return out.reshape(C, M).t().contiguous()

    return f


# --------------------------------------------------------------------------- #
# 多边形障碍（六边形，GPU 向量化）
# --------------------------------------------------------------------------- #
class Polygon2D:
    """2D 闭合多边形障碍（顶点顺时针 -> 内部缠绕数 -1，与 CPU geometry.Polygon 一致）。"""

    def __init__(self, vertices, name: str = ""):
        self.name = name
        v = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
        self.vertices = torch.as_tensor(v, dtype=torch.float32)  # (N, 2)
        self.n = self.vertices.shape[0]
        self.edges = torch.roll(self.vertices, -1, dims=0) - self.vertices
        self.edge_len = self.edges.norm(dim=-1)
        self.perimeter = float(self.edge_len.sum())
        self.edge_cdf = torch.cumsum(self.edge_len, dim=0) / self.perimeter
        self.centroid = self.vertices.mean(dim=0)
        # 内法向（指向质心一侧）
        perp = torch.stack([-self.edges[:, 1], self.edges[:, 0]], dim=-1)
        perp = perp / perp.norm(dim=-1, keepdim=True)
        mid = (self.vertices + torch.roll(self.vertices, -1, dims=0)) / 2.0
        to_cent = mid - self.centroid
        flip = (perp * to_cent).sum(-1) < 0
        perp[flip] = -perp[flip]
        self.normals = perp  # (N, 2) 指向障碍内部

    def to(self, device):
        self.vertices = self.vertices.to(device)
        self.edges = self.edges.to(device)
        self.edge_len = self.edge_len.to(device)
        self.edge_cdf = self.edge_cdf.to(device)
        self.centroid = self.centroid.to(device)
        self.normals = self.normals.to(device)
        return self

    def inside(self, pts: torch.Tensor) -> torch.Tensor:
        """pts (...,2) -> 布尔 (...,)。广义缠绕数 |w|>=0.5。"""
        a = self.vertices.unsqueeze(0) - pts.reshape(-1, 2).unsqueeze(1)   # (M,N,2)
        b = torch.roll(self.vertices, -1, dims=0).unsqueeze(0) - pts.reshape(-1, 2).unsqueeze(1)
        cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        dot = a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]
        ang = torch.atan2(cross, dot)
        w = ang.sum(dim=1) / (2.0 * math.pi)
        return (w.abs() >= 0.5).reshape(pts.shape[:-1])

    def sample_boundary(self, n: int, device, generator):
        """按边长均匀采样 n 个边界点，返回 (pts (n,2), inward_normals (n,2))。"""
        u = torch.rand(n, device=device, generator=generator)
        edge_idx = torch.searchsorted(self.edge_cdf, u).clamp(0, self.n - 1)
        s = torch.rand(n, device=device, generator=generator)
        pts = self.vertices[edge_idx] + s.unsqueeze(1) * self.edges[edge_idx]
        return pts, self.normals[edge_idx]

    def ray_intersect(self, origin: torch.Tensor, direction: torch.Tensor):
        """origin (N,2), direction (N,2)（单位向量）-> 正交点参数 t (N,)。

        返回每条射线与多边形边界的第一个正交点 t（>=eps）。无交点返回 inf。
        """
        N = origin.shape[0]
        # 对每条射线、每条边求交：v0 + t*e = o + t'*d
        v0 = self.vertices.unsqueeze(0)          # (1, V, 2)
        e = self.edges.unsqueeze(0)              # (1, V, 2)
        o = origin.unsqueeze(1)                  # (N, 1, 2)
        d = direction.unsqueeze(1)               # (N, 1, 2)
        denom = e[..., 0] * d[..., 1] - e[..., 1] * d[..., 0]  # (N, V)
        o_v0 = o - v0                            # (N, V, 2)
        num = o_v0[..., 0] * d[..., 1] - o_v0[..., 1] * d[..., 0]  # (N, V)
        valid = denom.abs() > 1e-12
        s = torch.where(valid, num / torch.where(valid, denom, torch.ones_like(denom)),
                        torch.full_like(denom, -1.0))  # 边参数 s
        on_edge = (s >= -1e-9) & (s <= 1.0 + 1e-9) & valid
        # 射线参数 t：o + t*d = v0 + s*e，用 x 分量解（若 |dx| 大）否则 y
        dx = d[..., 0]
        use_x = dx.abs() > 1e-9
        t_x = (v0[..., 0] + s * e[..., 0] - o[..., 0]) / torch.where(use_x, d[..., 0], torch.ones_like(d[..., 0]))
        t_y = (v0[..., 1] + s * e[..., 1] - o[..., 1]) / torch.where(~use_x, d[..., 1], torch.ones_like(d[..., 1]))
        t = torch.where(use_x, t_x, t_y)
        t = torch.where(on_edge & (t > 1e-9), t, torch.full_like(t, float("inf")))
        return t.min(dim=1).values  # (N,)


# --------------------------------------------------------------------------- #
# 初始速度：多个均匀涡量圆盘的 Biot-Savart 数值求积（对齐 CPU _disk_biot_savart_quadrature）
# --------------------------------------------------------------------------- #
def disk_biot_savart(pts: torch.Tensor, centers, signs, radius: float,
                     r_div: int = 48, a_div: int = 48, chunk: int = 8192):
    """pts (P,2) -> (P,2) 速度。源 = 各圆盘内 r_div*a_div 个采样点，权重 r。

    对齐 CPU scenes._disk_biot_savart_quadrature：
        u(x) = (1/(r_div*a_div)) Σ_k s_k Σ_{r,a} r * (-r_k.y, r_k.x)/|r_k|²
    """
    device = pts.device
    P = pts.shape[0]
    out = torch.zeros((P, 2), device=device)
    r_vals = (torch.arange(r_div, device=device, dtype=torch.float32) + 0.5) * radius / r_div
    th = 2.0 * math.pi * torch.arange(a_div, device=device, dtype=torch.float32) / a_div
    cth, sth = torch.cos(th), torch.sin(th)
    r_rep = r_vals.repeat_interleave(a_div)
    src = torch.stack([r_rep * cth.repeat(r_div), r_rep * sth.repeat(r_div)], dim=1)  # (S,2)
    weights = r_rep  # (S,)
    for c, sgn in zip(centers, signs):
        c = torch.as_tensor(c, device=device, dtype=torch.float32)
        for s in range(0, P, chunk):
            p = pts[s:s + chunk]
            r_vec = p[:, None, :] - (c[None, None, :] + src[None, :, :])  # (C,S,2)
            r2 = (r_vec * r_vec).sum(-1) + 1e-12
            ker = torch.stack([-r_vec[..., 1], r_vec[..., 0]], dim=-1) / r2[..., None]
            out[s:s + chunk] += sgn * (weights[None, :, None] * ker).sum(dim=1)
    return out / (r_div * a_div)


# --------------------------------------------------------------------------- #
# Biot-Savart 涡量重建（对齐 CPU reconstruct_velocity_from_vorticity）
# --------------------------------------------------------------------------- #
def biot_savart_reconstruct(omega: torch.Tensor, grid_pts: torch.Tensor,
                            Lx: float, Ly: float, w_thresh: float = 1e-3,
                            chunk: int = 2048) -> torch.Tensor:
    """omega (ny,nx) -> 重建速度 (ny,nx,2)。

    u(x) = (dA/2π) Σ_{|ω_s|>w_thresh} ω_s · (-r_y, r_x)/r²
    确定性求积（与 CPU 相同），GPU 分块向量化。
    """
    device = omega.device
    ny, nx = omega.shape
    hx, hy = Lx / nx, Ly / ny
    dA = hx * hy
    mask = omega.abs() > w_thresh
    sy, sx = torch.nonzero(mask, as_tuple=True)  # y 索引, x 索引
    if sx.numel() == 0:
        return torch.zeros((ny, nx, 2), device=device)
    src = grid_pts.reshape(ny, nx, 2)[sy, sx]     # (S,2)
    src_w = omega[sy, sx]                          # (S,)
    P = grid_pts.shape[0]
    S = src.shape[0]
    out = torch.empty((P, 2), device=device)
    for s0 in range(0, P, chunk):
        xp = grid_pts[s0:s0 + chunk]               # (C,2)
        r = xp[:, None, :] - src[None, :, :]       # (C,S,2)
        r2 = (r * r).sum(-1) + 1e-12
        kx = -r[..., 1] / r2
        ky = r[..., 0] / r2
        ux = (src_w[None, :] * kx).sum(dim=1)
        uy = (src_w[None, :] * ky).sum(dim=1)
        out[s0:s0 + chunk] = torch.stack([ux, uy], dim=1)
    return (out * (dA / (2.0 * math.pi))).reshape(ny, nx, 2)


# --------------------------------------------------------------------------- #
# 多边形边界项 + VPL（通用，对齐 CPU project_grid_vpl_batched 的障碍部分）
# --------------------------------------------------------------------------- #
def polygon_boundary_term(x: torch.Tensor, u_x: torch.Tensor, polys: list,
                          npath: int, generator):
    """直接边界项：对每个求值点采样 npath 个多边形边界点，贡献 n·u(x)·∇G。

    返回 (P,2)。多个多边形按周长加权并集采样（inv_pdf=总周长）。
    """
    device = x.device
    P = x.shape[0]
    perims = torch.tensor([p.perimeter for p in polys], device=device)
    total = perims.sum()
    cdf = torch.cumsum(perims, dim=0) / total
    u_sel = torch.rand(npath, device=device, generator=generator)
    oi = torch.searchsorted(cdf, u_sel).clamp(0, len(polys) - 1)
    bpts = torch.zeros(npath, 2, device=device)
    bnorms = torch.zeros(npath, 2, device=device)
    for k, p in enumerate(polys):
        m = oi == k
        if m.any():
            pp, nn = p.sample_boundary(int(m.sum()), device, generator)
            bpts[m] = pp
            bnorms[m] = nn
    ndot = bnorms @ u_x.t()                       # (npath, P)
    rv = bpts[None, :, :] - x[:, None, :]         # (P, npath, 2)
    rn = rv.norm(dim=-1).clamp(min=1e-5)
    g = rv / (2.0 * math.pi * (rn * rn))[..., None]
    return (total / npath) * (ndot.t()[:, :, None] * g).sum(dim=1)


def polygon_vpl_construct(polys: list, u_field, Lx: float, Ly: float,
                          nvol: int, num_paths: int, path_length: int,
                          generator):
    """多边形 VPL 构建（walk-on-boundary 多跳），返回 (vpl_pos, vpl_val)。"""
    device = u_field(torch.zeros(1, 2, device=polys[0].vertices.device)).device
    perims = torch.tensor([p.perimeter for p in polys], device=device)
    total = perims.sum()
    cdf = torch.cumsum(perims, dim=0) / total
    positions = []
    values = []
    for _ in range(num_paths):
        uo = torch.rand(1, device=device, generator=generator)
        oi = int(torch.searchsorted(cdf, uo).clamp(0, len(polys) - 1).item())
        ob = polys[oi]
        spts, snorms = ob.sample_boundary(1, device, generator)
        source_vel = u_field(spts)[0]
        source_inv = ob.perimeter
        R_s = torch.sqrt(((Lx / 2 + spts[:, 0].abs()) ** 2
                          + (Ly / 2 + spts[:, 1].abs()) ** 2))
        # 体积 + 盒边界项（复用圆版的 volume/pseudo，障碍 inside 用多边形并集近似）
        ev = volume_term_poly(spts, source_vel.unsqueeze(0), u_field, polys,
                              R_s, Lx, Ly, nvol, generator)
        ea = pseudo_boundary_term_batch(spts, source_vel.unsqueeze(0), u_field,
                                        Lx, Ly, nvol, generator)
        source_terms = ev + ea
        ndot0 = (snorms * (source_vel + 2.0 * source_terms[0])).sum(-1)
        positions.append(spts)
        values.append(torch.tensor([source_inv * ndot0.item()], device=device))

        # 射线求交多跳
        point_y = spts
        ob_y = oi
        for i in range(1, path_length + 1):
            d = _random_dir(1, device, generator)
            t = _union_ray_intersect(polys, point_y, d, skip=ob_y)
            finite = torch.isfinite(t)
            if not finite.any():
                positions.append(point_y)
                values.append(torch.zeros(1, device=device))
                break
            point_x = point_y + t * d
            ob_x = _nearest_poly(polys, point_x)
            normal_x = polys[ob_x].normals[_nearest_edge(polys[ob_x], point_x)]
            sign_x = torch.sign((normal_x * (point_x - point_y)).sum(-1))
            si_x = sign_x
            # 简化：多跳权重只保留 n·(u_src - u_x) 项（对齐 CPU 主要项）
            source_vel_x = u_field(point_x)[0]
            mult = source_inv * si_x * (snorms * (source_vel - source_vel_x)).sum(-1)
            positions.append(point_x)
            values.append(mult)
            point_y = point_x
            ob_y = ob_x
    vpl_pos = torch.cat(positions, dim=0)
    vpl_val = torch.cat(values, dim=0)
    return vpl_pos, vpl_val


def _random_dir(n: int, device, generator):
    th = torch.rand(n, device=device, generator=generator) * (2.0 * math.pi)
    return torch.stack([torch.cos(th), torch.sin(th)], dim=-1)


def _union_ray_intersect(polys, origin, direction, skip=None):
    """多个多边形并集射线求交，返回最小正 t。"""
    t = torch.full((origin.shape[0],), float("inf"), device=origin.device)
    for k, p in enumerate(polys):
        if k == skip:
            continue
        tk = p.ray_intersect(origin, direction)
        t = torch.minimum(t, tk)
    return t


def _nearest_poly(polys, pts):
    """返回 pts 最近的多边形索引（用于确定法向）。"""
    best = torch.zeros(pts.shape[0], dtype=torch.long, device=pts.device)
    best_d = torch.full((pts.shape[0],), float("inf"), device=pts.device)
    for k, p in enumerate(polys):
        d = (pts - p.centroid.to(pts.device)).norm(dim=-1)
        upd = d < best_d
        best_d = torch.where(upd, d, best_d)
        best = torch.where(upd, torch.full_like(best, k), best)
    return best


def _nearest_edge(poly: Polygon2D, pts):
    """返回 pts 最近边的索引。"""
    mid = (poly.vertices + torch.roll(poly.vertices, -1, dims=0)) / 2.0
    d = (pts[:, None, :] - mid[None, :, :]).norm(dim=-1)
    return d.argmin(dim=1)


def volume_term_poly(points, u_x, u_field, polys, R_p, Lx, Ly, nvol, generator):
    """体积项（多边形障碍版）：复用圆版公式，mult 用多边形并集 inside 判定。"""
    P = points.shape[0]
    device = points.device
    n_draw = max(1, nvol // 2)
    ur = torch.rand((P, n_draw), device=device, generator=generator)
    r = R_p[:, None] * ur
    th = torch.rand((P, n_draw), device=device, generator=generator) * (2.0 * math.pi)
    r_vec = torch.stack([r * torch.cos(th), r * torch.sin(th)], dim=-1)
    r_vec = torch.cat([r_vec, -r_vec], dim=1)
    S = 2 * n_draw
    y = points[:, None, :] + r_vec
    yf = y.reshape(-1, 2)
    vel_y = u_field(yf).reshape(P, S, 2)
    vel_diff = vel_y - u_x[:, None, :]
    rr = r_vec.norm(dim=-1).clamp(min=1e-12)
    r_hat = r_vec / rr[..., None]
    dot_ru = (r_hat * vel_diff).sum(dim=-1)
    kernel = 2.0 * dot_ru[..., None] * r_hat - vel_diff
    ev_term = (R_p[:, None] / rr)[..., None] * kernel
    in_box = ((yf[:, 0].abs() <= Lx / 2) & (yf[:, 1].abs() <= Ly / 2)).reshape(P, S)
    in_ob = torch.zeros(P * S, dtype=torch.bool, device=device)
    for p in polys:
        in_ob = in_ob | p.inside(yf)
    mult = (in_box & (~in_ob.reshape(P, S))).float()
    return (ev_term * mult[..., None]).sum(dim=1) / max(nvol, 1)


# --------------------------------------------------------------------------- #
# 涡量平流 GPU 求解器
# --------------------------------------------------------------------------- #
class VortexSolverGPU:
    """GPU 涡量平流求解器（支持圆障碍 / 多边形障碍）。"""

    def __init__(self, scene_type: str = "cylinder_collision",
                 grid_res=(96, 96), domain_size: float = 2.4,
                 dt: float = 0.05, time_steps: int = 280,
                 nvol: int = 300, npath: int = 200,
                 n_vpl: int = 100, vpl_path_length: int = 4,
                 projection_relax: float = 1.0,
                 w_thresh: float = 1e-3,
                 disk_r_div: int = 48, disk_a_div: int = 48,
                 chunk: int = 4096,
                 device=None, verbose: bool = True):
        self.scene_type = scene_type
        if isinstance(grid_res, (tuple, list)):
            self.nx, self.ny = int(grid_res[0]), int(grid_res[1])
        else:
            self.nx = self.ny = int(grid_res)
        self.Lx = self.Ly = float(domain_size)
        self.hx = self.hy = self.Lx / 2.0
        self.dt = float(dt)
        self.time_steps = int(time_steps)
        self.nvol = int(nvol)
        self.npath = int(npath)
        self.n_vpl = int(n_vpl)
        self.vpl_path_length = int(vpl_path_length)
        self.relax = float(projection_relax)
        self.w_thresh = float(w_thresh)
        self.disk_r_div = int(disk_r_div)
        self.disk_a_div = int(disk_a_div)
        self.chunk = int(chunk)
        self.verbose = verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.generator = torch.Generator(device=self.device).manual_seed(0)

        # 场景几何（对齐 CPU scenes.py）
        if scene_type == "cylinder_collision":
            self.circle = Circle2D((0.0, 0.0), 0.15).to(self.device)
            self.polys = []
            self.c1 = torch.tensor([-0.6, 1.0 / 6.0], device=self.device)
            self.c2 = torch.tensor([-0.6, -1.0 / 6.0], device=self.device)
            self.disk_radius = 0.8 / 6.0
        elif scene_type == "cohomology":
            self.circle = None
            self.polys = [Polygon2D([
                [0.09622504486, 0.66666666666], [0.19245008973, 0.5],
                [0.09622504486, 0.33333333333], [-0.09622504486, 0.33333333333],
                [-0.19245008973, 0.5], [-0.09622504486, 0.66666666666]],
                name="hex_top").to(self.device),
                Polygon2D([
                    [0.09622504486, -0.33333333333], [0.19245008973, -0.5],
                    [0.09622504486, -0.66666666666], [-0.09622504486, -0.66666666666],
                    [-0.19245008973, -0.5], [-0.09622504486, -0.33333333333]],
                    name="hex_bot").to(self.device)]
            self.c1 = torch.tensor([-0.7, 1.0 / 6.0], device=self.device)
            self.c2 = torch.tensor([-0.7, -1.0 / 6.0], device=self.device)
            self.disk_radius = 0.8 / 6.0
        else:
            raise ValueError(f"未知场景 {scene_type}")

        # 场：速度 (2,ny,nx)、浓度 (1,ny,nx)、涡量 (1,ny,nx)
        self.u = torch.zeros((2, self.ny, self.nx), device=self.device)
        self.c = torch.zeros((1, self.ny, self.nx), device=self.device)
        self.omega = torch.zeros((1, self.ny, self.nx), device=self.device)

        self._grid_pts = self._make_grid_points()
        self._init_fields()
        self.step_count = 0
        self.time = 0.0
        if self.verbose:
            print(f"Vortex GPU ({scene_type}): 网格 {self.nx}², 域 {domain_size}, "
                  f"dt={dt}, nvol={nvol}, npath={npath}, n_vpl={n_vpl}, "
                  f"设备={self.device}")

    # ------------------------------------------------------------------ #
    def _make_grid_points(self):
        i = torch.arange(self.nx, device=self.device, dtype=torch.float32)
        j = torch.arange(self.ny, device=self.device, dtype=torch.float32)
        x = (i - (self.nx - 1) / 2.0) * (self.Lx / self.nx)
        y = (j - (self.ny - 1) / 2.0) * (self.Ly / self.ny)
        Y, X = torch.meshgrid(y, x, indexing="ij")
        return torch.stack([X, Y], dim=-1).reshape(-1, 2)

    def _inside_mask(self, pts):
        if self.circle is not None:
            return (pts - self.circle.center.to(pts.device)).norm(dim=-1) < self.circle.radius
        mask = torch.zeros(pts.shape[0], dtype=torch.bool, device=pts.device)
        for p in self.polys:
            mask = mask | p.inside(pts)
        return mask

    def _init_fields(self):
        pts = self._grid_pts
        # 初始速度 = 两圆盘 Biot-Savart（上 +1 下 -1）
        v = disk_biot_savart(pts, [self.c1.cpu().numpy(), self.c2.cpu().numpy()],
                             [+1.0, -1.0], self.disk_radius,
                             self.disk_r_div, self.disk_a_div, chunk=self.chunk)
        self.u[0] = v[:, 0].reshape(self.ny, self.nx)
        self.u[1] = v[:, 1].reshape(self.ny, self.nx)
        # 初始浓度：上盘 +1 下盘 -1
        r1 = (pts - self.c1).norm(dim=-1)
        r2 = (pts - self.c2).norm(dim=-1)
        c = torch.zeros(self.nx * self.ny, device=self.device)
        c[r1 <= self.disk_radius] = 1.0
        c[r2 <= self.disk_radius] = -1.0
        self.c[0] = c.reshape(self.ny, self.nx)
        # 初始涡量 = ∂v/∂x - ∂u/∂y
        self._compute_initial_vorticity()
        self._apply_solid()

    def _compute_initial_vorticity(self):
        u = self.u  # (2, ny, nx)：axis0 = (ux, uy)
        hx = self.Lx / self.nx
        hy = self.Ly / self.ny
        # dv/dx（uy 对 x 求导，axis=1）与 du/dy（ux 对 y 求导，axis=0）
        dvdx = torch.gradient(u[1], spacing=hx, dim=1)[0]
        dudy = torch.gradient(u[0], spacing=hy, dim=0)[0]
        omega = (dvdx - dudy).unsqueeze(0)
        inside = self._inside_mask(self._grid_pts).reshape(self.ny, self.nx)
        omega[:, inside] = 0.0
        self.omega.copy_(omega)

    def _apply_solid(self):
        inside = self._inside_mask(self._grid_pts).reshape(self.ny, self.nx)
        self.u[:, inside] = 0.0
        self.c[:, inside] = 0.0

    # ------------------------------------------------------------------ #
    def _project(self):
        pts = self._grid_pts
        n = pts.shape[0]
        u_field = make_interpolator2d(self.u, self.Lx, self.Ly)

        if self.circle is not None:
            # 圆障碍：复用 karman_gpu 的解析投影
            R_p = self._max_corner_distance(pts)
            vpl_pos, vpl_val = None, None
            if self.n_vpl > 0:
                vpl_pos, vpl_val = vpl_construct_gpu(
                    self.circle, u_field, self.Lx, self.Ly,
                    self.nvol, self.n_vpl, self.vpl_path_length, self.generator)
            out = torch.empty_like(self.u)
            for s in range(0, n, self.chunk):
                sub = pts[s:s + self.chunk]
                proj = project2d_batch(sub, u_field, self.circle,
                                       R_p[s:s + self.chunk], self.Lx, self.Ly,
                                       self.nvol, self.npath, self.generator,
                                       vpl_pos, vpl_val, self.n_vpl,
                                       self.relax, nhop=6, dx=self.Lx / self.nx)
                idx = torch.arange(s, s + sub.shape[0], device=self.device)
                iy = idx // self.nx
                ix = idx % self.nx
                for cc in range(2):
                    out[cc, iy, ix] = proj[:, cc]
            self.u.copy_(out)
        else:
            # 多边形障碍：体积项 + 盒边界项 + 直接边界项 + VPL
            R_p = self._max_corner_distance(pts)
            out = torch.empty_like(self.u)
            vpl_pos, vpl_val = None, None
            if self.n_vpl > 0:
                vpl_pos, vpl_val = polygon_vpl_construct(
                    self.polys, u_field, self.Lx, self.Ly,
                    self.nvol, self.n_vpl, self.vpl_path_length, self.generator)
            for s in range(0, n, self.chunk):
                sub = pts[s:s + self.chunk]
                u_x = u_field(sub)
                ev = volume_term_poly(sub, u_x, u_field, self.polys,
                                      R_p[s:s + self.chunk], self.Lx, self.Ly,
                                      self.nvol, self.generator)
                ea = pseudo_boundary_term_batch(sub, u_x, u_field, self.Lx, self.Ly,
                                                self.npath, self.generator)
                bs = polygon_boundary_term(sub, u_x, self.polys, self.npath,
                                           self.generator)
                bsum = bs
                if vpl_pos is not None:
                    gv = vpl_pos[None, :, :] - sub[:, None, :]
                    gvn = gv.norm(dim=-1).clamp(min=1e-5)
                    gv = gv / (2.0 * math.pi * (gvn * gvn))[..., None]
                    bsum = bsum + (vpl_val[None, :, None] * gv).sum(dim=1) / self.n_vpl
                pg = -(ev + ea + bsum)
                proj = u_x - self.relax * pg
                idx = torch.arange(s, s + sub.shape[0], device=self.device)
                iy = idx // self.nx
                ix = idx % self.nx
                for cc in range(2):
                    out[cc, iy, ix] = proj[:, cc]
            self.u.copy_(out)

    def _max_corner_distance(self, pts):
        return torch.sqrt(((self.hx + pts[:, 0].abs()) ** 2
                           + (self.hy + pts[:, 1].abs()) ** 2))

    # ------------------------------------------------------------------ #
    def step(self):
        dt = self.dt
        pts = self._grid_pts
        u_field = make_interpolator2d(self.u, self.Lx, self.Ly)
        omega_field = make_interpolator2d(self.omega, self.Lx, self.Ly)
        c_field = make_interpolator2d(self.c, self.Lx, self.Ly)

        # 1) 平流涡量 ω（RK3）
        xb = backtrace2d(pts, u_field, dt)
        omega_adv = omega_field(xb).t()          # (1, N)
        self.omega.copy_(omega_adv.reshape(1, self.ny, self.nx))

        # 2) Biot-Savart 重建速度
        u_recon = biot_savart_reconstruct(self.omega[0], pts, self.Lx, self.Ly,
                                          self.w_thresh, self.chunk)
        self.u[0] = u_recon[..., 0]
        self.u[1] = u_recon[..., 1]

        # 3) 障碍内部置固体
        self._apply_solid()

        # 4) 平流浓度 c（RK3，重建后的速度）
        u_field2 = make_interpolator2d(self.u, self.Lx, self.Ly)
        xb = backtrace2d(pts, u_field2, dt)
        c_adv = c_field(xb).t()
        self.c.copy_(c_adv.reshape(1, self.ny, self.nx))
        # 两团场景浓度允许负值，不 clip

        # 5) 投影
        self._project()

        # 6) 障碍内部硬约束清零
        self._apply_solid()

        self.step_count += 1
        self.time += dt

    def run(self, n_steps, save_every=0, out_dir=None, prefix="conc"):
        import os
        if save_every > 0 and out_dir:
            os.makedirs(out_dir, exist_ok=True)
        for _ in range(n_steps):
            self.step()
            if save_every > 0 and self.step_count % save_every == 0 and out_dir:
                path = os.path.join(out_dir, f"{prefix}_{self.step_count:05d}.npy")
                np.save(path, self.c[0].cpu().numpy())
                vpath = os.path.join(out_dir, f"vel_{self.step_count:05d}.npy")
                np.save(vpath, self.u.cpu().numpy())
                if self.verbose:
                    print(f"  t={self.time:.2f} step={self.step_count} 已保存 {path}")
