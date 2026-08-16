"""karman_gpu.py —— PyTorch GPU 卡门涡街求解器（论文 Fig 3 / scene 2）。

均匀来流 (1,0) 绕单个圆障碍（中心 (-1.5,0)，半径 0.125），粘性可调（Re 变化）。

每步（算子分裂）：
    1) 平流（RK3 半拉格朗日，速度 + 浓度）
    2) 扩散（高斯卷积近似粘性，σ=√(2νΔt)）
    3) 入流（左侧入口 Dirichlet + 浓度条带）
    4) 投影（MC：体积项 + 圆柱边界项）
    5) 圆柱内部硬约束清零（固体）

2D 投影（论文 §2.3 的 d=2 版本）：
    G = -ln(r)/(2π),  ∇xG = (y-x)/(2π|y-x|²)
    体积项：圆盘内采样 PDF∝1/r，r=R√u，
            ev = (1/N) Σ (2 r̂(r̂·Δu) − Δu) · R²/(2r²)
    圆柱边界项：圆上均匀采样，es = (周长/N) Σ ∇xG · (n·u(y))

与 CPU 版的关键差异（修复）：
    - 体积项采样 r=R√u（PDF∝1/r，正确消 1/r 奇异；旧版 r 均匀导致高方差）
    - 圆柱边界项用 n·u(y)（圆上速度），不乘 relax（无穿透硬约束）
    - 圆柱内部每步硬清零（固体无穿透）
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 几何
# --------------------------------------------------------------------------- #
class Circle2D:
    """圆障碍（卡门涡街圆柱）。"""

    def __init__(self, center, radius: float):
        self.center = torch.as_tensor(center, dtype=torch.float32)
        self.radius = float(radius)
        self.perimeter = 2.0 * math.pi * self.radius

    def to(self, device):
        self.center = self.center.to(device)
        return self

    def sample_boundary(self, n: int, device, generator):
        """圆上均匀采样，返回 (pts (n,2), outward_normals (n,2))。"""
        th = torch.rand(n, device=device, generator=generator) * (2.0 * math.pi)
        nrm = torch.stack([torch.cos(th), torch.sin(th)], dim=-1)
        pts = self.center.to(device) + self.radius * nrm
        return pts, nrm

    def inside(self, pts: torch.Tensor) -> torch.Tensor:
        """pts (...,2) -> 布尔 (...,)。"""
        return (pts - self.center.to(pts.device)).norm(dim=-1) < self.radius


# --------------------------------------------------------------------------- #
# 双线性插值（grid_sample，对齐 3D 版的 n/(n-1) 修正）
# --------------------------------------------------------------------------- #
def make_interpolator2d(grid: torch.Tensor, Lx: float, Ly: float):
    """返回 f(points (M,2) 物理坐标) -> (M,C) 双线性插值。

    grid: (C, ny, nx)；物理域 x∈[-Lx/2,Lx/2], y∈[-Ly/2,Ly/2]。
    align_corners=True 需乘 n/(n-1) 修正，否则每步 ~0.5 像素偏移导致平流持续耗散。
    """
    C, ny, nx = grid.shape
    g = grid.unsqueeze(0)  # (1, C, H, W)
    sx = nx / (nx - 1.0)
    sy = ny / (ny - 1.0)

    def f(points: torch.Tensor) -> torch.Tensor:
        M = points.shape[0]
        coords = points.clone()
        coords[:, 0] = points[:, 0] * (2.0 / Lx) * sx
        coords[:, 1] = points[:, 1] * (2.0 / Ly) * sy
        flow = coords.reshape(1, 1, M, 2)  # (N, H_out, W_out, 2) = (x, y)
        out = F.grid_sample(g, flow, mode="bilinear", align_corners=True,
                            padding_mode="border")
        return out.reshape(C, M).t().contiguous()  # (M, C)

    return f


# --------------------------------------------------------------------------- #
# RK3 反向追踪
# --------------------------------------------------------------------------- #
def backtrace2d(points: torch.Tensor, u_field, dt: float) -> torch.Tensor:
    """RK3 半拉格朗日反向追踪：返回 x_prev (M,2)。"""
    v1 = u_field(points)
    p2 = points - dt * v1
    v2 = u_field(p2)
    p3 = points - dt * (0.75 * v1 + 0.25 * v2)
    v3 = u_field(p3)
    return points - dt * ((1.0 / 6.0) * v1 + (2.0 / 3.0) * v2 + (1.0 / 6.0) * v3)


# --------------------------------------------------------------------------- #
# 高斯扩散（分离卷积，近似粘性 ν：σ=√(2νΔt)）
# --------------------------------------------------------------------------- #
def gaussian_blur2d(field: torch.Tensor, sigma: float) -> torch.Tensor:
    """field (..., ny, nx) -> 高斯模糊（border 填充，分离 1D 卷积）。"""
    if sigma <= 0:
        return field
    r = int(math.ceil(3.0 * sigma))
    x = torch.arange(-r, r + 1, dtype=field.dtype, device=field.device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    kx = k.view(1, 1, 1, -1)   # (1,1,1,W)
    ky = k.view(1, 1, -1, 1)   # (1,1,H,1)
    orig = field.shape
    f = field.reshape(-1, 1, *field.shape[-2:])  # (B,1,ny,nx)
    f = F.pad(f, (r, r, r, r), mode="replicate")
    f = F.conv2d(f, kx, padding=(0, 0))
    f = F.conv2d(f, ky, padding=(0, 0))
    return f.reshape(orig)


# --------------------------------------------------------------------------- #
# WoB 扩散（热方程 walk-on-spheres，无滑移 Dirichlet 边界）
#
# 求解 ∂u/∂t = ν∇²u，固体边界 u=0（无滑移），盒壁 Neumann（反射）。
# Feynman-Kac：u(x,t) = E[u₀(B_t) · 1_{τ>t}]，B 为布朗运动，τ 为首次撞击
# 固体边界的时刻。
#
# 逃逸时间分布（单位圆盘 ν=1,d=1）：
#   S(s)=P(T̃>s)=Σ_k c_k·exp(-α_k² s),  α_k=J₀ 正零点, c_k=2/(α_k J₁(α_k))
# --------------------------------------------------------------------------- #
_ALPHAS = np.array([
    2.404825557696, 5.520078110286, 8.653727912911, 11.791534439014,
    14.930917708488, 18.071063967911, 21.211636629879, 24.352471530749,
    27.49347913204, 30.634606468432, 33.775820213574, 36.917098353664,
    40.058425764628, 43.199791713177, 46.341188371662, 49.482609897398,
    52.624051841115, 55.76551075502, 58.906983926081, 62.048469190227,
    65.189964800207, 68.331469329857, 71.472981603594, 74.614500643702,
    77.756025630388, 80.897555871138, 84.039090776938, 87.180629843641,
    90.32217263721, 93.463718781945, 96.605267950996, 99.746819858681,
    102.888374254195, 106.029930916452, 109.171489649805, 112.313050280495,
    115.454612653667, 118.596176630873, 121.737742087951, 124.879308913233,
    128.020877006008, 131.162446275214, 134.304016638305, 137.445588020284,
    140.587160352854, 143.72873357369, 146.870307625797, 150.011882456955,
    153.153458019228, 156.295034268534, 159.436611164263, 162.578188668947,
    165.719766747955, 168.861345369236, 172.002924503078, 175.144504121903,
    178.286084200074, 181.427664713731, 184.569245640639, 187.710826960049,
])
_C = np.array([
    1.601974696928, -1.064799258422, 0.851399192337, -0.729645239818,
    0.648523614291, -0.589542829305, 0.544180195837, -0.507893630797,
    0.478012497638, -0.452850559173, 0.431283876709, -0.412530689069,
    0.39602818644, -0.381359505512, 0.368208424578, -0.356330138776,
    0.345531779155, -0.335659055539, 0.32658687114, -0.318212584751,
    0.310451080893, -0.303231101259, 0.296492473012, -0.29018398585,
    0.284261745696, -0.278687883502, 0.273429532067, -0.268458007495,
    0.26374814864, -0.259277779706, 0.255027269763, -0.25097916918,
    0.24711790758, -0.243429541402, 0.239901541687, -0.236522614768,
    0.23328254996, -0.230172089599, 0.227182817651, -0.224307063823,
    0.221537820701, -0.218868671873, 0.216293729344, -0.21380757888,
    0.21140523209, -0.209082084313, 0.206833877482, -0.204656667287,
    0.202546794063, -0.200500856915, 0.198515690654, -0.196588345207,
    0.194716067172, -0.192896283281, 0.191126585522, -0.189404717743,
    0.187728563555, -0.186096135392, 0.184505564606, -0.18295509247,
])

_ALPHAS_T = torch.from_numpy(_ALPHAS).double()
_C_T = torch.from_numpy(_C).double()
_INV_TABLE = {}  # device -> torch.Tensor (float32)
_S_LO = 1e-3  # 逃逸时间表下限（s→0 时级数收敛慢，取 1e-3 保证精度）


def _survival(s: torch.Tensor) -> torch.Tensor:
    """单位圆盘逃逸时间生存函数 S(s)，s 可为任意形状 double tensor。"""
    s = s.double().reshape(1, -1)
    a2 = (_ALPHAS_T * _ALPHAS_T).reshape(-1, 1)
    return (_C_T.reshape(-1, 1) * torch.exp(-a2 * s)).sum(dim=0).reshape_as(
        torch.as_tensor(s).double()).reshape(s.shape[1])


def _get_exit_time_inv_table(device, n_table: int = 8193,
                             s_lo: float = _S_LO, s_hi: float = 6.0):
    """反演 CDF 表：u∈[0,1] 均匀网格 -> 逃逸时间 s̃（惰性构建并缓存）。"""
    if device not in _INV_TABLE:
        s_dense = torch.logspace(math.log10(s_lo), math.log10(s_hi),
                                 40001, dtype=torch.float64)
        F_dense = (1.0 - _survival(s_dense)).clamp(min=0.0)
        u = torch.linspace(0.0, 1.0, n_table, dtype=torch.float64)
        idx = torch.searchsorted(F_dense, u, right=False)
        idx = idx.clamp(0, s_dense.numel() - 2)
        f0 = F_dense[idx]
        f1 = F_dense[idx + 1]
        s0 = s_dense[idx]
        s1 = s_dense[idx + 1]
        w = ((u - f0) / (f1 - f0).clamp(min=1e-30)).clamp(0.0, 1.0)
        s = (s0 + w * (s1 - s0)).clamp(min=s_lo, max=s_hi)
        _INV_TABLE[device] = s.float().to(device)
    return _INV_TABLE[device]


def _sample_exit_time_s(u: torch.Tensor, inv_table: torch.Tensor) -> torch.Tensor:
    """u: uniform[0,1] (N,) -> s̃ (N,) 单位圆盘逃逸时间。"""
    n = inv_table.numel() - 1
    f = u.clamp(0.0, 1.0) * n
    i0 = f.floor().long().clamp(0, n - 1)
    w = (f - i0.float()).unsqueeze(1)
    s0 = inv_table[i0].unsqueeze(1)
    s1 = inv_table[(i0 + 1).clamp(max=n)].unsqueeze(1)
    return (s0 * (1.0 - w) + s1 * w).squeeze(1)


def _reflect_box_cylinder(x: torch.Tensor, hx: float, hy: float,
                          center: torch.Tensor, R: float) -> torch.Tensor:
    """把游走点反射回盒内（Neumann 镜像）并推出圆柱（Dirichlet 表面）。"""
    nx_ = x[:, 0].clone()
    ny_ = x[:, 1].clone()
    nx_ = torch.where(nx_ > hx, 2.0 * hx - nx_, nx_)
    nx_ = torch.where(nx_ < -hx, -2.0 * hx - nx_, nx_)
    ny_ = torch.where(ny_ > hy, 2.0 * hy - ny_, ny_)
    ny_ = torch.where(ny_ < -hy, -2.0 * hy - ny_, ny_)
    rc = torch.stack([nx_, ny_], dim=-1) - center
    dr = rc.norm(dim=-1).clamp(min=1e-9)
    push = dr < R
    if push.any():
        new = center + rc * (R / dr.clamp(min=1e-9)).unsqueeze(1)
        nx_ = torch.where(push, new[:, 0], nx_)
        ny_ = torch.where(push, new[:, 1], ny_)
    return torch.stack([nx_, ny_], dim=-1)


def wos_heat_path_endpoints(pts: torch.Tensor, circle, Lx: float, Ly: float,
                            nu: float, dt: float, nx: int, generator,
                            max_hop: int = 64, eps_factor: float = 1e-2):
    """单条 WoS 路径：返回 (终点 xf (N,2), 权重 w (N,))。

    w=1 表示有效终点（插值 u₀），w=0 表示撞上无滑移圆柱（Dirichlet 0）。
    """
    device = pts.device
    N = pts.shape[0]
    hx, hy = Lx / 2.0, Ly / 2.0
    R = circle.radius
    center = circle.center.to(device)
    dx = Lx / nx
    eps = dx * eps_factor
    inv_table = _get_exit_time_inv_table(device)

    x = pts.clone()
    T = torch.full((N,), dt, device=device)
    alive = torch.ones(N, dtype=torch.bool, device=device)
    w = torch.ones(N, device=device)

    for _ in range(max_hop):
        if not alive.any():
            break
        idx = torch.nonzero(alive, as_tuple=False).squeeze(1)
        xa = x[idx]
        Ta = T[idx]
        d_cyl = (xa - center).norm(dim=-1) - R
        d_box = torch.minimum(hx - xa[:, 0].abs(), hy - xa[:, 1].abs())

        # 撞圆柱：Dirichlet 0
        hit_cyl = d_cyl <= eps
        if hit_cyl.any():
            w[idx[hit_cyl]] = 0.0
            alive[idx[hit_cyl]] = False

        # 撞盒壁：Neumann 反射（不消耗时间，镜像回盒内并离壁 ≥2eps 防反复触发）
        hit_box = (~hit_cyl) & (d_box < eps)
        if hit_box.any():
            hb = idx[hit_box]
            xb = _reflect_box_cylinder(xa[hit_box], hx, hy, center, R)
            xb[:, 0] = xb[:, 0].clamp(-hx + 2.0 * eps, hx - 2.0 * eps)
            xb[:, 1] = xb[:, 1].clamp(-hy + 2.0 * eps, hy - 2.0 * eps)
            x[hb] = xb

        # 其余点：采样逃逸时间
        proc = alive.clone()
        proc[idx[hit_box]] = False
        if proc.any():
            pi = torch.nonzero(proc, as_tuple=False).squeeze(1)
            xp = x[pi]
            Tp = T[pi]
            d_cyl = (xp - center).norm(dim=-1) - R
            d_box = torch.minimum(hx - xp[:, 0].abs(), hy - xp[:, 1].abs())
            d = torch.minimum(d_cyl, d_box).clamp(min=eps)
            s_target = nu * Tp / (d * d)
            s_lo = _S_LO
            # s_target 过小：几乎必然不逃逸，直接高斯终点
            quick = s_target <= s_lo
            # 其余：反演采样 s̃，比较 τ 与 T
            slow = ~quick
            if slow.any():
                si = pi[slow]
                u_rnd = torch.rand(si.numel(), device=device, generator=generator)
                s_tilde = _sample_exit_time_s(u_rnd, inv_table)
                tau = (d[slow] * d[slow]) * s_tilde / nu
                escape = tau <= Tp[slow]
                if escape.any():
                    ei = si[escape]
                    th = torch.rand(ei.numel(), device=device, generator=generator) * (2.0 * math.pi)
                    dir_ = torch.stack([torch.cos(th), torch.sin(th)], dim=-1)
                    xnew = x[ei] + d[slow][escape].unsqueeze(1) * dir_
                    T[ei] = T[ei] - tau[escape]
                    x[ei] = _reflect_box_cylinder(xnew, hx, hy, center, R)
                # 未逃逸：高斯终点
                noesc = ~escape
                if noesc.any():
                    ni = si[noesc]
                    g = torch.randn((ni.numel(), 2), device=device, generator=generator)
                    sd = torch.sqrt(2.0 * nu * T[ni])
                    xf = x[ni] + g * sd.unsqueeze(1)
                    alive[ni] = False
                    x[ni] = xf  # 终点存回 x，用于最后插值
            if quick.any():
                qi = pi[quick]
                g = torch.randn((qi.numel(), 2), device=device, generator=generator)
                sd = torch.sqrt(2.0 * nu * T[qi])
                xf = x[qi] + g * sd.unsqueeze(1)
                alive[qi] = False
                x[qi] = xf

    # 循环耗尽仍 alive：高斯终点兜底
    if alive.any():
        ai = torch.nonzero(alive, as_tuple=False).squeeze(1)
        g = torch.randn((ai.numel(), 2), device=device, generator=generator)
        sd = torch.sqrt(2.0 * nu * T[ai])
        x[ai] = x[ai] + g * sd.unsqueeze(1)
    return x, w


def wos_diffuse_heat(field: torch.Tensor, pts: torch.Tensor, circle,
                     Lx: float, Ly: float, nu: float, dt: float,
                     num_paths: int, generator) -> torch.Tensor:
    """热方程 WoB 扩散：field (C,ny,nx) 初始场 u₀ -> u(x,dt) (C,ny,nx)。

    所有标量分量共享同一组游走路径（几何/时间与分量无关）。
    """
    device = field.device
    C, ny, nx = field.shape
    nx_ = nx
    f_interp = make_interpolator2d(field, Lx, Ly)
    acc = torch.zeros((C, pts.shape[0]), device=device)
    for _ in range(max(1, num_paths)):
        xf, w = wos_heat_path_endpoints(pts, circle, Lx, Ly, nu, dt, nx_, generator)
        acc += (f_interp(xf).t() * w.unsqueeze(0))  # (C, N)
    acc = acc / max(1, num_paths)
    return acc.reshape(C, ny, nx)


# --------------------------------------------------------------------------- #
# 2D 投影（批量 MC）
# --------------------------------------------------------------------------- #
def volume_term_batch(points: torch.Tensor, u_x: torch.Tensor, u_field, circle: Circle2D,
                      R_p: torch.Tensor, Lx: float, Ly: float,
                      nvol: int, generator) -> torch.Tensor:
    """体积项 ev (P,2)。对齐 CPU 版：r 均匀采样，权重 R/r，乘子=盒内且非圆柱内。"""
    P = points.shape[0]
    device = points.device
    n_draw = max(1, nvol // 2)
    ur = torch.rand((P, n_draw), device=device, generator=generator)
    r = R_p[:, None] * ur
    th = torch.rand((P, n_draw), device=device, generator=generator) * (2.0 * math.pi)
    r_vec = torch.stack([r * torch.cos(th), r * torch.sin(th)], dim=-1)
    r_vec = torch.cat([r_vec, -r_vec], dim=1)  # antithetic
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
    in_cyl = circle.inside(yf).reshape(P, S)
    mult = (in_box & (~in_cyl)).float()
    return (ev_term * mult[..., None]).sum(dim=1) / max(nvol, 1)


def _dist_to_boundary(pts: torch.Tensor, circle: Circle2D,
                      Lx: float, Ly: float) -> torch.Tensor:
    """pts (P,2) -> 到最近边界（盒壁或圆柱）的距离。"""
    hx, hy = Lx / 2.0, Ly / 2.0
    d_box = torch.minimum(hx - pts[:, 0].abs(), hy - pts[:, 1].abs())
    d_cyl = (pts - circle.center.to(pts.device)).norm(dim=-1) - circle.radius
    return torch.minimum(d_box, d_cyl)


def volume_term_wos(points: torch.Tensor, u_field, circle: Circle2D,
                    Lx: float, Ly: float, nvol: int, nhop: int,
                    dx: float, generator) -> torch.Tensor:
    """WoS 递归体积项：每跳在“到边界距离 d”的局部球内采样，撞边界停止。

    局部球采样把奇异核 1/r 限制在小球内，大幅降低 MC 方差（对比全盒一步采样）。
    ev = (1/nvol) Σ (d/r)·(2 r̂ r̂ᵀ - I)(u(y)-u(x)) · mult
    """
    device = points.device
    P = points.shape[0]
    hx, hy = Lx / 2.0, Ly / 2.0
    center = circle.center.to(device)
    Rc = circle.radius
    eps = dx * 1e-3
    n_draw = max(1, nvol // 2)

    cur = points.clone()
    u_cur = u_field(cur)
    alive = torch.ones(P, dtype=torch.bool, device=device)
    acc = torch.zeros((P, 2), device=device)

    for _ in range(max(1, nhop)):
        if not alive.any():
            break
        d_box = torch.minimum(hx - cur[:, 0].abs(), hy - cur[:, 1].abs())
        d_cyl = (cur - center).norm(dim=-1) - Rc
        d = torch.minimum(d_box, d_cyl)
        alive = alive & (d > eps)

        ur = torch.rand((P, n_draw), device=device, generator=generator)
        r = d.clamp(min=eps)[:, None] * ur
        th = torch.rand((P, n_draw), device=device, generator=generator) * (2.0 * math.pi)
        r_vec = torch.stack([r * torch.cos(th), r * torch.sin(th)], dim=-1)
        r_vec = torch.cat([r_vec, -r_vec], dim=1)
        S = 2 * n_draw
        y = cur[:, None, :] + r_vec
        yf = y.reshape(-1, 2)
        vel_y = u_field(yf).reshape(P, S, 2)
        vel_diff = vel_y - u_cur[:, None, :]
        rr = r_vec.norm(dim=-1).clamp(min=1e-12)
        r_hat = r_vec / rr[..., None]
        dot_ru = (r_hat * vel_diff).sum(dim=-1)
        kernel = 2.0 * dot_ru[..., None] * r_hat - vel_diff
        ev_term = (d.clamp(min=eps)[:, None] / rr)[..., None] * kernel
        in_box = ((yf[:, 0].abs() <= hx) & (yf[:, 1].abs() <= hy)).reshape(P, S)
        in_cyl = ((yf - center).norm(dim=-1) < Rc).reshape(P, S)
        mult = (alive[:, None] & in_box & (~in_cyl)).float()
        acc += (ev_term * mult[..., None]).sum(dim=1) / max(nvol, 1)

        # 跳到球面（alive 点），反射盒壁、推圆柱外
        dir_ = _random_dir(P, device, generator)
        new = cur + d.clamp(min=eps)[:, None] * dir_
        new = _reflect_box_cylinder(new, hx, hy, center, Rc)
        cur = torch.where(alive[:, None], new, cur)
        u_cur = u_field(cur)

    return acc


def vpl_construct_gpu(circle: Circle2D, u_field, Lx: float, Ly: float,
                      nvol: int, num_paths: int, path_length: int,
                      generator) -> tuple:
    """构建 VPL（虚拟点光源，walk-on-boundary 多跳，对齐 CPU project_vpl_construct）。

    单圆柱：射线求交解析 t = -2(origin-c)·d，num_int=1（凸圆）。
    返回 (vpl_pos (M,2), vpl_val (M,))，M = num_paths*(path_length+1)。
    """
    device = circle.center.device
    N = num_paths
    # 源点采样
    spts, snorms = circle.sample_boundary(N, device, generator)
    source_vel = u_field(spts)
    # 体积项采样半径（到盒子最远角）
    R_s = torch.sqrt(((Lx / 2 + spts[:, 0].abs()) ** 2
                      + (Ly / 2 + spts[:, 1].abs()) ** 2))
    source_terms = volume_term_batch(spts, source_vel, u_field, circle,
                                     R_s, Lx, Ly, nvol, generator) \
        + pseudo_boundary_term_batch(spts, source_vel, u_field, Lx, Ly, nvol, generator)

    # length-0 贡献
    ndot0 = (snorms * (source_vel + 2.0 * source_terms)).sum(-1)
    positions = [spts]
    values = [circle.perimeter * ndot0]

    # 第一跳（length-1）
    d = _random_dir(N, device, generator)
    oc = spts - circle.center.to(device)
    t = -2.0 * (oc * d).sum(-1)
    point_x = spts + t[:, None] * d
    normal_x = (point_x - circle.center.to(device)) / circle.radius
    sign_x = torch.sign((normal_x * (point_x - spts)).sum(-1))
    si_x = sign_x  # num_int = 1（凸圆）
    vel_x = u_field(point_x)
    mult_n5 = circle.perimeter * si_x * (snorms * (source_vel - vel_x)).sum(-1)
    mult_n = circle.perimeter * si_x * 2.0 * (snorms * (source_terms + source_vel)).sum(-1)
    positions.append(point_x)
    values.append(mult_n5 + mult_n)

    # 后续跳
    point_y = point_x
    for i in range(2, path_length + 1):
        d = _random_dir(N, device, generator)
        oc = point_y - circle.center.to(device)
        t = -2.0 * (oc * d).sum(-1)
        point_x = point_y + t[:, None] * d
        normal_x = (point_x - circle.center.to(device)) / circle.radius
        sign_x = torch.sign((normal_x * (point_x - point_y)).sum(-1))
        si_x = sign_x
        mult_n5 = mult_n5 * si_x
        mult_n = mult_n * si_x
        if i == path_length - 1:
            mult_n = mult_n * 0.5
        elif i == path_length:
            mult_n5 = mult_n5 * 0.5
            mult_n = torch.zeros_like(mult_n)
        positions.append(point_x)
        values.append(mult_n5 + mult_n)
        point_y = point_x

    vpl_pos = torch.cat(positions, dim=0)
    vpl_val = torch.cat(values, dim=0)
    return vpl_pos, vpl_val


def _random_dir(n: int, device, generator) -> torch.Tensor:
    th = torch.rand(n, device=device, generator=generator) * (2.0 * math.pi)
    return torch.stack([torch.cos(th), torch.sin(th)], dim=-1)


def sample_box_boundary_2d(n: int, Lx: float, Ly: float, device, generator):
    """盒子边界均匀采样，返回 (pts (n,2), outward_normals (n,2))。"""
    hx, hy = Lx / 2.0, Ly / 2.0
    perim = 2.0 * (Lx + Ly)
    u = torch.rand(n, device=device, generator=generator) * perim
    pts = torch.zeros(n, 2, device=device)
    norms = torch.zeros(n, 2, device=device)
    edges = [
        (2 * hx, lambda t: torch.stack([-hx + t * 2 * hx, torch.full_like(t, -hy)], -1), (0.0, -1.0)),
        (2 * hy, lambda t: torch.stack([torch.full_like(t, hx), -hy + t * 2 * hy], -1), (1.0, 0.0)),
        (2 * hx, lambda t: torch.stack([hx - t * 2 * hx, torch.full_like(t, hy)], -1), (0.0, 1.0)),
        (2 * hy, lambda t: torch.stack([torch.full_like(t, -hx), hy - t * 2 * hy], -1), (-1.0, 0.0)),
    ]
    start = 0.0
    for edge_len, fn, (nx, ny) in edges:
        m = (u >= start) & (u < start + edge_len)
        if m.any():
            t = (u[m] - start) / edge_len
            pts[m] = fn(t)
            norms[m, 0] = nx
            norms[m, 1] = ny
        start += edge_len
    return pts, norms


def pseudo_boundary_term_batch(x: torch.Tensor, x_vel: torch.Tensor, u_field,
                               Lx: float, Ly: float, npsb: int, generator):
    """伪边界项（盒边界积分），对齐 CPU estimate_pseudo_boundary_term。返回 (P,2)。"""
    device = x.device
    bpts, bnorms = sample_box_boundary_2d(npsb, Lx, Ly, device, generator)
    vel_b = u_field(bpts)
    vel_diff = vel_b[None, :, :] - x_vel[:, None, :]
    ndot = (bnorms[None, :, :] * vel_diff).sum(-1)
    rv = bpts[None, :, :] - x[:, None, :]
    rn = rv.norm(dim=-1).clamp(min=1e-5)
    g = rv / (2.0 * math.pi * (rn * rn))[..., None]
    perim = 2.0 * (Lx + Ly)
    return (perim / npsb) * (ndot[..., None] * g).sum(dim=1)


def project2d_batch(points: torch.Tensor, u_field, circle: Circle2D,
                    R_p: torch.Tensor, Lx: float, Ly: float,
                    nvol: int, npath: int, generator,
                    vpl_pos=None, vpl_val=None, n_vpl_paths: int = 0,
                    relax: float = 1.0, nhop: int = 6, dx: float = 0.0078125) -> torch.Tensor:
    """对 points (P,2) 批量投影，返回投影后速度 (P,2)。

    对齐 CPU 版 project_vpl_gather：
        ∇p = -(体积项 + 伪边界项) - (障碍边界项 + VPL)/num_paths
    障碍边界项用 n·u(x)（求值点速度），不是 n·u(y)。
    """
    P = points.shape[0]
    device = points.device
    u_x = u_field(points)                      # (P,2)

    # ---------------- 体积项（一步 antithetic 采样，对齐论文） ---------------- #
    ev = volume_term_batch(points, u_x, u_field, circle, R_p, Lx, Ly, nvol, generator)

    # ---------------- 伪边界项（盒边界 n·{u(y)-u(x)}） ---------------- #
    ea = pseudo_boundary_term_batch(points, u_x, u_field, Lx, Ly, npath, generator)

    # ---------------- 圆柱边界项（直接 n·u(x) + VPL 多跳） ---------------- #
    bpts, bnorms = circle.sample_boundary(npath, device, generator)
    ndot_x = bnorms @ u_x.t()                  # (npath, P)：n_j·u(x_i)
    rv = bpts[None, :, :] - points[:, None, :]
    rn = rv.norm(dim=-1).clamp(min=1e-5)
    g = rv / (2.0 * math.pi * (rn * rn))[..., None]
    es = (circle.perimeter / npath) * (ndot_x.t()[:, :, None] * g).sum(dim=1)

    bsum = es
    if vpl_pos is not None and vpl_val is not None and n_vpl_paths > 0:
        gv = (vpl_pos[None, :, :] - points[:, None, :])
        gvn = gv.norm(dim=-1).clamp(min=1e-5)
        gv = gv / (2.0 * math.pi * (gvn * gvn))[..., None]
        bsum = bsum + (vpl_val[None, :, None] * gv).sum(dim=1) / n_vpl_paths

    pressure_grad = -relax * (ev + ea + bsum)
    return u_x - pressure_grad



# --------------------------------------------------------------------------- #
# 卡门涡街 GPU 求解器
# --------------------------------------------------------------------------- #
class KarmanSolverGPU:
    def __init__(self, grid_res=(512, 256), domain_size=(4.0, 2.0),
                 dt: float = 0.005, viscosity: float = 0.001,
                 obstacle_center=(-1.5, 0.0), obstacle_radius: float = 0.125,
                 background_velocity: float = 1.0,
                 nvol: int = 400, npath: int = 200,
                 n_vpl: int = 100, vpl_path_length: int = 4,
                 projection_relax: float = 0.15,
                 umax_clamp: float = 3.0,
                 diffuse_paths: int = 2,
                 perturb_amp: float = 0.0,
                 nhop: int = 6,
                 n_proj_iter: int = 2,
                 strip_half_width: float = -1.0,
                 dye_half_width: float = -1.0,
                 dye_diffusivity: float = 0.0,
                 dye_source: str = "cylinder",
                 dye_period: int = 0,
                 flip_blend_ratio: float = -1.0,
                 device=None, chunk: int = 4096, verbose: bool = True):
        self.nx, self.ny = int(grid_res[0]), int(grid_res[1])
        self.Lx, self.Ly = float(domain_size[0]), float(domain_size[1])
        self.dt = float(dt)
        self.viscosity = float(viscosity)
        self.background_velocity = float(background_velocity)
        self.nvol = int(nvol)
        self.npath = int(npath)
        self.n_vpl = int(n_vpl)
        self.vpl_path_length = int(vpl_path_length)
        self.relax = float(projection_relax)
        self.umax_clamp = float(umax_clamp)
        self.diffuse_paths = int(diffuse_paths)
        self.perturb_amp = float(perturb_amp)
        self.nhop = int(nhop)
        self.n_proj_iter = int(n_proj_iter)
        self.chunk = int(chunk)
        self.verbose = verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.generator = torch.Generator(device=self.device).manual_seed(0)

        self.circle = Circle2D(obstacle_center, obstacle_radius).to(self.device)
        # 染料条带半宽（默认 = 圆柱半径）
        self.strip_hw = float(strip_half_width) if strip_half_width > 0 else self.circle.radius
        # 染料细线半宽（默认 = 圆柱半径，即整宽 ≈ 障碍物直径）
        if dye_half_width > 0:
            self.dye_hw = float(dye_half_width)
        else:
            self.dye_hw = self.circle.radius
        # 染料被动标量扩散率（默认 0：纯平流示踪，保持细线锐利可卷）
        self.dye_nu = float(dye_diffusivity)
        # 染料来源：cylinder=圆柱表面释放; line=入口细线
        self.dye_source = dye_source
        # 脉冲式释放周期（步）：>0 时每 dye_period 步放一小团（→离散一缕一缕）；0=连续释放
        self.dye_period = int(dye_period)
        # PIC/FLIP 平流：-1=半拉格朗日(默认)；0=PIC；1=纯FLIP；0.95=95%FLIP+5%PIC
        self.flip_blend = float(flip_blend_ratio)
        # 盒子中心 (0,0)，x∈[-Lx/2,Lx/2], y∈[-Ly/2,Ly/2]
        self.hx, self.hy = self.Lx / 2.0, self.Ly / 2.0

        # 速度 (2, ny, nx)：axis0=(ux,uy)
        self.u = torch.zeros((2, self.ny, self.nx), device=self.device)
        # 浓度 (1, ny, nx)
        self.c = torch.zeros((1, self.ny, self.nx), device=self.device)

        self._grid_pts = self._make_grid_points()
        self._init_fields()

        self.step_count = 0
        self.time = 0.0
        if self.flip_blend >= 0:
            self._init_particles()
        if self.verbose:
            Re = 2.0 * obstacle_radius * background_velocity / max(viscosity, 1e-12)
            print(f"Karman GPU: 网格 ({self.nx},{self.ny}), 域 {domain_size}, "
                  f"dt={dt}, ν={viscosity} (Re≈{Re:.0f}), 圆柱 r={obstacle_radius}, "
                  f"nvol={nvol}, npath={npath}, 设备={self.device}")

    # ------------------------------------------------------------------ #
    def _make_grid_points(self):
        nx, ny = self.nx, self.ny
        i = torch.arange(nx, device=self.device, dtype=torch.float32)
        j = torch.arange(ny, device=self.device, dtype=torch.float32)
        x = (i - (nx - 1) / 2.0) * (self.Lx / nx)
        y = (j - (ny - 1) / 2.0) * (self.Ly / ny)
        Y, X = torch.meshgrid(y, x, indexing="ij")  # Y (ny,nx), X (ny,nx)
        return torch.stack([X, Y], dim=-1).reshape(-1, 2)  # (ny*nx, 2)

    def _init_fields(self):
        pts = self._grid_pts
        self.u[0] = self.background_velocity  # 均匀来流 (U, 0)
        self.u[1] = 0.0
        # 初始微小扰动打破对称（触发卡门涡街交替脱落）：
        # 圆柱上游 y 方向速度叠加随机白噪声（无确定空间模式，避免锁定单侧脱落）。
        if self.perturb_amp > 0:
            y = pts[:, 1].reshape(self.ny, self.nx)
            x = pts[:, 0].reshape(self.ny, self.nx)
            mask = (x < self.circle.center[0].item() + 0.5).float()
            noise = torch.randn((self.ny, self.nx), device=self.device,
                                generator=self.generator)
            self.u[1] += self.perturb_amp * noise * mask
        # 浓度：line=入口细线（|y|<=dye_hw）；cylinder=初始为空，靠表面释放
        if self.dye_source == "line":
            dye = pts[:, 1].abs() <= self.dye_hw
            self.c[0].reshape(-1)[dye] = 1.0
        self._apply_solid()

    def _apply_solid(self):
        """无滑移圆柱：内部 + 表面边界层（1 个网格）速度/浓度清零。

        卡门涡街要求无滑移（圆柱表面切向速度=0），边界层才会产生涡量并
        周期性脱落形成涡街；自由滑移（只清内部）不产生涡街。
        """
        pts = self._grid_pts
        d = (pts - self.circle.center.to(pts.device)).norm(dim=-1)
        dx = self.Lx / self.nx
        inside = (d < self.circle.radius + dx).reshape(self.ny, self.nx)
        self.u[:, inside] = 0.0
        self.c[:, inside] = 0.0

    def _apply_inlet(self):
        """左侧入口列重置：速度=(U,0)；line 模式下浓度细线=1。"""
        # 最左列 ix=0
        self.u[0, :, 0] = self.background_velocity
        self.u[1, :, 0] = 0.0
        if self.dye_source == "line":
            dye = self._grid_pts.reshape(self.ny, self.nx, 2)[:, 0, 1].abs() <= self.dye_hw
            self.c[0, :, 0] = torch.where(dye,
                                          torch.tensor(1.0, device=self.device),
                                          torch.tensor(0.0, device=self.device))

    def _emit_dye(self):
        """圆柱上游（前方）释放染料：染料随来流绕过圆柱，边界层交替脱落
        在下游形成一缕一缕的涡街（经典卡门涡街染料可视化）。
        连续模式(dye_period=0)连续释放；脉冲模式(dye_period>0)每周期放一小团。"""
        if self.dye_period > 0 and (self.step_count % self.dye_period) != 0:
            return
        pts = self._grid_pts
        dx = self.Lx / self.nx
        cx = self.circle.center[0].item()
        r = self.circle.radius
        # 圆柱上游贴体一个染块：宽 2*dye_hw × 高 2*dye_hw（dye_hw≈r，整宽≈直径）
        # 染料从前方随来流绕柱，从驻点分成上下两股，再交替脱落。
        band = ((pts[:, 0] <= cx - r - dx) &
                (pts[:, 0] >= cx - r - dx - 2.0 * self.dye_hw) &
                (pts[:, 1].abs() <= self.dye_hw)).reshape(self.ny, self.nx)
        self.c[0][band] = 1.0

    # ------------------------------------------------------------------ #
    # PIC/FLIP 粒子平流
    # ------------------------------------------------------------------ #
    def _init_particles(self):
        """每格 4 个粒子（2D，论文 velocity_fluids_flip 用 4*(Dim-1)=4/格）。"""
        nx, ny = self.nx, self.ny
        ix = torch.arange(nx, device=self.device).float().repeat(ny)      # (ny*nx,)
        iy = torch.arange(ny, device=self.device).float().repeat_interleave(nx)
        base = torch.stack([ix, iy], dim=-1)                              # (ny*nx, 2) 格坐标
        offs = torch.tensor([[-0.25, -0.25], [0.25, -0.25],
                             [-0.25, 0.25], [0.25, 0.25]], device=self.device)
        pos_g = base.unsqueeze(1) + offs.unsqueeze(0)                     # (ny*nx, 4, 2)
        pos_g = pos_g.reshape(-1, 2)
        # 格坐标 -> 物理坐标（与 _make_grid_points 一致：i -> (i-(n-1)/2)*L/n）
        self.particles = torch.stack([
            (pos_g[:, 0] - (nx - 1) / 2.0) * (self.Lx / nx),
            (pos_g[:, 1] - (ny - 1) / 2.0) * (self.Ly / ny),
        ], dim=-1)
        self.particles_v = torch.zeros_like(self.particles)
        self.particles_v[:, 0] = self.background_velocity

    def _advect_particles(self, dt):
        """粒子用网格速度 RK3 反溯平流。"""
        u_field = make_interpolator2d(self.u, self.Lx, self.Ly)
        self.particles = backtrace2d(self.particles, u_field, dt)

    def _p2g(self, pos, val):
        """粒子 -> 网格：双线性散射，返回 (2, ny, nx) 网格速度。"""
        nx, ny = self.nx, self.ny
        fx = pos[:, 0] / (self.Lx / nx) + (nx - 1) / 2.0
        fy = pos[:, 1] / (self.Ly / ny) + (ny - 1) / 2.0
        # backtrace 可能把粒子带到域外（入口/边界），格坐标夹回 [0, n-1]，
        # 否则 tx/ty 变负 -> 插值权重为负 -> wsum 为负 -> 归一化爆炸
        fx = fx.clamp(0.0, float(nx - 1))
        fy = fy.clamp(0.0, float(ny - 1))
        ix0 = torch.floor(fx).long()
        iy0 = torch.floor(fy).long()
        ix1 = torch.clamp(ix0 + 1, 0, nx - 1)
        iy1 = torch.clamp(iy0 + 1, 0, ny - 1)
        tx = (fx - ix0.float()).unsqueeze(1)
        ty = (fy - iy0.float()).unsqueeze(1)
        grid = torch.zeros((2, ny, nx), device=self.device)
        wsum = torch.zeros((ny, nx), device=self.device)

        def scatter(v, w, iy, ix):
            flat = iy * nx + ix
            grid.view(2, -1).index_add_(1, flat, (v * w).t())
            wsum.view(-1).index_add_(0, flat, w.squeeze(1))

        scatter(val, (1 - tx) * (1 - ty), iy0, ix0)
        scatter(val, tx * (1 - ty), iy0, ix1)
        scatter(val, (1 - tx) * ty, iy1, ix0)
        scatter(val, tx * ty, iy1, ix1)
        grid = grid / wsum.unsqueeze(0).clamp(min=1e-12)
        return grid

    def _g2p(self, pos, field):
        """网格 -> 粒子：双线性插值，返回 (N, 2)。"""
        interp = make_interpolator2d(field, self.Lx, self.Ly)
        return interp(pos)

    def _reseed_particles(self):
        """把越界/进入固体的粒子重置；左边界处重置为背景来流速度。"""
        nx, ny = self.nx, self.ny
        # 固体内部粒子：速度清零并沿径向推出（无滑移边界）
        d = (self.particles - self.circle.center.to(self.device)).norm(dim=-1)
        inside = d < self.circle.radius + self.Lx / self.nx
        if inside.any():
            dirs = (self.particles[inside] - self.circle.center.to(self.device))
            dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            self.particles[inside] = self.circle.center.to(self.device) + dirs * (self.circle.radius + self.Lx / self.nx)
            self.particles_v[inside] = 0.0
        x = self.particles[:, 0]
        y = self.particles[:, 1]
        # 右边界出去 -> 从最左列重新注入（周期重播种，模拟连续来流）
        out_right = x > self.hx
        if out_right.any():
            self.particles[out_right, 0] = -self.hx + 0.5 * (self.Lx / nx)
            self.particles_v[out_right, 0] = self.background_velocity
            self.particles_v[out_right, 1] = 0.0
        # 上下越界 -> 反射回域内
        self.particles[:, 1].clamp_(-self.hy + 1e-4, self.hy - 1e-4)
        self.particles[:, 0].clamp_(-self.hx + 1e-4, self.hx - 1e-4)


    def _project(self):
        pts = self._grid_pts
        R_p = self._max_corner_distance(pts)
        # 构建 VPL（多跳 walk-on-boundary，用投影前速度，边界项低方差估计）
        vpl_pos, vpl_val = None, None
        if self.n_vpl > 0:
            u_field0 = make_interpolator2d(self.u, self.Lx, self.Ly)
            vpl_pos, vpl_val = vpl_construct_gpu(
                self.circle, u_field0, self.Lx, self.Ly,
                self.nvol, self.n_vpl, self.vpl_path_length, self.generator)
        n = pts.shape[0]
        # 多次 Jacobi 迭代：每轮用上一轮结果重新估计压力梯度，逐步消除散度
        u_iter = self.u
        for _ in range(max(1, self.n_proj_iter)):
            u_field = make_interpolator2d(u_iter, self.Lx, self.Ly)
            out = torch.empty_like(self.u)
            for s in range(0, n, self.chunk):
                sub = pts[s:s + self.chunk]
                proj = project2d_batch(sub, u_field, self.circle, R_p[s:s + self.chunk],
                                       self.Lx, self.Ly,
                                       self.nvol, self.npath, self.generator,
                                       vpl_pos, vpl_val, self.n_vpl, self.relax,
                                       nhop=self.nhop, dx=self.Lx / self.nx)
                idx = torch.arange(s, s + sub.shape[0], device=self.device)
                iy = idx // self.nx
                ix = idx % self.nx
                for cc in range(2):
                    out[cc, iy, ix] = proj[:, cc]
            u_iter = out
        self.u.copy_(u_iter)

    def _max_corner_distance(self, pts):
        """pts (P,2) -> 体积项采样半径：到盒最远角距离（对齐 CPU 版）。"""
        return torch.sqrt(((self.hx + pts[:, 0].abs()) ** 2
                           + (self.hy + pts[:, 1].abs()) ** 2))

    # ------------------------------------------------------------------ #
    def step(self):
        dt = self.dt
        pts = self._grid_pts
        u_field = make_interpolator2d(self.u, self.Lx, self.Ly)
        c_field = make_interpolator2d(self.c, self.Lx, self.Ly)

        # 1) 平流：PIC/FLIP 粒子平流 或 半拉格朗日 RK3
        if self.flip_blend >= 0:
            self._advect_particles(dt)
            u_new = self._p2g(self.particles, self.particles_v).clone()
            xb = backtrace2d(pts, u_field, dt)
            c_adv = c_field(xb).t()
            c_new = c_adv.reshape(1, self.ny, self.nx).clone()
        else:
            xb = backtrace2d(pts, u_field, dt)          # (N,2)
            u_adv = u_field(xb).t()                     # (2,N)
            c_adv = c_field(xb).t()                     # (1,N)
            u_new = u_adv.reshape(2, self.ny, self.nx).clone()
            c_new = c_adv.reshape(1, self.ny, self.nx).clone()

        # 2) 扩散（粘性）：热方程 WoB（walk-on-spheres），无滑移圆柱 Dirichlet u=0
        #    盒壁 Neumann（反射）。速度用粘度 ν；染料是被动标量，用独立 dye_nu
        #    （默认 0，即纯平流，保持细线清晰可卷）。
        if self.viscosity > 0:
            u_new = wos_diffuse_heat(u_new, pts, self.circle, self.Lx, self.Ly,
                                     self.viscosity, dt, self.diffuse_paths,
                                     self.generator)
        if self.dye_nu > 0:
            c_new = wos_diffuse_heat(c_new, pts, self.circle, self.Lx, self.Ly,
                                     self.dye_nu, dt, self.diffuse_paths,
                                     self.generator)

        self.u.copy_(u_new)
        self.c.copy_(c_new)

        # 3) 入流
        self._apply_inlet()

        # 3b) PIC/FLIP：记录投影前的网格速度（用于粒子速度增量）
        u_preproj = u_new.clone() if self.flip_blend >= 0 else None

        # 4) 投影
        self._project()

        # 4b) PIC/FLIP：投影后更新粒子速度 + 重播种
        if self.flip_blend >= 0:
            g2p_new = self._g2p(self.particles, self.u)
            g2p_old = self._g2p(self.particles, u_preproj)
            pic_v = g2p_new
            flip_v = self.particles_v + (g2p_new - g2p_old)
            self.particles_v = (1.0 - self.flip_blend) * pic_v + self.flip_blend * flip_v
            # 粒子速度钳制：FLIP 增量会累积投影噪声，钳制防发散
            if self.umax_clamp > 0:
                self.particles_v.clamp_(-self.umax_clamp, self.umax_clamp)
            self._reseed_particles()

        # 5) 圆柱内部硬约束清零
        self._apply_solid()

        # 5b) 圆柱表面释放染料（cylinder 模式）
        if self.dye_source == "cylinder":
            self._emit_dye()

        # 6) 速度钳制（防投影正反馈发散）
        if self.umax_clamp > 0:
            mag = self.u.norm(dim=0, keepdim=True)
            if float(mag.max()) > self.umax_clamp:
                scale = (self.umax_clamp / mag.clamp(min=1e-12)).clamp(max=1.0)
                self.u.mul_(scale)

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
                import numpy as np
                np.save(path, self.c[0].cpu().numpy())
                if self.verbose:
                    print(f"  t={self.time:.2f} step={self.step_count} 已保存 {path}")
