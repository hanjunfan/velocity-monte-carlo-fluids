"""run_karman_gpu.py —— GPU 卡门涡街运行 + 渲染。

用法（在 GPU 机器上）：
    python velmc2024/gpu2d/run_karman_gpu.py --grid 512 --steps 2000 --nu 0.001
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

from velmc2024.gpu2d.karman_gpu import KarmanSolverGPU  # noqa: E402


def render_frame(solver, path: Path, t: float, vel_path=None):
    """渲染浓度场（红色条带绕流形成涡街）+ 涡量叠加。"""
    q = solver.c[0].cpu().numpy()
    u = solver.u.cpu().numpy()
    Lx, Ly = solver.Lx, solver.Ly
    extent = (-Lx / 2, Lx / 2, -Ly / 2, Ly / 2)

    # 涡量 ω = dv/dx - du/dy
    hx, hy = Lx / solver.nx, Ly / solver.ny
    dvdx = np.gradient(u[1], hx, axis=1)
    dudy = np.gradient(u[0], hy, axis=0)
    omega = dvdx - dudy

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), constrained_layout=True)

    # 左：浓度条带
    ax = axes[0]
    im = ax.imshow(q, extent=extent, origin="lower", cmap="RdBu_r",
                   vmin=0, vmax=1.0, interpolation="bilinear")
    th = np.linspace(0, 2 * np.pi, 200)
    cxy = solver.circle.center.cpu().numpy()
    cx, cy = float(cxy[0]), float(cxy[1])
    r = solver.circle.radius
    ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), "k-", lw=2)
    ax.set_title(f"Dye concentration  nu={solver.viscosity}  t={t:.1f}")
    ax.set_xlim(-2, 2); ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax, shrink=0.8)

    # 右：涡量
    ax2 = axes[1]
    omax = np.percentile(np.abs(omega), 99.9)
    im2 = ax2.imshow(omega, extent=extent, origin="lower", cmap="RdBu_r",
                     vmin=-omax, vmax=omax, interpolation="bilinear")
    ax2.plot(cx + r * np.cos(th), cy + r * np.sin(th), "k-", lw=2)
    ax2.set_title(f"Vorticity  t={t:.1f}")
    ax2.set_xlim(-2, 2); ax2.set_ylim(-1, 1)
    ax2.set_aspect("equal")
    fig.colorbar(im2, ax=ax2, shrink=0.8)

    fig.suptitle(f"Karman vortex street (GPU)  Re~{2*r*solver.background_velocity/max(solver.viscosity,1e-12):.0f}  t={t:.2f}")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=512, help="x 方向分辨率；y = x//2")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--nu", type=float, default=0.0025, help="粘性（Re=U·2r/ν）")
    ap.add_argument("--u", type=float, default=1.0, help="来流速度（背景流 U）")
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--nvol", type=int, default=300)
    ap.add_argument("--npath", type=int, default=200)
    ap.add_argument("--n-vpl", type=int, default=100, help="VPL 路径数（多跳 walk-on-boundary）")
    ap.add_argument("--relax", type=float, default=0.15)
    ap.add_argument("--umax", type=float, default=2.5, help="速度钳制上限")
    ap.add_argument("--radius", type=float, default=0.125)
    ap.add_argument("--diffuse-paths", type=int, default=2,
                    help="WoB 扩散每点游走路径数")
    ap.add_argument("--perturb", type=float, default=0.0,
                    help="初始扰动幅度（打破对称触发涡街，建议 0.05）")
    ap.add_argument("--proj-iter", type=int, default=2,
                    help="每步投影迭代次数（Jacobi）")
    ap.add_argument("--strip-width", type=float, default=-1.0,
                    help="染料条带半宽（默认=圆柱半径）")
    ap.add_argument("--dye-width", type=float, default=-1.0,
                    help="染料细线半宽（默认约2网格，细线才能卷成可见螺旋）")
    ap.add_argument("--dye-nu", type=float, default=0.0,
                    help="染料被动标量扩散率（默认0=纯平流，保持细线锐利）")
    ap.add_argument("--dye-source", type=str, default="cylinder", choices=["line", "cylinder"],
                    help="染料来源：cylinder=圆柱表面释放（一缕一缕）; line=入口细线")
    ap.add_argument("--dye-period", type=int, default=0,
                    help="脉冲释放周期（步）：>0 时每N步放一小团染料成离散涡；0=连续")
    ap.add_argument("--flip-blend", type=float, default=-1.0,
                    help="PIC/FLIP 平流：-1=半拉格朗日(默认)；0=PIC；1=纯FLIP；0.95=95%FLIP")
    ap.add_argument("--save-every", type=int, default=-1,
                    help="帧保存间隔（步），-1=自动 steps//20")
    ap.add_argument("--out", type=str, default="results/karman_gpu")
    args = ap.parse_args()

    nx = args.grid
    ny = max(2, nx // 2)
    solver = KarmanSolverGPU(grid_res=(nx, ny), dt=args.dt,
                             viscosity=args.nu, obstacle_radius=args.radius,
                             background_velocity=args.u,
                             nvol=args.nvol, npath=args.npath, n_vpl=args.n_vpl,
                             projection_relax=args.relax, umax_clamp=args.umax,
                             diffuse_paths=args.diffuse_paths,
                             perturb_amp=args.perturb,
                             n_proj_iter=args.proj_iter,
                             strip_half_width=args.strip_width,
                             dye_half_width=args.dye_width,
                             dye_diffusivity=args.dye_nu,
                             dye_source=args.dye_source,
                             dye_period=args.dye_period,
                             flip_blend_ratio=args.flip_blend)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    save_every = args.save_every if args.save_every > 0 else max(1, args.steps // 20)
    t0 = time.perf_counter()
    for _ in range(args.steps):
        solver.step()
        if save_every > 0 and solver.step_count % save_every == 0:
            np.save(out_dir / f"conc_{solver.step_count:05d}.npy",
                    solver.c[0].cpu().numpy())
            np.save(out_dir / f"vel_{solver.step_count:05d}.npy",
                    solver.u.cpu().numpy())
    wall = time.perf_counter() - t0
    print(f"总耗时 {wall:.1f}s, 平均每步 {wall/args.steps*1000:.1f}ms")

    print("渲染 PNG 帧...")
    for p in sorted(out_dir.glob("conc_*.npy")):
        q = np.load(p)
        solver.c[0].copy_(solver.c.new_tensor(q))
        step = int(p.stem.split("_")[1])
        vpath = out_dir / f"vel_{step:05d}.npy"
        if vpath.exists():
            solver.u.copy_(solver.u.new_tensor(np.load(vpath)))
        render_frame(solver, out_dir / f"frame_{step:05d}.png", step * args.dt)
    print(f"完成，帧图在 {out_dir}")


if __name__ == "__main__":
    main()
