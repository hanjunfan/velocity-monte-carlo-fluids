"""run_vortex_gpu.py —— GPU 涡量平流两场景运行 + 渲染（对比 CPU 结果）。

用法（在 GPU 机器上）：
    python velmc2024/gpu2d/run_vortex_gpu.py --scene cylinder_collision --grid 96 --steps 280
    python velmc2024/gpu2d/run_vortex_gpu.py --scene cohomology --grid 96 --steps 280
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

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from velmc2024.gpu2d.vortex_gpu import VortexSolverGPU  # noqa: E402


def render_frame(solver, path: Path, t: float):
    """画浓度场（红/蓝两团）+ 障碍轮廓 + 速度场。"""
    q = solver.c[0].cpu().numpy()
    u = solver.u.cpu().numpy()
    L = solver.Lx
    extent = (-L / 2, L / 2, -L / 2, L / 2)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    im = ax.imshow(q, extent=extent, origin="lower", cmap="RdBu_r",
                   vmin=-1.2, vmax=1.2, interpolation="bilinear")

    # 障碍轮廓
    if solver.circle is not None:
        th = np.linspace(0, 2 * np.pi, 200)
        cx, cy = solver.circle.center.cpu().numpy()
        r = solver.circle.radius
        ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), "k-", lw=2)
    else:
        for p in solver.polys:
            v = p.vertices.cpu().numpy()
            ax.plot(np.append(v[:, 0], v[0, 0]), np.append(v[:, 1], v[0, 1]),
                    "k-", lw=2)

    # 速度场（抽样箭头）
    nx, ny = solver.nx, solver.ny
    step = max(1, nx // 12)
    i = np.arange(0, nx, step)
    j = np.arange(0, ny, step)
    X, Y = np.meshgrid((i - (nx - 1) / 2) * (L / nx),
                       (j - (ny - 1) / 2) * (L / ny), indexing="ij")
    U = u[0][np.ix_(j, i)]
    V = u[1][np.ix_(j, i)]
    ax.quiver(X, Y, U, V, color="gray", alpha=0.5, scale=30)

    title = "Cylinder Collision" if solver.scene_type == "cylinder_collision" else "Cohomology (hex gap)"
    ax.set_title(f"{title}  t={t:.1f}  (GPU)")
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=str, default="cylinder_collision",
                    choices=["cylinder_collision", "cohomology"])
    ap.add_argument("--grid", type=int, default=96)
    ap.add_argument("--steps", type=int, default=280)
    ap.add_argument("--nvol", type=int, default=300)
    ap.add_argument("--npath", type=int, default=200)
    ap.add_argument("--n-vpl", type=int, default=100)
    ap.add_argument("--relax", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=-1)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 20

    solver = VortexSolverGPU(scene_type=args.scene, grid_res=(args.grid, args.grid),
                             dt=0.05, time_steps=args.steps,
                             nvol=args.nvol, npath=args.npath, n_vpl=args.n_vpl,
                             projection_relax=args.relax)

    out_dir = ROOT / (args.out or f"results/{args.scene}_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_every = args.save_every if args.save_every > 0 else max(1, args.steps // 12)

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
        render_frame(solver, out_dir / f"frame_{step:05d}.png", step * 0.05)
    print(f"完成，帧图在 {out_dir}")


if __name__ == "__main__":
    main()
