"""continue_karman_gpu.py —— 从 checkpoint 继续跑卡门涡街（s7 续跑到 t=360）。

用法（GPU 机器）：
    python velmc2024/gpu2d/continue_karman_gpu.py \
        --checkpoint-dir /root/results/karman_s7 --checkpoint-step 12000 \
        --extra-steps 6000 --save-every 100 --out /root/results/karman_s7_ext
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
from velmc2024.gpu2d.run_karman_gpu import render_frame  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=512)
    ap.add_argument("--nu", type=float, default=0.0002)
    ap.add_argument("--u", type=float, default=0.15)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--radius", type=float, default=0.08)
    ap.add_argument("--nvol", type=int, default=300)
    ap.add_argument("--npath", type=int, default=200)
    ap.add_argument("--n-vpl", type=int, default=100)
    ap.add_argument("--relax", type=float, default=0.3)
    ap.add_argument("--umax", type=float, default=3.0)
    ap.add_argument("--diffuse-paths", type=int, default=2)
    ap.add_argument("--proj-iter", type=int, default=1)
    ap.add_argument("--dye-source", type=str, default="cylinder")
    ap.add_argument("--checkpoint-dir", type=str, required=True)
    ap.add_argument("--checkpoint-step", type=int, required=True)
    ap.add_argument("--extra-steps", type=int, default=6000)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    nx, ny = args.grid, args.grid // 2
    solver = KarmanSolverGPU(
        grid_res=(nx, ny), dt=args.dt, viscosity=args.nu,
        obstacle_radius=args.radius, background_velocity=args.u,
        nvol=args.nvol, npath=args.npath, n_vpl=args.n_vpl,
        projection_relax=args.relax, umax_clamp=args.umax,
        diffuse_paths=args.diffuse_paths, perturb_amp=0.0,
        n_proj_iter=args.proj_iter, strip_half_width=-1.0,
        dye_half_width=-1.0, dye_diffusivity=0.0,
        dye_source=args.dye_source, dye_period=0, flip_blend_ratio=-1.0)

    # 加载 checkpoint 状态（conc_(ny,nx) / vel_(2,ny,nx)）
    ck = Path(args.checkpoint_dir)
    s = args.checkpoint_step
    c0 = np.load(ck / f"conc_{s:05d}.npy")
    u0 = np.load(ck / f"vel_{s:05d}.npy")
    solver.c[0].copy_(solver.c.new_tensor(c0))
    solver.u.copy_(solver.u.new_tensor(u0))
    solver.step_count = s
    solver.time = s * args.dt
    print(f"续跑起点: step={s}, t={solver.time}, |u|max={float(solver.u.abs().max()):.3f}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for _ in range(args.extra_steps):
        solver.step()
        if solver.step_count % args.save_every == 0:
            np.save(out_dir / f"conc_{solver.step_count:05d}.npy",
                    solver.c[0].cpu().numpy())
            np.save(out_dir / f"vel_{solver.step_count:05d}.npy",
                    solver.u.cpu().numpy())
    wall = time.perf_counter() - t0
    print(f"续跑 {args.extra_steps} 步, 总耗时 {wall:.1f}s, 平均 {wall/args.extra_steps*1000:.1f}ms/步", flush=True)

    print("渲染 PNG 帧...", flush=True)
    for p in sorted(out_dir.glob("conc_*.npy")):
        q = np.load(p)
        solver.c[0].copy_(solver.c.new_tensor(q))
        step = int(p.stem.split("_")[1])
        vpath = out_dir / f"vel_{step:05d}.npy"
        if vpath.exists():
            solver.u.copy_(solver.u.new_tensor(np.load(vpath)))
        render_frame(solver, out_dir / f"frame_{step:05d}.png", step * args.dt)
    print(f"完成，帧图在 {out_dir}", flush=True)


if __name__ == "__main__":
    main()
