"""卡门涡街 Re=120 误差对比：GPU MC (512x256) vs CPU 网格基准 (256x128)。"""
import sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/root/velmc2024")
sys.path.insert(0, str(ROOT))

from velmc2024.gpu2d.karman_gpu import KarmanSolverGPU
from velmc2024.solver.scenes import KarmanScene
from velmc2024.reference.grid_solver import GridFluidSolver

NU = 0.25 / 120.0    # Re = 120
DT = 0.02
STEPS = 1000         # t = 20
SAVE_EVERY = 50

OUT = Path("/root/results/compare_karman_re120")
OUT.mkdir(parents=True, exist_ok=True)

print("初始化 MC (GPU 512x256)...")
mc = KarmanSolverGPU(
    grid_res=(512, 256), domain_size=(4.0, 2.0), dt=DT,
    viscosity=NU, obstacle_center=(-1.5, 0.0), obstacle_radius=0.125,
    background_velocity=1.0,
    nvol=300, npath=200, n_vpl=100, projection_relax=0.15,
    umax_clamp=2.5, diffuse_paths=2, perturb_amp=0.0, n_proj_iter=2,
    dye_source="cylinder")

print("初始化网格基准 (CPU 256x128)...")
scene = KarmanScene(viscosity=NU, grid_res=(256, 128), domain_size=(4.0, 2.0),
                    dt=DT, time_steps=STEPS, obstacle_center=(-1.5, 0.0),
                    obstacle_radius=0.125, background_velocity=1.0)
grid = GridFluidSolver(scene)

# MC 网格点（cell 中心，y 主序 k = j*nx + i，与 c[j,i] ravel 对齐）
nx, ny = 512, 256
Lx, Ly = 4.0, 2.0
xi = (np.arange(nx) - (nx - 1) / 2.0) * (Lx / nx)
yj = (np.arange(ny) - (ny - 1) / 2.0) * (Ly / ny)
X, Y = np.meshgrid(xi, yj, indexing="ij")   # (nx, ny)
pts = np.stack([X.T.ravel(), Y.T.ravel()], axis=1)  # (nx*ny, 2), k=j*nx+i
cx, cy, R = -1.5, 0.0, 0.125
mask = ((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2) > R * R

times, err_c, err_u, maxu = [], [], [], []

def compare(step):
    t = step * DT
    # 浓度
    c_mc = mc.c[0].cpu().numpy().ravel()[mask]
    c_gr = grid.c_cache.bilinear(pts).ravel()[mask]
    # 速度
    u_mc = mc.u.cpu().numpy()            # (2, ny, nx)
    ux = u_mc[0].ravel()[mask]
    uy = u_mc[1].ravel()[mask]
    u_gr = grid.u_cache.bilinear(pts).reshape(-1, 2)[mask]
    ec = float(np.sqrt(np.mean((c_mc - c_gr) ** 2)))
    eu = float(np.sqrt(np.mean((ux - u_gr[:, 0]) ** 2 + (uy - u_gr[:, 1]) ** 2)))
    mu = float(np.sqrt(np.mean(ux ** 2 + uy ** 2)))
    times.append(t); err_c.append(ec); err_u.append(eu); maxu.append(mu)
    print(f"  t={t:5.1f}  浓度RMSE={ec:.4f}  速度RMSE={eu:.4f}  |u|MC={mu:.4f}")

t0 = time.perf_counter()
for k in range(STEPS):
    mc.step()
    grid.step()
    if (k + 1) % SAVE_EVERY == 0:
        step = k + 1
        np.save(OUT / f"mc_conc_{step:05d}.npy", mc.c[0].cpu().numpy())
        np.save(OUT / f"mc_vel_{step:05d}.npy", mc.u.cpu().numpy())
        np.save(OUT / f"grid_conc_{step:05d}.npy", grid.c_cache.q)
        compare(step)

wall = time.perf_counter() - t0
print(f"总耗时 {wall:.1f}s")

# 误差图
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(times, err_c, "o-", label="concentration RMSE")
ax[0].plot(times, err_u, "s-", label="velocity RMSE")
ax[0].set_xlabel("t"); ax[0].set_ylabel("RMSE"); ax[0].grid(alpha=0.3)
ax[0].legend(); ax[0].set_title("MC(512x256) vs grid(256x128), Re=120")
ax[1].plot(times, maxu, "^-", label="|u| MC")
ax[1].set_xlabel("t"); ax[1].set_ylabel("|u|"); ax[1].grid(alpha=0.3)
ax[1].legend(); ax[1].set_title("MC velocity magnitude")
fig.tight_layout()
fig.savefig(OUT / "error.png", dpi=130)
print("已保存", OUT / "error.png")
