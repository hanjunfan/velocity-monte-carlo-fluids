"""compare_smoke3d.py —— 3D 浮力烟：MC 版 vs 确定性网格基准的误差分析。

读 MC 版（results/smoke3d_grid12）和网格基准（results/smoke3d_grid12_mac）的
conc_*.npy，计算浓度 RMSE、烟顶轨迹、总烟量对比。
"""
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MC_DIR = "results/smoke3d_grid12"
GRID_DIR = "results/smoke3d_grid12_mac"
dt = 0.02
h = 3.0 / 12.0
y = (np.arange(12) - (12 - 1) / 2) * h


def load_series(d):
    files = sorted(glob.glob(os.path.join(d, "conc_*.npy")))
    steps = [int(os.path.basename(f).split("_")[1].split(".")[0]) for f in files]
    arrs = [np.load(f) for f in files]
    return steps, arrs


mc_steps, mc = load_series(MC_DIR)
gr_steps, gr = load_series(GRID_DIR)
common = sorted(set(mc_steps) & set(gr_steps))
print(f"公共时间点 {len(common)} 个: {common}")

t = np.array([s * dt for s in common])
rmse = []
mc_top, gr_top, mc_mass, gr_mass = [], [], [], []
for s in common:
    a = mc[mc_steps.index(s)]
    b = gr[gr_steps.index(s)]
    rmse.append(float(np.sqrt(np.mean((a - b) ** 2))))
    for arr, top_list, mass_list in [(a, mc_top, mc_mass), (b, gr_top, gr_mass)]:
        colmax = arr.max(axis=(0, 2))  # 沿 y 的每层峰值
        top = y[np.where(colmax > 0.05)[0].max()] if (colmax > 0.05).any() else y[0]
        top_list.append(float(top))
        mass_list.append(float(arr.sum()))
rmse = np.array(rmse)
mc_top, gr_top = np.array(mc_top), np.array(gr_top)
mc_mass, gr_mass = np.array(mc_mass), np.array(gr_mass)

print("\nstep  t    RMSE     MC烟顶   GRID烟顶  MC烟量   GRID烟量")
for i, s in enumerate(common):
    print(f"{s:5d} {t[i]:4.1f} {rmse[i]:.4f}  {mc_top[i]:+.2f}   {gr_top[i]:+.2f}   "
          f"{mc_mass[i]:7.1f} {gr_mass[i]:7.1f}")

# 画图
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].plot(t, rmse, "o-", color="C0")
axes[0].set_xlabel("t")
axes[0].set_ylabel("concentration RMSE")
axes[0].set_title("Concentration RMSE (MC vs grid)")
axes[0].grid(alpha=0.3)

axes[1].plot(t, mc_top, "o-", label="MC", color="C0")
axes[1].plot(t, gr_top, "s--", label="Grid (collocated)", color="C3")
axes[1].set_xlabel("t")
axes[1].set_ylabel("plume top y")
axes[1].set_title("Plume top (c>0.05 highest y)")
axes[1].legend()
axes[1].grid(alpha=0.3)

axes[2].plot(t, mc_mass, "o-", label="MC", color="C0")
axes[2].plot(t, gr_mass, "s--", label="Grid (collocated)", color="C3")
axes[2].set_xlabel("t")
axes[2].set_ylabel("total smoke sum(c)")
axes[2].set_title("Total smoke mass")
axes[2].legend()
axes[2].grid(alpha=0.3)

fig.suptitle("3D buoyant smoke: MC vs deterministic grid benchmark (grid 12, beta=1.0)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("results/compare_smoke3d_grid.png", dpi=130)
plt.close(fig)
print("\n已保存 results/compare_smoke3d_grid.png")
