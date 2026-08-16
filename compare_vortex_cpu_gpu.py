"""compare_vortex_cpu_gpu.py —— CPU vs GPU 两场景涡量平流结果对比。

读本地 CPU 结果（npy），GPU 结果（质心轨迹表硬编码，来自远程 analyze 输出），
画质心轨迹 x-t、峰值、质量对比图。
"""
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# GPU 结果（远程 /root/results/*_gpu 分析输出，物理坐标，96², L=2.4, dt=0.05）
GPU = {
    "cylinder_collision": {
        # step: (t, pos_x, pos_y, neg_x, neg_y, max, min, mass)
        23:  (1.15, -0.351, 0.181, -0.352, -0.173, 0.990, -0.989, 211.8),
        46:  (2.30, -0.133, 0.255, -0.108, -0.259, 0.912, -0.907, 202.8),
        69:  (3.45, 0.057, 0.334, 0.090, -0.306, 0.837, -0.832, 201.7),
        92:  (4.60, 0.200, 0.298, 0.258, -0.245, 0.758, -0.738, 212.8),
        115: (5.75, 0.432, 0.272, 0.504, -0.163, 0.693, -0.668, 224.8),
        138: (6.90, 0.656, 0.330, 0.753, -0.124, 0.646, -0.612, 233.6),
        161: (8.05, 0.813, 0.387, 0.974, -0.084, 0.598, -0.558, 228.7),
        184: (9.20, 0.937, 0.415, 1.120, -0.094, 0.560, -0.510, 185.2),
        207: (10.35, 1.016, 0.461, np.nan, np.nan, 0.534, -0.258, 149.9),
        230: (11.50, 1.058, 0.549, np.nan, np.nan, 0.511, -0.029, 156.3),
        253: (12.65, 1.082, 0.736, np.nan, np.nan, 0.475, -0.013, 168.2),
        276: (13.80, 1.047, 0.942, np.nan, np.nan, 0.452, -0.011, 170.6),
    },
    "cohomology": {
        23:  (1.15, -0.452, 0.175, -0.458, -0.174, 0.990, -0.991, 213.5),
        46:  (2.30, -0.217, 0.190, -0.246, -0.199, 0.925, -0.922, 234.5),
        69:  (3.45, 0.004, 0.178, -0.058, -0.225, 0.852, -0.854, 223.3),
        92:  (4.60, 0.183, 0.148, 0.105, -0.256, 0.774, -0.790, 214.9),
        115: (5.75, 0.377, 0.114, 0.301, -0.275, 0.710, -0.696, 218.5),
        138: (6.90, 0.582, 0.096, 0.535, -0.301, 0.658, -0.587, 223.3),
        161: (8.05, 0.774, 0.081, 0.765, -0.344, 0.616, -0.535, 225.1),
        184: (9.20, 0.959, 0.078, 0.955, -0.374, 0.576, -0.496, 210.6),
        207: (10.35, 1.080, 0.127, 1.090, -0.424, 0.538, -0.461, 166.0),
        230: (11.50, 1.126, 0.247, 1.144, -0.529, 0.509, -0.427, 122.7),
        253: (12.65, 1.135, 0.375, 1.156, -0.657, 0.494, -0.411, 92.8),
        276: (13.80, 1.135, 0.473, 1.154, -0.745, 0.486, -0.397, 75.8),
    },
}


def cpu_analyze(out_dir, grid=96, domain=2.4, thresh=0.3):
    files = sorted(glob.glob(os.path.join(out_dir, "conc_*.npy")))
    nx = ny = grid
    L = domain
    x = (np.arange(nx) - (nx - 1) / 2) * (L / nx)
    y = (np.arange(ny) - (ny - 1) / 2) * (L / ny)
    X, Y = np.meshgrid(x, y)
    out = {}
    for f in files:
        c = np.load(f)
        step = int(os.path.basename(f).split("_")[1].split(".")[0])
        t = step * 0.05
        pos = c > thresh
        neg = c < -thresh
        pxc = X[pos].mean() if pos.any() else np.nan
        pyc = Y[pos].mean() if pos.any() else np.nan
        nxc = X[neg].mean() if neg.any() else np.nan
        nyc = Y[neg].mean() if neg.any() else np.nan
        out[step] = (t, pxc, pyc, nxc, nyc, c.max(), c.min(), np.abs(c).sum())
    return out


def plot_scene(scene, cpu_dir, out_png):
    cpu = cpu_analyze(cpu_dir)
    gpu = GPU[scene]
    # 对齐时间点
    common = sorted(set(cpu.keys()) & set(gpu.keys()))
    t = np.array([cpu[s][0] for s in common])
    c_px = np.array([cpu[s][1] for s in common])
    g_px = np.array([gpu[s][1] for s in common])
    c_py = np.array([cpu[s][2] for s in common])
    g_py = np.array([gpu[s][2] for s in common])
    c_nx = np.array([cpu[s][3] for s in common])
    g_nx = np.array([gpu[s][3] for s in common])
    c_max = np.array([cpu[s][5] for s in common])
    g_max = np.array([gpu[s][5] for s in common])
    c_mass = np.array([cpu[s][7] for s in common])
    g_mass = np.array([gpu[s][7] for s in common])

    title = "Cylinder Collision" if scene == "cylinder_collision" else "Cohomology (hex gap)"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    # 左上：正团 x-t
    ax = axes[0, 0]
    ax.plot(t, c_px, "o-", label="CPU pos x", color="C0")
    ax.plot(t, g_px, "s--", label="GPU pos x", color="C0", alpha=0.6)
    ax.plot(t, c_nx, "o-", label="CPU neg x", color="C3")
    ax.plot(t, g_nx, "s--", label="GPU neg x", color="C3", alpha=0.6)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("t"); ax.set_ylabel("centroid x")
    ax.set_title("Centroid x vs time")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    # 右上：正团 y-t
    ax = axes[0, 1]
    ax.plot(t, c_py, "o-", label="CPU pos y", color="C0")
    ax.plot(t, g_py, "s--", label="GPU pos y", color="C0", alpha=0.6)
    ax.set_xlabel("t"); ax.set_ylabel("centroid y")
    ax.set_title("Positive blob centroid y")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    # 左下：峰值
    ax = axes[1, 0]
    ax.plot(t, c_max, "o-", label="CPU peak", color="C0")
    ax.plot(t, g_max, "s--", label="GPU peak", color="C0", alpha=0.6)
    ax.set_xlabel("t"); ax.set_ylabel("peak |c|max")
    ax.set_title("Concentration peak (GPU bilinear dissipates more)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    # 右下：质量
    ax = axes[1, 1]
    ax.plot(t, c_mass, "o-", label="CPU mass", color="C0")
    ax.plot(t, g_mass, "s--", label="GPU mass", color="C0", alpha=0.6)
    ax.set_xlabel("t"); ax.set_ylabel("Σ|c|")
    ax.set_title("Total mass")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle(f"{title}\nCPU (vorticity advection + Catmull-Rom + VPL) vs GPU (PyTorch CUDA)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"saved {out_png}")


if __name__ == "__main__":
    plot_scene("cylinder_collision", "results/cylinder_collision",
               "results/compare_cylinder_cpu_gpu.png")
    plot_scene("cohomology", "results/cohomology_vort",
               "results/compare_cohomology_cpu_gpu.png")
