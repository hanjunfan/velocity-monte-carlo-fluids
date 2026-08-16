"""strouhal_karman.py —— 卡门涡街 Strouhal 数（Re=250，CPU MC 版速度场）。

方法：下游横向速度 v 时间序列 FFT 找脱落主频 f，St = f*D/U（D=0.25 圆柱直径，U=1 来流）。
注意：CPU MC 版速度场在 t>6 后发散（|u| 到 23），故只用 t<=5.7 的早期段（step<=286）。
"""
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

D = 0.25
U = 1.0
Lx, Ly = 4.0, 2.0
nx, ny = 80, 40
dt = 0.02
step_max = 286  # 只用发散前的早期段

data_dir = "results/karman_fig3_fixed_re250"
files = sorted(glob.glob(f"{data_dir}/vel_*.npy"))
files = [f for f in files if int(os.path.basename(f).split("_")[1].split(".")[0]) <= step_max]
steps = np.array([int(os.path.basename(f).split("_")[1].split(".")[0]) for f in files])
ts = steps * dt
print(f"数据 {len(files)} 个, t {ts.min():.2f}~{ts.max():.2f}")

x = (np.arange(nx) - (nx - 1) / 2) * (Lx / nx)
y = (np.arange(ny) - (ny - 1) / 2) * (Ly / ny)

# 下游探针（圆柱中心 -1.5, r=0.125；下游 x=-1.0..-0.25, y=0.2）
probe_xs = [-1.0, -0.75, -0.5, -0.25]
probe_y = 0.2
ix = [int(np.argmin(np.abs(x - px))) for px in probe_xs]
iy = int(np.argmin(np.abs(y - probe_y)))

V = np.array([np.load(f)[iy, ix, 1] for f in files])  # (nfiles, nprobes)

dt_s = np.median(np.diff(ts))
freqs = np.fft.rfftfreq(len(ts), d=dt_s)
results = []
for k, px in enumerate(probe_xs):
    v = V[:, k] - V[:, k].mean()
    fft = np.abs(np.fft.rfft(v))
    mask = freqs > 0.02
    f_peak = freqs[mask][np.argmax(fft[mask])]
    St = f_peak * D / U
    results.append((px, f_peak, St))
    print(f"probe x={px:+.2f}: f={f_peak:.4f} Hz, St={St:.4f}")

St_vals = [r[2] for r in results]
print(f"\nSt 均值 {np.mean(St_vals):.4f} (理论 Re=250 ≈ 0.2)")

# 画图
fig, axes = plt.subplots(2, 1, figsize=(9, 6))
ax = axes[0]
for k, px in enumerate(probe_xs):
    ax.plot(ts, V[:, k], "o-", label=f"v @ x={px:+.2f}")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("t")
ax.set_ylabel("v")
ax.set_title("Downstream transverse velocity v(t) (Re=250, CPU MC, early stage)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
for k, px in enumerate(probe_xs):
    v = V[:, k] - V[:, k].mean()
    ax.plot(freqs, np.abs(np.fft.rfft(v)), "o-", label=f"x={px:+.2f}")
    f_peak = results[k][1]
    ax.axvline(f_peak, color=f"C{k}", ls="--", alpha=0.6)
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("|FFT(v)|")
ax.set_title("FFT spectrum (dashed = peak)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle(f"Strouhal number St = f*D/U = {np.mean(St_vals):.3f} (D={D}, U={U}; "
             f"theoretical St(Re=250) ~ 0.2)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("results/strouhal_karman.png", dpi=130)
plt.close(fig)
print("已保存 results/strouhal_karman.png")
