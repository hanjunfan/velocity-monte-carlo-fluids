# 汇报材料使用说明

本目录为项目汇报准备了三份材料，配合使用。

## 一、文件清单

| 文件 | 用途 |
|------|------|
| `report_speech.md` | **5 分钟汇报稿**（对着念），约 1400 字，含配图切换提示 |
| `report.tex` | **成熟汇报文档**（LaTeX），书面严谨版，与稿子内容不同 |
| `prepare_figures.py` | 图片自动准备脚本（从 `results/` 提取并重命名） |
| `report_figs/` | 已准备好的全部图片（复制到 `report.tex` 同目录即可编译） |
| `build/report.pdf` | 已编译好的成品 PDF（10 页，可直接查看） |

## 二、图片来源对照表

`prepare_figures.py` 已自动完成提取，下表说明每张图来自哪个实验：

### 静态图

| 文档中的文件名 | 原始路径（results/ 下） | 内容 |
|---|---|---|
| `fig_projection.png` | `projection_convergence.png` | 投影收敛验证 |
| `fig_karman_3re.png` | 由 `make_new_figures.py` 生成 | 三雷诺数关键帧（Re=2.5/25/120） |
| `fig_error_coho.png` | `compare_cohomology_vort/error.png` | 上同调场景误差 |
| `fig_error_karman.png` | `compare_karman/error.png` | 卡门涡街误差 |
| `fig_error_smoke.png` | `compare_smoke3d_grid.png` | 三维烟误差 |
| `fig_strouhal.png` | `strouhal_karman.png` | Strouhal 数分析 |
| `fig_re250_fix.png` | `karman_re250_vs_v2.png` | Re=250 修复对比 |
| `fig_smoke_oblique_t42.png` | `smoke3d_y06/oblique_t4.2.png` | 三维烟斜视图 t=4.2（**占位，待 GPU 跑完替换**） |
| `fig_smoke_oblique_t104.png` | `smoke3d_y06/oblique_t10.4.png` | 三维烟斜视图 t=10.4（**占位，待 GPU 跑完替换**） |

### 动画帧序列（LaTeX `animate` 包播放）

| 前缀 | 帧数 | 来源 |
|---|---|---|
| `anim_coho_00..11.png` | 12 | `cohomology_wake28/`（两团穿越六边形窄缝） |
| `anim_cyli_00..12.png` | 13 | `cylinder_collision_smoke/`（两团撞圆柱，可选） |
| `anim_smok_00..19.png` | 20 | `smoke3d_y06/`（三维蓝色烟上升） |

### 动图展示方案（重要）

PDF 阅读器（Chrome/Edge/WPS 等）普遍**不支持** PDF 内嵌动画，只有 Adobe Acrobat 能播。
因此文档采用更成熟的方案：

1. **文档内**：用“关键帧拼图”静态展示动图过程（`filmstrip_*.png`，任何阅读器都能看）；
2. **视频内**：直接使用 GIF 文件插入剪辑时间线（`anim_coho.gif`、`anim_smok.gif` 等）。

## 三、编译方法

```bash
# 1. 把 report_figs/ 里的所有文件复制到 report.tex 所在目录
# 2. 用 XeLaTeX 编译（需 MiKTeX / TeX Live，含 ctex、animate 宏包）
xelatex report.tex
xelatex report.tex   # 编译两到三遍，稳定目录和交叉引用
```

本机已安装 MiKTeX，`build/report.pdf` 即为最终成品（10 页，已编译验证）。

## 四、待办事项

1. **三维烟斜视图**：`fig_smoke_oblique_t42.png` 和 `fig_smoke_oblique_t104.png`
   当前是占位图。等远程 GPU 跑完（约 5 小时后），把
   `results/smoke3d_y06/oblique_t4.2.png` 和 `oblique_t10.4.png` 下载回来替换即可，
   然后重新编译一次 `report.tex`。
