# TwoJEPA —— 层级潜空间世界模型：上层想象未来，下层反推动作

[English](README.md) | **中文**

TwoJEPA 是一个面向具身轨迹预测的两层潜空间世界模型：

- **上层（冻结）**：预训练好的 **ThinkJEPA** 预测器。视觉语言模型（VLM）通过逐层 **FiLM** 注入到 JEPA 预测器，从观测的 32 帧**想象出未来 32 帧的隐状态**。
- **下层（从头训练）**：一个轻量的**逆动力学 JEPA**。对每一对相邻帧，输入“当前隐状态”+“（想象出的）下一帧的空间线索”，输出

  ```
  [ 下一隐状态 (256) , 动作码 (32) ]   # 共 288 维
  ```

  32 维动作码再经线性解码为**每关节 3D 姿态残差（156 = 52 关节 × 3）**，累加到上一帧姿态上。滚动 32 步即可还原未来轨迹。因此“动作”就是**在上一帧姿态基础上的残差**，与原始设计一致。

**只训练下层头**，ThinkJEPA 主干与 V-JEPA 编码器全部**冻结**。

---

## 结果（EgoDex，验证集 139 条）

指标在世界坐标系下的 52 关节轨迹上计算（与 ThinkJEPA 完全一致）。

| 方法 | 选中轮次 | ADE ↓ | FDE ↓ | acc@5cm ↑ |
|---|---|---:|---:|---:|
| **TwoJEPA**（冻结上层 + 下层逆动力学头） | 17 | **0.0364** | 0.0856 | **0.761** |
| TwoJEPA（最终） | 40 | 0.0382 | 0.0876 | 0.752 |
| ThinkJEPA 基线（同上层 + 原联合训练轨迹头） | 161 | 0.0663 | **0.0743** | 0.397 |

要点：

- 相比原基线，**ADE −45%**、**acc@5cm +92%**；
- **FDE +15%（变差）**：残差动作在完整 32 步上累加会产生漂移，这是长时序误差累积的预期代价；
- 在**上层预测的未来分布**上训练（阶段二）明显优于只在观测相邻帧上训练（阶段一）。

详见 [`results/summary.md`](results/summary.md)、[`results/metrics.json`](results/metrics.json)、[`results/validation_results.md`](results/validation_results.md)。

---

## 方法

### 数据 / 张量

- 缓存：每条 32 帧观测 + 32 帧未来；冻结 V-JEPA patch latent `[T, 256 patches, 1024]`（tubelet=2，已对齐到逐帧）。
- 姿态：EgoDex `QUERY_TFS` 共 **52 关节**；相机系位置 `[T, 52, 3]`。

### 上层：冻结的 ThinkJEPA（前向世界模型）

`CortexGuidedVideoPredictor`（12 层、384 维、6 头）预测未来 32 帧 latent。VLM 特征按层做四路 FiLM 融合：

```
sig = [s_old, s_new, |s_old − s_new|, s_old ⊙ s_new]
γ, β = MLP(sig);   h ← h · (1 + tanh(g)·γ) + tanh(g)·β
```

### 下层：逆动力学 JEPA（`cache_train/twojepa_head.py`）

```
h_t     = StateProj( mean_patch(z_t) )                 # 1024 → 256，冻结正交投影
g_t     = StateProj( mean_patch(z_t') )                # “未来帧”隐状态
[ĥ, â]  = Predictor( h_t ; FiLM(h_t, g_t) )            # 256 + 32 = 288
Δp̂_t    = W · â                                        # 32 → 156
p̂_t     = p̂_{t−1} + Δp̂_t
```

- **FiLM** 与上层同构（四路融合），但条件换成了 `[当前隐状态, 未来帧隐状态]`，而非 VLM token。
- **空间感知动作通路**：冻结的 patch 投影（`1024→64`）+ 平均池化到 **4×4 网格**，再拼接**未来帧与前一帧的网格差分（运动线索）**送入动作 MLP。这修复了“纯均值池化导致动作损失卡在基线、退化为永远预测 0 动作”的问题。
- **防塌缩**：状态投影冻结（正交），下一状态目标用同一冻结投影作用于真实下一帧。
- **损失**：对下一隐状态与姿态残差分别做“按目标能量归一化”的 MSE：

  ```
  L = λ_h · MSE(ĥ, P(h_GT)) / E‖P(h_GT)‖²
    + λ_a · MSE(Δp̂, Δp_GT) / E‖Δp_GT‖²
  ```

  （两者原始量级相差约 10⁷ 倍，必须归一化。）

### 两阶段训练（主干冻结）

| 阶段 | 作为引导的“未来帧” | 监督 |
|---|---|---|
| 一（epoch 0–9） | 观测窗内的**真实**相邻帧 | 真实下一 latent + 真实姿态残差 |
| 二（epoch 10+） | **上层预测**的未来 latent（下层自由滚动） | 真实未来 latent + 真实姿态残差 |

---

## 仓库结构

```
TwoJEPA/
├── cache_train/
│   ├── twojepa_head.py          # 新增：下层逆动力学 JEPA 头
│   └── thinker_train.py         # ThinkJEPA 训练器 + `--twojepa` 分支
├── scripts/train.sh             # 启动脚本（透传 TwoJEPA 参数）
├── run_twojepa.sh               # 4 卡 EgoDex 训练入口
├── results/
│   ├── summary.md
│   ├── metrics.json
│   ├── validation_results.md
│   └── latent_metric_curves.png
└── docs/method_analysis.html    # 可行性/风险分析（中文）
```

## 环境与训练

TwoJEPA 复用 ThinkJEPA 的训练环境（Python 3.11、PyTorch 2.10+cu128、V-JEPA2）与公开的 EgoDex 因果缓存。由于本仓库只包含 TwoJEPA 相关文件，请把它们放进一个 ThinkJEPA 代码库（提供 `vjepa2/`、数据加载器等）后运行：

```bash
export BUNDLE=/path/to/thinkjepa_iso        # supervision_hdf5/ + cache/ + manifests/
export INIT_PREDICTOR_FROM=/path/to/ThinkJEPA/ckpt_best.pt   # 冻结的上层预测器
GPU_LIST=0,1,2,7 bash run_twojepa.sh
```

主要参数：

- `--twojepa_stage1_epochs`（默认 10）：观测窗热身轮数。
- `--twojepa_hidden`（256）、`--twojepa_action_dim`（32）、`--twojepa_pose_dim`（156）。
- `--twojepa_free_running`（1 = 自回归 latent 滚动）。
- `--freeze_predictor --init_predictor_from <ckpt>` 复用已训练的上层。

## 说明与局限

- 与原 ThinkJEPA 头的对比**不是干净消融**：同时改了动作参数化（残差）并加入了空间动作通路。
- ADE 提升而 FDE 变差——这是残差动作滚动带来的长时序漂移，属于诚实的结果。
- 评测使用“最后观测帧的相机外参”固定跨越整个 horizon（与基线协议一致）。

## 致谢与许可

本项目基于 **ThinkJEPA**（Haichao Zhang 等，东北大学，https://github.com/Hai-chao-Zhang/ThinkJEPA）构建。上层模型、训练流程、V-JEPA2 子树与 EgoDex 数据管线均来自原作者。详见 `LICENSE` 与 `NOTICE`。本仓库新增的贡献是 TwoJEPA 的下层逆动力学头与两阶段训练分支。
