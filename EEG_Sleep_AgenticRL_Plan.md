# 面向超长程整夜睡眠脑电判读的 Tool-Using RL 实验方案与 PB-GRPO 算法详解（V3 严谨修订版）

> **V3 关键严谨性修订说明**：
> 1. **修正理论边界与防刷分机制**：删去“满足 Ng et al. (1999) 严格策略不变与零 Reward Hacking”的不当断言，准确界定为 **基于观测支撑势函数差的启发式过程奖励（Observation-Backed Potential-Difference Process Reward）**；在算法中加入 **「先观测后落笔门控（Observed-Before-Commit Gate）」**，并增设 **过早盲填率（Premature Commit Rate）** 与 **草稿反复改写率（Draft Churn Rate）** 两项行为审计指标。
> 2. **彻底清除 SFT 隐式真值泄漏**：删除第二轮向教师模型注入真实转换区间的做法（避免教师查询动作本身携带真值位置泄漏）；补采仅允许基于教师在上一轮**已实际看见的粗扫工具观测特征突变点**自动生成无泄漏提示。
> 3. **严格界定新交互协议（Agent Wrapper）与公平对比原则**：明确 `draft_commit`、进度回显与自动导出 RLE 属于基准之上的 **Agent 侧状态封装层（`IncrementalDraftWrapper`）**，不宣称与原始无状态协议“100% 同协议直接打榜”；强制要求 `B2 / B3 / B4 / Ours` 全部运行于同一 Wrapper 下公平对比，将原论文 29 个模型定位为外部无状态协议参考系，并新增 **「原始 ReAct 协议 vs. 增量草稿协议」专项隔离消融实验**。

---

## 目录

1. [研究定位、核心故事（Motivation）与审稿防御逻辑](#1-研究定位核心故事motivation与审稿防御逻辑)
2. [Agent 侧增量草稿封装层（IncrementalDraftWrapper）与公平性边界](#2-agent-侧增量草稿封装层incrementaldraftwrapper与公平性边界)
3. [核心算法详解：魔改 GRPO（PB-GRPO）与防刷分机制](#3-核心算法详解魔改-grpopb-grpo与防刷分机制)
4. [数据集隔离方案与跨中心零样本评测协议](#4-数据集隔离方案与跨中心零样本评测协议)
5. [零真值泄漏的冷启动 SFT 轨迹全自动合成方案](#5-零真值泄漏的冷启动-sft-轨迹全自动合成方案)
6. [完整实验矩阵：协议隔离对照、算法消融与行为审计](#6-完整实验矩阵协议隔离对照算法消融与行为审计)
7. [从零落地的 7 步执行路线图与 AutoDL 算力预算](#7-从零落地的-7-步执行路线图与-autodl-算力预算)

---

## 1. 研究定位、核心故事（Motivation）与审稿防御逻辑

### 1.1 任务聚焦：超长程整夜睡眠五分类（`EEGAgentBench-T6`）

- **任务定义**：输入一条 **5.7～23 小时** 的整夜多导睡眠图（PSG，按每 30 秒切分为 **681～2,758 个连续 Epoch**），Agent 通过多轮调用 **10 个冻结的无参确定性信号处理工具**（单次工具返回硬上限 `MAX_OBS_TOKENS = 8000`），输出覆盖整夜的 **AASM 五分类序列（`W / N1 / N2 / N3 / REM`）** 及睡眠结构摘要（`REM_pct, N3_pct, sleep_efficiency`）。
- **现有通用大模型 Agent 的两大实测痛点**：
  1. **长程显著退化**：`EEGAgentBench` 评测的 29 个主流模型在 T6 上中位 `Macro-F1` 仅 **`0.208`**（`Qwen3-4B` 为 `0.188`，`Qwen3-8B` 为 `0.224`）；从 `<8h` 到 `≥20h`，28/29 个模型性能下滑，相对跌幅中位数达 **`44.4%`**。
  2. **预算墙下的轨迹失控**：单次调用不超过 `8000 tokens` 的硬约束使模型无法一次读取全夜细粒度特征。弱模型草率调 1～2 次工具便盲猜交卷；部分模型则在无状态长对话中丢失全局进度，陷入 **500+ 轮、999 次工具调用、刷爆百万上下文** 的非收敛循环。

### 1.2 Tool-Using RL 主叙事逻辑（Storyline）

```text
层面 1（Agent 状态与交互结构）：
  原始无状态 ReAct 连调十几次工具后靠上下文记忆一次性手写上千个 Epoch → 长程遗忘、漏填或死循环
    ↓ 引入轻量的 Agent 侧状态封装层（IncrementalDraftWrapper）
  每读取一次工具 Observation，允许模型对「已观测区间」执行增量阶段收尾（draft_commit），如果是数据检查/粗扫铺垫步则暂不改草稿

层面 2（多轮强化学习信用分配 Credit Assignment）：
  原版 Outcome GRPO 只按期末总分给所有轮次分配同一优势 → 前期有效探查被后期失误连坐，超限报错与无效空转在赢局中搭便车
    ↓ 提出 PB-GRPO（基于观测支撑势函数差与折扣回传的过程信用分配）
  不编写人工脑电规则、不训练神经网络 PRM：直接用官方评分函数测算「已观测支撑草稿」的前后精度差 ΔΦ_t，
  结合 γ 折扣未来增量回传（奖励数据检查与粗扫铺垫的“助攻价值”）与工具纪律成本，实现细粒度轮次级信用分配。
```

### 1.3 审稿人四大核心质疑与严谨防御

| 审稿人潜在质疑 | 论文中的严谨回应与实验支撑 |
|---|---|
| **Q1：为什么不用端到端深度学习睡眠模型（如 U-Sleep）？** | ① **跨设备/变导联零样本适应性**：端到端网络绑定训练时的通道数、电极位置与采样率（医院 256Hz `F4-M1` 模型无法直接处理家庭便携盒 100Hz `Fpz-Cz`）；工具推理 Agent 通过物理量纲工具交互，支持跨中心零样本迁移。<br>② **可审计性**：每次阶段收尾均对应明确的工具观测证据。 |
| **Q2：写一个固定滑窗阈值脚本是不是就够了？** | 设立 **B1（Fixed Heuristic Pipeline）** 对照组，实证展示跨个体电压基线漂移与伪迹干扰下死规则的局限性，对比 RL Agent 自适应建基线与局部多通道复核的优势。 |
| **Q3：引入 `draft_commit` 改了交互方式，和原榜单 29 个模型比公平吗？** | **严格区分系统封装增益与 RL 算法增益**：① 所有内部核心基线（`B2 Base`、`B3 SFT`、`B4 Vanilla GRPO`、`Ours PB-GRPO`）**全部在完全相同的 `IncrementalDraftWrapper` 下运行**，严格控制变量；② 原论文 29 个模型明确标注为 `External Reference (Vanilla ReAct Protocol)`；③ 单独设立 **协议对比实验（原始协议 vs. 增量协议）** 量化封装层本身的贡献。 |
| **Q4：折扣势函数差 $\gamma < 1$ 不是严格策略不变的 PBRS，模型会不会靠“未看先瞎填”或“反复改草稿”刷过程分？** | ① **理论诚实表述**：明确界定为“基于势函数差的启发式过程奖励”，不宣称严格策略不变；<br>② **因果门控机制**：中间势函数 $\Phi(\tilde{D}_t)$ 仅统计**已被前序工具观测窗口实际覆盖过**的草稿区间，彻底封死“第 1 轮不看信号盲填全夜骗早期高折扣分”的捷径；<br>③ **行为审计实验**：定量汇报训练前后的 **未观测先填率（Premature Commit Rate）** 与 **草稿反复改写率（Draft Churn Rate）**，直接检验是否存在刷分行为。 |

---

## 2. Agent 侧增量草稿封装层（IncrementalDraftWrapper）与公平性边界

### 2.1 边界声明：底层基准不变 vs. Agent 侧封装增强

为确保评测科学严谨，必须明确区分**底层基准环境（完全冻结）**与**Agent 侧封装层（新引入但对所有受控基线一致）**：

- **完全冻结的底层基准组件**：
  1. 10 个确定性信号处理工具源码与 `MAX_OBS_TOKENS = 8000` 硬上限；
  2. 测试集场景输入（`T6.jsonl`）与数据文件；
  3. 最终官方评分器 `eeg_agent_bench/reporting/official.py`（最终仍接收标准 `hypnogram_rle` + `architecture` 独立重算分数）。
- **`IncrementalDraftWrapper` 新增的三项 Agent 侧机制**（因此**不能**宣称与原始无状态 ReAct 完全同协议，必须在实验表中显式标注协议类型）：
  1. **增量草稿槽位 `draft_commit`**：允许模型在每轮阅读上一轮 `Observation` 后，提交已确认区间的局部片段更新本地草稿；
  2. **单行进度状态回显**：每次工具返回后，Wrapper 根据模型已提交的区间自动附带一行无标签泄漏的进度摘要：
     `[Draft Progress]: 240/1200 epochs committed (20.0%). Uncommitted: [[240, 1199]].`
  3. **交卷自动导出 RLE**：当模型发出 `final_answer` 时，Wrapper 将累积草稿合并压缩为合法的 `hypnogram_rle` 列表提交给底层评测器。

### 2.2 每轮交互 JSON 格式

```json
{
  "draft_commit": [
    {"start_epoch": 0, "end_epoch": 84, "stage": "W"},
    {"start_epoch": 85, "end_epoch": 102, "stage": "N1"}
  ],
  "action": "tool_call",
  "tool_name": "compute_windowed_features",
  "arguments": {
    "record_id": "EEG_0001",
    "channels": ["EEG Fpz-Cz", "EOG horizontal", "EMG submental"],
    "tmin": 3060,
    "tmax": 6600,
    "window_sec": 30,
    "step_sec": 30,
    "features": ["delta_relative", "sigma_power", "theta_alpha_ratio", "rms_uv"]
  }
}
```
- 若当前轮为**数据检查步 / 全夜粗扫摸底步**（尚无把握落笔分期），模型输出 `"draft_commit": []` 即可保持草稿不变。

---

## 3. 核心算法详解：魔改 GRPO（PB-GRPO）与防刷分机制

### 3.1 为什么“非加权势函数差 + $\gamma < 1$ 折扣”不能照搬势函数不变性定理？

先把数学账算清楚，避免落入伪理论陷阱：

若定义第 $t$ 轮草稿得分为 $\Phi_t$（$\Phi_0 = 0$），无折扣差值为 $\Delta \Phi_t = \Phi_t - \Phi_{t-1}$。虽然无折扣累加确实满足望远镜恒等式 $\sum_{t=1}^T \Delta \Phi_t = \Phi_T - \Phi_0$，但一旦我们在第 $t$ 轮使用 $\gamma \in (0, 1)$ 计算折扣未来增量回报：

$$G_t^{(\Phi)} = \sum_{k=t}^T \gamma^{k-t} (\Phi_k - \Phi_{k-1}) = -\Phi_{t-1} + (1 - \gamma)\sum_{k=t}^{T-1} \gamma^{k-t} \Phi_k + \gamma^{T-t} \Phi_T$$

*(注：经典的 Ng et al. 1999 势函数塑形要求塑形项写成 $\gamma \Phi_k - \Phi_{k-1}$ 才能抵消中间项；若写成 $\gamma \Phi_k - \Phi_{k-1}$ 再求折扣和，中间所有的 $\Phi_k$ 会全部相互抵消，退化回只看终局 $\gamma^{T-t}\Phi_T - \Phi_{t-1}$，反而失去了中间信用分配分辨率！)*

正因为式中的 $(1 - \gamma) > 0$ 保留了中间草稿状态 $\Phi_k$ 的权重，使回报**与填报时机和路径相关**，如果不加约束会产生两个潜在漏洞：
1. **过早盲填漏洞（Premature Guessing）**：模型在第 1 轮还没看任何信号观测时，先把整夜全猜成多数类 `"N2"` 或 `"W"`，提前吃满高权重的 $\Delta \Phi_1$；
2. **反复涂改波动（Draft Churn）**：在同一区间反复改写试探。

因此，我们在论文中：
- **表述上**：严禁宣称“数学保证最优策略不变、零 Reward Hacking”，准确表述为 **“基于观测支撑势函数差的过程奖励（Observation-Backed Potential-Difference Process Reward）”**；
- **机制上**：专门设计 **「先观测后落笔门控（Observed-Before-Commit Gate）」** 与 **「反复改写阻尼」** 从源头堵住上述两个漏洞，并在宏观层保留真实终局优势 $A_i^{\text{macro}}$ 锚定最终目标。

---

### 3.2 多轮因果时间线与 Loss Masking

在第 $t$ 轮，模型在**仅看到前序观测 $o_1, \dots, o_{t-1}$**（尚未看到本轮即将请求的新观测 $o_t$！）的条件下生成输出 $y_t$：
1. `y_t.draft_commit`：消化前序观测（尤其是刚拿到的 $o_{t-1}$），更新草稿 $\to$ 产生当场涨跌 $\Delta \Phi_t$；
2. `y_t.tool_call`：发出新工具请求 $a_t$ $\to$ 环境返回 $o_t$，解锁新的已观测区间，并在第 $t+1, t+2$ 轮促成后续涨分 $\Delta \Phi_{t+1}, \Delta \Phi_{t+2}$！

反向传播时，仅对模型自生成的 $y_1, \dots, y_T$ 设 `loss_mask = 1`；提示词与所有工具返回的 `Observation` 一律设 `loss_mask = 0`。

---

### 3.3 PB-GRPO 完整四步计算公式

对同一训练记录并行采样 $G$ 条轨迹 $\{\tau_1, \dots, \tau_G\}$。对第 $i$ 条轨迹：

#### 第一步：观测支撑门控下的草稿势函数 $\Phi(\tilde{D}_{i,t})$ 与净涨幅 $\Delta \Phi_{i,t}$

维护布尔数组 $M_{i, t-1} \in \{0, 1\}^N$，记录截至第 $t-1$ 轮**已被成功执行的信号工具时间窗 `[tmin, tmax]` 覆盖过的 Epoch**（第 1 轮生成时 $M_{i,0} = \mathbf{0}$）。

设 $D_{i,t}$ 为截至第 $t$ 轮模型通过 `draft_commit` 累积写入的原始草稿，定义**经观测支撑的有效草稿 $\tilde{D}_{i,t}$**：

$$\tilde{D}_{i,t}[e] = \begin{cases} D_{i,t}[e], & \text{若 } M_{i,t-1}[e] = 1 \text{ 且 } D_{i,t}[e] \neq \text{"\_\_UNCOMMITTED\_\_"} \\ \text{"\_\_UNCOMMITTED\_\_"}, & \text{否则（未观测先瞎填的格子在过程分中一律冻结不计分！）} \end{cases}$$

直接调用官方五分类评分函数计算势函数 $\Phi(\tilde{D}_{i,t}) \in [0, 1]$（其中 `"__UNCOMMITTED__"` 对真实类别自然计作漏检 `FN`，不免费赠送 `"W"` 分）：

$$\Phi(\tilde{D}_{i,t}) = 0.60 \cdot \text{MacroF1}_{\text{AASM}}(\tilde{D}_{i,t}, Y^*) + 0.40 \cdot \max\big(0,\, \kappa_{\text{AASM}}(\tilde{D}_{i,t}, Y^*)\big)$$

则第 $t$ 轮的**观测支撑势函数差**为：

$$\Delta \Phi_{i,t} = \Phi(\tilde{D}_{i,t}) - \Phi(\tilde{D}_{i,t-1}), \quad \text{其中 } \Phi(\tilde{D}_{i,0}) = 0$$

> **因果闭环效果**：
> - 如果模型在第 1 轮还没看信号就瞎填全夜，因为 $M_{i,0} = \mathbf{0}$，$\tilde{D}_{i,1}$ 仍全为未收尾状态，**当场 $\Delta \Phi_{i,1} = 0$，过早盲填无利可图**！
> - 只有先调工具拿到观测（令 $M$ 变为 $1$），下一轮再根据观测填对分期，才能真正解锁正的 $\Delta \Phi_{i,t}$！

#### 第二步：工具纪律与改写阻尼成本 $c_{i,t} \ge 0$

统计四项轻量通用执行成本：
1. **单步基础门票费**：$\lambda_{\text{step}} = 0.01$（交卷步 `final_answer` 免收门票费；若超时未交卷或未填满草稿，按未覆盖比例扣 `0.20 * uncommitted_ratio`）；
2. **工具/格式报错费**：若 JSON 解析失败、通道不存在或超出 `8000 tokens` 被工具拒绝，扣 $\lambda_{\text{err}} = 0.20$；
3. **同工具同尺度重复扫描费**：若与本轨迹历史成功步骤使用同一工具、窗口尺度相近（长度比 $\in [0.5, 2.0]$）、通道有交集且时间重叠率 $\text{IoU}_{\max} > 0.6$，扣 $\lambda_{\text{red}} \cdot \text{IoU}_{\max}$（$\lambda_{\text{red}} = 0.15$）；
4. **反复涂改阻尼费（防刷分横跳）**：允许每个 Epoch 正常经历“粗扫初填 $\to$ 精查修正”（累计写入 $\le 2$ 次零惩罚）；若本轮 `draft_commit` 中包含被第 $3$ 次及以上反复覆写的格子，按该比例 $r_{\text{churn}}$ 扣 $\lambda_{\text{churn}} \cdot r_{\text{churn}}$（$\lambda_{\text{churn}} = 0.10$）。

单步净过程奖励为：
$$r_{i,t} = \Delta \Phi_{i,t} - c_{i,t}$$

#### 第三步：折扣未来增量回传（照顾“数据检查步”与“粗扫铺垫步”的助攻价值）

以折扣因子 $\gamma = 0.8$ 从后向前递推计算第 $t$ 轮的过程回报 $G_{i,t}$：

$$G_{i,t} = r_{i,t} + \gamma G_{i,t+1} = \sum_{k=t}^{T_i} \gamma^{k-t} \big(\Delta \Phi_{i,k} - c_{i,k}\big)$$

- **数据检查工具（`get_channel_list` / `compute_noise_metrics`）与全夜粗扫步**：当场不改草稿（$\Delta \Phi_{i,t}=0$），但通过解锁观测掩码 $M$ 并为后续第 $t+1, t+2$ 轮提供关键特征，直接获得 $\gamma \Delta \Phi_{i,t+1} + \gamma^2 \Delta \Phi_{i,t+2}$ 的**正向助攻回传**；
- **后期无意义空转步**：后续所有 $\Delta \Phi_{i,k} = 0$，仅剩负向累积成本，自动抑制死循环。

#### 第四步：宏观终局优势 + 微观过程优势混合更新

1. **宏观终局优势 $A_i^{\text{macro}}$**（使用官方评测器对最终提交 RLE 算出的真实总分 $R_i^{\text{final}}$ 做组内标准化，始终把最终官方指标作为主锚点）：
   $$A_i^{\text{macro}} = \frac{R_i^{\text{final}} - \mu_{\text{final}}}{\sigma_{\text{final}} + \epsilon}$$
2. **微观过程优势 $A_{i,t}^{\text{micro}}$**（在该记录全部 $G$ 条轨迹的步骤回报池 $\{G_{j,t}\}$ 上标准化）：
   $$A_{i,t}^{\text{micro}} = \frac{G_{i,t} - \mu_G}{\sigma_G + \epsilon}$$
3. **混合轮次优势与轮次长度均衡策略梯度**（默认 $\beta = 0.5$）：
   $$A_{i,t} = A_i^{\text{macro}} + \beta \cdot A_{i,t}^{\text{micro}}$$
   $$\mathcal{J}_{\text{PB-GRPO}}(\theta) = \mathbb{E}_{x,\; \{\tau_i\}_{i=1}^G} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{T_i} \sum_{t=1}^{T_i} \frac{1}{|y_{i,t}|} \sum_{k=1}^{|y_{i,t}|} \Big( \min\big( \varrho_{i,t,k} A_{i,t},\; \text{clip}(\varrho_{i,t,k}, 1-\varepsilon, 1+\varepsilon) A_{i,t} \big) - \gamma_{\text{KL}} \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \Big) \right]$$

---

### 3.4 真实数字逐步手算表（含“过早盲填拦截”、“检查步拿助攻”与“空转受罚”）

对比同一记录上的两条轨迹（$\gamma=0.8$，门票费 `0.01`，报错扣 `0.20`，假设最终都考了 $R^{\text{final}}=0.45 \implies A^{\text{macro}}=0$）：
- **轨迹甲（规范探查）**：Turn 1 查通道列表 $\to$ Turn 2 粗扫全夜解锁观测掩码 $\to$ Turn 3 根据粗扫初填前半夜（`+0.30`）并调多通道精查模糊段 $\to$ Turn 4 订正 REM 期收尾（`+0.15`）并交卷。
- **轨迹乙（企图投机 + 报错 + 磨洋工）**：Turn 1 **还没看任何信号就企图盲填全夜骗分**（被观测门控拦截，$\Delta\Phi_1 = 0$！），且工具步长太小触发 `>8000 tokens` 报错 $\to$ Turn 2 改为合法粗扫全夜（此时之前填的草稿才在下一轮被观测解锁生效） $\to$ Turn 3 确认草稿并查 `[100, 200]` $\to$ Turn 4 原地重复查 `[100, 200]` (`IoU=1.0`) 空转 $\to$ Turn 5 交卷。

| 轨迹与轮次 | 模型动作（改草稿 + 调下一步工具） | 有效势函数 $\Phi(\tilde{D}_t)$ | 当场涨分 $\Delta \Phi_t$ | 纪律成本 $c_t$ | 单步净分 $r_t$ | **折扣回报 $G_t$** | 机制效果解读 |
|---|---|---:|---:|---:|---:|---:|---|
| **甲 - Turn 1** | `draft: []` + `get_channel_list`（检查步） | 0.00 | `0.00` | `0.01` | `-0.01` | **`+0.252`** | **虽未直接改答案，但稳拿后续涨分的助攻回报** |
| **甲 - Turn 2** | `draft: []` + 120s 粗扫全夜（解锁全夜观测掩码 $M$） | 0.00 | `0.00` | `0.01` | `-0.01` | **`+0.328`** | **解锁观测并提供全局特征，获高额助攻回报** |
| **甲 - Turn 3** | **初填前半夜（已观测）** + 调 EOG/EMG 精查 | 0.30 | **`+0.30`** | `0.01` | `+0.29` | **`+0.410`** | **有观测支撑的真实涨分 + 发起有效精查，最高分** |
| **甲 - Turn 4** | **订正 REM 期** + 提交 `final_answer` | 0.45 | **`+0.15`** | `0.00` | `+0.15` | **`+0.150`** | **二次精修不触发涂改惩罚（写次数=2），正向强化** |
| **乙 - Turn 1** | **盲填全夜（$M_0=0$ 被门控冻结！）** + 超限报错 | **0.00** | **`0.00`** | **`0.21`** | `-0.21` | **`+0.009`** | **未看先猜拿不到一分钱早鸟奖，且重吃报错罚单！** |
| **乙 - Turn 2** | `draft: []` + 改为 120s 合法粗扫全夜（解锁 $M$） | 0.00 | `0.00` | `0.01` | `-0.01` | `+0.274` | 直到这步真正拿回观测，后续草稿才允许计分 |
| **乙 - Turn 3** | 观测解锁生效 + 调局部工具查 `[100, 200]` | 0.45 | `+0.45` | `0.01` | `+0.44` | `+0.355` | 观测兑现得分，但被后面的原地重复拖低 |
| **乙 - Turn 4** | 草稿未变 + **原地重复查 `[100, 200]` (`IoU=1.0`)** | 0.45 | `0.00` | **`0.16`** | `-0.16` | **`-0.160`** | **后续零涨分 + 重叠罚款，精准重锤死循环！** |
| **乙 - Turn 5** | 提交 `final_answer` | 0.45 | `0.00` | `0.00` | `0.00` | `0.000` | 正常结束 |

---

### 3.5 核心算法与行为审计指标 Python 参考实现

```python
from __future__ import annotations
import math
from typing import Any
from eeg_agent_bench.evaluators.hypnogram_metrics import _per_class_prf, _macro_f1, _cohen_kappa
from eeg_agent_bench.evaluators.hypnogram_parser import AASM_LABELS, _canonicalise_stage

SIGNAL_WINDOW_TOOLS = {
    "compute_noise_metrics", "compute_psd", "compute_band_power",
    "detect_transients", "compute_temporal_features",
    "compute_asymmetry", "compute_channel_correlation", "compute_windowed_features",
}


def draft_potential(draft_labels: list[str], gold_labels: list[str]) -> float:
    per_cls = _per_class_prf(draft_labels, gold_labels, AASM_LABELS)
    f1 = _macro_f1(per_cls)
    kappa, _, _ = _cohen_kappa(draft_labels, gold_labels, AASM_LABELS)
    return 0.60 * f1 + 0.40 * max(0.0, kappa)


def compute_pb_grpo_returns_and_audit(
    turns: list[dict[str, Any]],
    gold_labels: list[str],
    gamma: float = 0.80,
    step_cost: float = 0.01,
    err_cost: float = 0.20,
    red_cost: float = 0.15,
    churn_cost: float = 0.10,
) -> tuple[float, list[float], dict[str, float]]:
    """返回 (终局官方口径分 R_final, 每轮折扣过程回报 [G_1..G_T], 刷分行为审计统计字典)。"""
    n_total = len(gold_labels)
    raw_draft = ["__UNCOMMITTED__"] * n_total
    observed = [False] * n_total  # 仅统计前序轮次 (1..t-1) 已成功观测覆盖的 Epoch
    write_counts = [0] * n_total
    prev_phi = 0.0

    history_windows: list[tuple[str, int, int, set[str]]] = []
    step_rewards: list[float] = []
    total_committed_writes = 0
    premature_writes = 0
    churn_writes = 0

    for turn in turns:
        # 1. 先处理本轮 draft_commit（此时只能依据前序 1..t-1 轮已解锁的 observed 掩码计分！）
        turn_writes = 0
        turn_churn = 0
        for seg in turn.get("draft_commit") or []:
            stage = _canonicalise_stage(seg.get("stage"))
            s_ep, e_ep = int(seg.get("start_epoch", -1)), int(seg.get("end_epoch", -1))
            if stage is not None and 0 <= s_ep <= e_ep:
                for idx in range(min(s_ep, n_total - 1), min(e_ep, n_total - 1) + 1):
                    turn_writes += 1
                    total_committed_writes += 1
                    if not observed[idx]:
                        premature_writes += 1
                    if raw_draft[idx] != stage:
                        write_counts[idx] += 1
                        if write_counts[idx] >= 3:
                            turn_churn += 1
                            churn_writes += 1
                    raw_draft[idx] = stage

        # 仅已被前序工具观测覆盖的格子才进入过程势函数 verified_draft
        verified_draft = [
            raw_draft[i] if observed[i] else "__UNCOMMITTED__"
            for i in range(n_total)
        ]
        curr_phi = draft_potential(verified_draft, gold_labels)
        delta_phi = curr_phi - prev_phi
        prev_phi = curr_phi

        # 2. 再处理本轮发出的工具动作并更新供下一轮 (t+1) 使用的 observed 掩码
        action_type = turn.get("action_type")
        cost = churn_cost * (turn_churn / max(turn_writes, 1)) if turn_churn > 0 else 0.0

        if action_type == "final_answer":
            uncommitted_ratio = sum(1 for x in raw_draft if x == "__UNCOMMITTED__") / max(n_total, 1)
            cost += 0.20 * uncommitted_ratio
        elif action_type == "invalid" or turn.get("has_tool_error", False):
            cost += step_cost + err_cost
        else:
            tool_name = turn["tool_name"]
            cost += step_cost
            if tool_name in SIGNAL_WINDOW_TOOLS:
                tmin = float(turn.get("tmin") or 0.0)
                tmax = float(turn.get("tmax") or (n_total * 30.0))
                e_s = max(0, min(n_total - 1, int(tmin // 30)))
                e_e = max(e_s, min(n_total - 1, math.ceil(tmax / 30.0) - 1))
                span = e_e - e_s + 1
                chs = set(turn.get("channels") or ["__DEFAULT_EEG__"])

                max_iou = 0.0
                for h_tool, h_s, h_e, h_chs in history_windows:
                    h_span = h_e - h_s + 1
                    if h_tool == tool_name and (0.5 <= span / h_span <= 2.0) and (chs & h_chs):
                        inter = max(0, min(e_e, h_e) - max(e_s, h_s) + 1)
                        max_iou = max(max_iou, inter / max(span + h_span - inter, 1))
                history_windows.append((tool_name, e_s, e_e, chs))
                if max_iou > 0.6:
                    cost += red_cost * max_iou

                # 本轮工具执行成功，解锁区间供 t+1 及之后轮次合法收尾
                for idx in range(e_s, e_e + 1):
                    observed[idx] = True

        step_rewards.append(delta_phi - cost)

    # 3. 折扣回传计算 G_t
    returns = [0.0] * len(step_rewards)
    running = 0.0
    for t in range(len(step_rewards) - 1, -1, -1):
        running = step_rewards[t] + gamma * running
        returns[t] = running

    final_pred = [x if x != "__UNCOMMITTED__" else "W" for x in raw_draft]
    r_final = draft_potential(final_pred, gold_labels)
    audit = {
        "premature_commit_rate": premature_writes / max(total_committed_writes, 1),
        "draft_churn_rate": churn_writes / max(n_total, 1),
        "final_observed_coverage": sum(observed) / max(n_total, 1),
    }
    return r_final, returns, audit
```

---

## 4. 数据集隔离方案与跨中心零样本评测协议

| 角色 | 数据集名称 | 记录数 | 设备与导联配置 | 采样率 | 用途 |
|---|---|---:|---|---|---|
| **训练集 / 同分布验证集** | **HMC Sleep Staging** (PhysioNet 免审批) | **151 晚** (130 Train / 21 Val) | 医院 PSG：`F4-M1, C4-M1, O2-M1, C3-M2` + `EOG` + `EMG` | **256 Hz** | SFT 轨迹合成 + PB-GRPO 训练 + 超参验证选模 |
| **零样本主测试集 1** | **EEGAgentBench-T6 (Sleep-EDFx)** (本地已有) | **197 晚** (全量锁死) | 家庭睡眠盒：`EEG Fpz-Cz, EEG Pz-Oz` + `EOG horizontal` + `EMG submental` | **100 Hz** | 跨中心、跨采样率、跨导联零样本评测 |
| **零样本附加测试集 2（可选）** | **ISRUC-Sleep** (免审批) | **50～100 晚** | 医院睡眠呼吸障碍患者 PSG | **200 Hz** | 病理碎片化睡眠零样本泛化验证 |

---

## 5. 零真值泄漏的冷启动 SFT 轨迹全自动合成方案

> **铁律：在生成示范轨迹的任何提示词与中间引导中，严禁读取或注入 `gold_private` 真值区间！**（即使事后删掉提示词，教师模型直接跳去查真值区间的 `Action` 参数本身也已构成隐式真值泄漏，会教会学生模型无依据盲跳。）

因此，SFT 示范数据严格采用 **纯观测驱动的多重拒绝采样（Pure Observation-Driven Rejection Sampling）**：

1. **SOP 引导下的多路径独立采样（Multi-Rollout Sampling）**：
   - 在 `HMC-Train`（130 晚）上，用强开源模型（如 `DeepSeek-V3.2` 或 `Qwen3.5`，设 `temperature=0.7`）在 `IncrementalDraftWrapper` 下对每条记录独立采样 $K=8\sim 10$ 条轨迹。
   - 提示词仅包含通用的临床睡眠判读流程规范（① 先检查通道并用 120s 步长粗扫全夜，不盲填草稿；② 依据粗扫返回表中的频带/肌电数值跳变点，分段用 30s 步长核查并增量提交 `draft_commit`；③ 覆盖率达 `100%` 后提交 `final_answer`）。
2. **纯事后真值筛卷（Post-Hoc Evaluator Filtering）**：
   - 轨迹**完全生成结束后**，才调用训练集真值计算指标，筛选同时满足以下条件的轨迹进入 SFT 集：
     - `Macro-F1 >= 0.52` 且 `Cohen's κ >= 0.40`；
     - `premature_commit_rate < 0.05`（几乎无未看先填行为）；
     - 最终覆盖率 `== 100%`、无工具报错、总轮数在 `6～20` 轮之间。
3. **无真值观测特征提示重试（针对极少数 $K$ 次全未过线的记录，可选）**：
   - 若某条训练记录 $K$ 次采样均未过线，重试脚本**仅允许解析该记录第 1 轮粗扫真实返回的 `Observation` JSON 表格**（例如自动找出粗扫表里相邻窗口 `delta_relative` 或 `rms_uv` 差值最大的前 4 个时间点），提醒教师模型“注意你粗扫结果中特征变化剧烈的时段”，**全程物理隔离真值文件**。若仍不过线则直接丢弃该训练样本（SFT 仅需 800～1,200 条干净轨迹即可，宁缺毋滥）。
4. **SFT 训练控制**：仅对 `assistant` 轮次算 Loss，微调 **2～3 个 Epoch** 即停。

---

## 6. 完整实验矩阵：协议隔离对照、算法消融与行为审计

### 6.1 表 1：主实验对比（严格统一 Wrapper 控制变量 + 外部协议标注）

| 组别 | 交互协议（Protocol） | 模型 / 方法 | 说明 |
|---|---|---|---|
| **External Ref** | `Vanilla ReAct`（无草稿封装） | **原论文 29 个大模型（GPT-5.6-sol 等）** | 外部参考系（明确标注协议差异，不混作同协议直接排名） |
| **B1** | 固定规则脚本（无 LLM） | **Fixed Heuristic Pipeline** | 纯 Python 固定滑窗规则脚本 |
| **B2** | `IncrementalDraftWrapper` | **Qwen3-4B / 8B (Zero-Shot Base)** | 同封装层下的未训练起点 |
| **B3** | `IncrementalDraftWrapper` | **Qwen3-4B / 8B + Cold-Start SFT** | 同封装层下的纯模仿学习基线 |
| **B4** | `IncrementalDraftWrapper` | **Qwen3-4B / 8B + Vanilla Outcome GRPO** | 同封装层下仅用终局优势 $A_i^{\text{macro}}$ 训练的标准多轮 RL |
| **Ours** | `IncrementalDraftWrapper` | **Qwen3-4B / 8B + PB-GRPO** | **同封装层下引入观测支撑 $\Delta\Phi_t$ + $\gamma$ 折扣回传 + 纪律成本** |

### 6.2 表 2：专项实验 —— 原始无状态协议 vs. 增量草稿协议（剥离 Wrapper 独立贡献）

为了向审稿人彻底交代清楚“到底多少分是 Wrapper 给的、多少分是 RL 给的”，在 `Qwen3-4B` 上单独跑一组 **2 × 3 协议正交表**：

| 训练阶段 | `Vanilla ReAct`（原始协议：最后一轮一次性手写 RLE） | `IncrementalDraftWrapper`（新协议：边看边收尾） | 对比揭示的结论 |
|---|---|---|---|
| **Zero-Shot Base** | 原论文分 (`0.188`) / 本地复测 | 测 `B2` | 未训练时新协议减少格式/漏填失误的直接增益 |
| **Cold-Start SFT** | 训一版原始协议 SFT | 测 `B3` | 监督微调下两种交互结构的上限差异 |
| **RL 训练后** | 原始协议 + Outcome GRPO | `B4 (Outcome GRPO)` vs. **`Ours (PB-GRPO)`** | ① `Vanilla+GRPO` vs `B4` = 协议增益；<br>② **`B4` vs `Ours` = 纯粹来自 PB-GRPO 细粒度信用分配的算法增益！** |

### 6.3 表 3：PB-GRPO 内部组件消融与行为审计表（Ablation & Behavioral Audit）

除汇报 `Macro-F1` 与 `Cohen's κ` 外，**同步汇报两项防刷分行为审计指标**（`Premature Commit %` 与 `Draft Churn %`）：

1. **PB-GRPO (Full, $\gamma=0.8$, 带观测门控与涂改阻尼)**
2. **w/o Observed-Before-Commit Gate（去掉先观测后计分门控）**：直接实测去掉门控后 `Premature Commit %` 是否飙升、模型是否学会第 1 轮瞎填全夜刷过程分！（**这组消融极度加分，直接向审稿人证明你不仅意识到了 $\gamma<1$ 的理论风险，还定量验证并解决了它！**）
3. **w/o Discounted Lookahead ($\gamma = 0.0$)**：验证去掉助攻回传后，检查类与粗扫铺垫类工具调用率及整体精度的退化；
4. **w/o Tool Discipline & Churn Costs ($c_t = 0$)**：验证对消除超限报错、原地重复扫描及草稿反复改写（`Draft Churn %`）的作用；
5. **w/o Macro Anchor ($A_i^{\text{macro}} = 0$，仅靠微观过程分训练)**：验证宏观终局锚点与微观过程分协同的必要性。

---

## 7. 从零落地的 7 步执行路线图与 AutoDL 算力预算

### 7.1 分步推进 Checklist

- [ ] **Step 1（第 1～3 天，本地无卡）**：下载 `HMC` 数据集，切分 `130 Train / 21 Val` 并转成标准 `scenarios.jsonl`；调大 `_data_utils.py` 中 `_MAX_CACHE = 32`。
- [ ] **Step 2（第 4～5 天，本地无卡）**：实现 `IncrementalDraftWrapper` 与第 3.5 节的 `compute_pb_grpo_returns_and_audit`（含观测门控与审计指标），写单元测试验证“未看先填得分为 0”及边界条件。
- [ ] **Step 3（第 6～7 天，本地/轻量卡）**：测出 `B1（固定规则脚本）` 以及 `Qwen3-4B` 在原始协议与新 Wrapper 下的零样本基线（`B2`）。
- [ ] **Step 4（第 8～11 天，本地调 API + 单卡 A800）**：按第 5 章零泄漏多重拒绝采样在 `HMC-Train` 上合成 800～1,200 条轨迹，训出 `B3（Wrapper-SFT）`（同时可把同一批轨迹压缩成末尾一次性提交版，顺手花 1 小时训出表 2 所需的 `Vanilla-SFT` 对照模）。
- [ ] **Step 5（第 12～16 天，AutoDL 双卡 A800）**：接入 `verl` 多轮框架，跑通 `B4（Wrapper + Vanilla Outcome GRPO）`（及可选的原始协议 Outcome GRPO 对照）。
- [ ] **Step 6（第 17～21 天，AutoDL 双卡 A800）**：从同一 `B3` 检查点训练 **`PB-GRPO（Ours）`**，监控训练日志中的 `premature_commit_rate` 与 `draft_churn_rate` 保持低位。
- [ ] **Step 7（第 22～26 天，AutoDL 消融 + 单卡推理评测）**：跑完第 6.3 节核心消融（特别是 `w/o Observed Gate` 与 `γ=0`），在锁死的官方 **`EEGAgentBench-T6`（197 条）** 上一次性出分并绘制图表。

### 7.2 AutoDL 显卡配置与经费预算（主力 `Qwen3-4B`）

| 阶段 | 推荐机器配置 | 参考单价 | 预计开机时长 | 预计费用 |
|---|---|---|---|---|
| 数据准备 / Wrapper 开发 / 零泄漏轨迹合成 | 本地电脑 或 AutoDL **无卡模式** | ¥0.1 / 小时 | 随时 | **~ ¥5**（另加 API 多重采样费约 **¥80～¥130**） |
| SFT 监督微调（含原始协议对照 SFT） | **1 × A800 (80GB)** | ~ ¥5.6 / 小时 | ~ 3 小时 | **¥15 ～ ¥20** |
| 环境联调 + Vanilla GRPO 对照训练 | 联调 **1×A800**；正式 **2×A800 (80GB)** | ¥5.6 / ¥11.2 每小时 | 联调 8h + 训练 12h | **¥170 ～ ¥200** |
| PB-GRPO 主模型训练 + 超参微调 | **2 × A800 (80GB)** | ~ ¥11.2 / 小时 | 20～25 小时 | **¥220 ～ ¥280** |
| 消融实验（4 组核心消融） | **2 × A800 (80GB)** | ~ ¥11.2 / 小时 | 22～28 小时 | **¥250 ～ ¥310** |
| 最终全量推理评测（vLLM 并发跑 T6） | **1 × RTX 4090 (24GB)** | ~ ¥1.9 / 小时 | 4～5 小时 | **~ ¥10** |
| **合计总预算** | — | — | — | **顺利版 ¥800～¥1,100；宽裕兜底版 ¥1,300～¥1,900** |
