# PB-GRPO Step 1: Zero-Leakage SFT Trajectory Synthesis (EEGAgentBench-T6)

面向超长程整夜睡眠脑电判读（`EEGAgentBench-T6`）的 **零真值泄漏冷启动 SFT 轨迹自动合成与 PB-GRPO 过程审计管线**。

## 核心特性（严格对齐《实验方案 V3》与 PPT）

1. **严格数据集物理隔离**：
   - 自动下载 PhysioNet **HMC Sleep Staging 1.1**（151 晚医院 256 Hz PSG，固定 `seed=42` 切分为 **130 Train / 21 Val**）。
   - 评分真值（`private_scoring/` 与 `answer_keys/`）与信号及采样环境物理隔离；采样期 `scenario.gold_private` 强制为空 `{}`，彻底杜绝显式与隐式真值位置泄漏。
   - 本地 `D:\learn\eegagent1\EEGAgentBenchmark` 的 **197 晚 Sleep-EDFx (`T6.jsonl`)** 全量锁死留作跨中心、跨采样率、跨导联零样本评测集。
2. **Agent 侧增量草稿封装层（`IncrementalDraftWrapper`）**：
   - 完全冻结底层 10 个确定性信号处理工具（含 `MAX_OBS_TOKENS = 8000` 硬约束）与官方五分类评测器。
   - 每轮支持 `"draft_commit"` 增量落笔已观测区间，工具返回末尾自动追加单行无泄漏进度回显：
     `[Draft Progress]: 240/854 epochs committed (28.1%). Uncommitted: [[240, 853]].`
   - 交卷（`"action": "final_answer"`）时自动合并导出连续无间隙的 `hypnogram_rle` 与自洽 `architecture`（`REM_pct`, `N3_pct`, `sleep_efficiency`），彻底根治原无状态协议 8192 输出截断与回头重查死循环。
3. **观测支撑势函数差与防刷分行为审计（`pb_grpo_audit.py`）**：
   - 实现 **Observed-Before-Commit Gate（先观测后落笔门控）**：未观测先瞎填的区间在中间过程势函数 $\Phi(\tilde{D}_t)$ 中一律不计分（$\Delta \Phi_1 = 0$）。
   - 自动统计 `premature_commit_rate`（未看先填率）、`draft_churn_rate`（草稿反复改写率）、`n_tool_errors`（含 >8000 tokens 拒绝报错）与每步折扣过程回报 $G_t$。
4. **纯事后真值筛卷 + 无泄漏粗扫跳变重试 + 双协议导出**：
   - 默认筛选标准：`Macro-F1 >= 0.52`、`Cohen's κ >= 0.40`、`premature_commit_rate < 0.05`、覆盖率 `100%`、`n_tool_errors == 0`。
   - 若某晚 $K$ 次采样均未过线，仅解析首轮粗扫工具真实返回的 `Observation` 特征跳变点生成无泄漏提示重试 1 次。
   - 自动同步导出：
     - `outputs/sft_hmc_qwen4max/sft_incremental_wrapper.jsonl`（用于训练 `B3 Wrapper-SFT`，仅 `assistant` 轮次 `loss_mask=1`）
     - `outputs/sft_hmc_qwen4max/sft_incremental_wrapper_think.jsonl`（带 `<think>...</think>` 完整推理链版本）
     - `outputs/sft_hmc_qwen4max/sft_vanilla_react.jsonl`（自动转换为末尾一次性提交 RLE 的原始协议对照 SFT 数据集，用于论文表 2 协议正交消融）

## 快速运行命令

使用 `EEGAgentBenchmark` 虚拟环境 Python 执行（自动读取 `.env` 中的 `DASHSCOPE_API_KEY`，完整支持断点续跑）：

```powershell
# 1. 运行门控与零泄漏单元测试
& "D:\learn\eegagent1\EEGAgentBenchmark\.venv\Scripts\python.exe" -m pytest tests/test_pb_grpo_pipeline.py -v

# 2. 试跑 HMC-Train 前 5 晚（默认每晚 6~8 条轨迹）验证过线率与单条 Token 成本
& "D:\learn\eegagent1\EEGAgentBenchmark\.venv\Scripts\python.exe" run_synthesis.py --mode pilot --rollouts-per-record 6 --workers 5

# 3. 全量并发采样 HMC-Train 130 晚（达到 900 条合格轨迹自动停止，支持随时中断续跑）
& "D:\learn\eegagent1\EEGAgentBenchmark\.venv\Scripts\python.exe" run_synthesis.py --mode full --rollouts-per-record 8 --target-accepted 900 --workers 6
```
