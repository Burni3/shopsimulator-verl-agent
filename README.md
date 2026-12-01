# Pi + veRL + ShopSimulator

本仓库将 [`pi-slime-shopsimulator`](../pi-slime-shopsimulator) 从 **THUDM/Slime (Megatron + SGLang)** 完整迁移至 **volcengine/veRL (`0.10.0.dev`, FSDP + SGLang Async AgentLoop)**，并在原有单轮模式基础上，补充实现了原论文 *ShopSimulator (ACL 2026, arXiv:2601.18225)* 中的 **多轮用户交互（Shopper + Agent + ShopEnv 三方交互）** 完整训练与评测方案。

两条路线均已在 **Google Colab NVIDIA RTX PRO 6000 Blackwell 96GB** 上完成了 **真实端到端 SFT + 在线 GRPO 验证**。

---

## 核心特性

1. **方案一：Single-Turn Task Mode（单轮迁移方案）**
   - 保持真实 Pi CLI（`@earendil-works/pi-coding-agent@0.84.2`）+ `shop_extension.ts`（`shop_reset` + `shop_act`）工具链不变。
   - 新增进程内增量 TITO 桥接层 [pi_verl_shop/verl_openai_adapter.py](pi_verl_shop/verl_openai_adapter.py) 与 veRL `AgentLoopBase` 实现 [pi_verl_shop/agent_loops.py](pi_verl_shop/agent_loops.py)（`pi_shop_single_turn`），无需修改 veRL 源码即可驱动 Pi 完成在线 GRPO，rollout↔actor log-prob 相关系数达 **0.9996+**。
   - 新增 [pi_verl_shop/sft_dataset.py](pi_verl_shop/sft_dataset.py)（`ShopMultiTurnSFTDataset`），解决 Qwen3.5 Jinja 模板与 veRL 默认 `MultiTurnSFTDataset` 及 Parquet 异构工具参数的兼容问题。
2. **方案二：Multi-Turn User-Interactive Mode（三方多轮交互方案）**
   - 落地原论文 `multi_eval` 设定：完整目标（`instruction` + `goal_options`）仅由独立并发服务 [pi_verl_shop/shopper_server.py](pi_verl_shop/shopper_server.py)（`:5001`）持有，Agent 通过 [pi_verl_shop/shop_multiturn_extension.ts](pi_verl_shop/shop_multiturn_extension.ts) 的 `shop_reset` → `ask_shopper` → `shop_act` 三工具交互。
   - 严格剥离 ShopEnv 返回中的 `Instruction: [SEP] ... [SEP]` 头部，防止 Agent 绕过模拟购物者偷看隐藏目标。
   - `ShopperServer` 支持 **外部 OpenAI 兼容 API（`--backend llm`）**、**本地部署开源模型（改 `--base-url`）** 与 **规则模拟/兜底（`--backend rule` / `--fallback-to-rule`）** 三种模式。
3. **复用并发与确定性环境补丁**
   - 保留已验证的 [shopsimulator_patch/shopsimulator-slime-integration.patch](shopsimulator_patch/shopsimulator-slime-integration.patch)（20-slot 环境池、线程锁、`rollout_session_id` 会话隔离、确定性价格生成）。

---

## 实测基础训练结果（Colab Blackwell 96GB / Qwen3.5-2B）

完整机器可读汇总见 [results/training_summary.json](results/training_summary.json)，原始训练日志已归档在 [results/](results/)。

### 方案一全量对比：veRL vs Slime 截词表（`vocab49k`, `official_test_200.jsonl`, `k=1`）

同硬件 **NVIDIA RTX PRO 6000 Blackwell 96GB**、同 420 条教师轨迹（`teacher_sft_512`）、同 500 题在线 RL（`rl_500.jsonl`, 100 steps × 5 × 4 = 2,000 rollouts）实测结果（完整分析与消融归因见 [docs/VERL_VS_SLIME_VOCAB49K.md](docs/VERL_VS_SLIME_VOCAB49K.md)，原始评测 JSON/日志归档在 [results/vocab49k_benchmark/](results/vocab49k_benchmark/)）：

| 实验 | 框架 | 词表 | 评测 `keep` | `r_loose` | `r_hard` | **`r_success`** | `right_product` | `r_option` | `done_rate` | 训练耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sft_base_vocab49k_1ep` | Slime | 49k | 3 | 0.5334 | 0.2176 | 17.5% | 32.5% | 0.2608 | 99.0% | 21.8m |
| `verl_sft_vocab49k_1ep` | veRL | 49k | 0 | **0.6033** | **0.2857** | **25.0%** | **44.0%** | **0.3133** | 94.0% | **6.2m** |
| `verl_sft_vocab49k_3ep` | veRL | 49k | 0 | 0.6069 | 0.4137 | 38.5% | 47.5% | 0.4433 | 80.0% | 12.1m |
| `gspo_vocab49k` (100步) | Slime | 49k | 3 | 0.7003 | 0.3974 | 35.0% | 52.0% | 0.4100 | 96.5% | 161.3m |
| `author_grpo` (100步) | Slime | 248k | 3 | 0.7168 | 0.4404 | 40.0% | 54.0% | 0.4533 | 95.5% | — |
| **`verl_grpo_vocab49k` (100步)** | **veRL** | **49k** | **0** | **0.7896** | **0.5657** | **53.0%** | **62.5%** | **0.5933** | **98.5%** | **39.3m** |
| **`verl_grpo_vocab49k` (交叉验证)** | **veRL** | **49k** | **3** | **0.7977** | **0.5667** | **53.0%** | **62.0%** | **0.5892** | **98.5%** | *(同权重)* |

### 方案一：单轮模式基础冒烟验证（`pi_shop_single_turn`）

| 阶段 | 配置摘要 | 核心指标 | 显存峰值 / 耗时 |
| :--- | :--- | :--- | :--- |
| **veRL SFT** | 99 train / 11 val 轨迹，1 epoch（24 steps），`lr=2e-5`，`max_len=8192` | `train/loss`: `0.2147 → 0.1173`；`val/loss`: **`0.1123`**；直接导出 HF 权重 | `29.0 / 95.0 GB`；`2m15s`（稳态 `1.6s/step`） |
| **veRL GRPO** | 4 steps × batch 4 × group 4（64 条实时 Pi rollout），`lr=1e-6`，`kl_coef=0.001` | Step 2–4：`critic/score/mean` 最高 **`0.450`**（`max=1.0`），均值 `6.1~7.0` 轮，`pearson_corr = 0.99956~0.99986` | `41.2 / 95.0 GB`；稳态 `22.5~24.8s/step` |

### 方案二：多轮用户交互模式（`pi_shop_multi_turn_user`）

> 模拟购物者（User Simulator）使用 `ShopperServer (:5001)` + 外部 OpenAI 兼容 API（`gpt-6.1-terra`），全程累计 **256 次真实 LLM 调用、0 错误、0 触发规则兜底**；结束后 ShopSimulator 保持 `20/20 free`、ShopperServer `0` 活跃会话残留。

| 阶段 | 配置摘要 | 核心指标 | 显存峰值 / 耗时 |
| :--- | :--- | :--- | :--- |
| **三方教师采集** | 32 题（`sft_512` 前 32 题），`concurrency=4`，`max_turns=28`，`max_shopper_turns=8` | 验收率 **`75.0%`（24/32）**，全量均分 `0.673`，验收均分 **`0.8973`**，平均追问 **`2.08`** 轮 | 约 `8m` |
| **veRL SFT** | 19 train / 2 val 轨迹，2 epochs（8 steps），`lr=2e-5`，`max_len=8192` | `train/loss`: **`0.7534 → 0.3160`**，`grad_norm`: `18.1 → 7.03`；直接导出 HF 权重 | `28.1 / 95.0 GB`；`<30s`（稳态 `1.4s/step`） |
| **veRL GRPO** | 4 steps × batch 4 × group 4（64 条实时三方 rollout），`lr=1e-6`，`kl_coef=0.001` | Step 2 → 3 → 4：`critic/score/mean` **`0.2385 → 0.2738 → 0.3980`**（`max=1.0`），均值 `7.25~7.31` 轮，`pearson_corr = 0.99987~0.99993` | `41.2 / 95.0 GB`；稳态 `44.1~80.8s/step` |

---

## 仓库结构

```text
pi-verl-shopsimulator/
├── README.md
├── LICENSE
├── pyproject.toml
├── docs/
│   ├── ARCHITECTURE.md               # Slime -> veRL 架构对比与三方多轮交互设计
│   └── ISSUES_AND_SOLUTIONS.md       # 14 项实测踩坑与根治方案完整记录
├── shopsimulator_patch/
│   └── shopsimulator-slime-integration.patch
├── data/tasks_v2/
│   ├── sft_512.jsonl
│   ├── rl_500.jsonl
│   └── official_test_200.jsonl
├── pi_verl_shop/
│   ├── common.py                     # 共享 Prompt、工具 Schema、Strip 逻辑与官方指标
│   ├── shop_extension.ts             # [方案1] 单轮 Pi 扩展 (shop_reset + shop_act)
│   ├── shop_multiturn_extension.ts   # [方案2] 多轮 Pi 扩展 (shop_reset + ask_shopper + shop_act)
│   ├── shopper_server.py             # [方案2] 独立并发 HTTP ShopperSimulator 服务 (:5001)
│   ├── pi_harness.py                 # 统一 Pi JSONL 子进程启动器
│   ├── verl_openai_adapter.py        # 进程内增量 TITO OpenAI 代理 -> veRL LLMServerClient
│   ├── agent_loops.py                # veRL AgentLoopBase (单轮 & 多轮用户交互)
│   ├── sft_dataset.py                # 适配 Qwen3.5 + 异构工具参数的 MultiTurnSFTDataset
│   ├── reward.py                     # veRL custom_reward_function
│   ├── collect_multiturn_sft.py      # [方案2] 三方多轮教师轨迹采集器
│   ├── prepare_verl_data.py          # 统一 SFT / RL Parquet 数据转换器
│   └── eval_rollout.py               # 独立 SGLang/OpenAI 端点 Pi 评测脚本
├── configs/
│   ├── agent_loop_single.yaml
│   └── agent_loop_multiturn.yaml
├── scripts/
│   ├── setup_verl_colab.sh           # Colab 零点击恢复 + veRL 0.10 安装
│   ├── start_services.sh             # 一键拉起 ShopSimulator (:5000) + ShopperServer (:5001)
│   ├── run_sft_single.sh             # [方案1] veRL FSDP SFT
│   ├── run_grpo_single.sh            # [方案1] veRL SGLang + Pi GRPO
│   ├── run_sft_multiturn.sh          # [方案2] veRL FSDP SFT
│   └── run_grpo_multiturn.sh         # [方案2] veRL SGLang + Pi + Shopper GRPO
├── tests/
│   └── test_local_unit.py            # 离线单元测试
└── results/
    ├── training_summary.json         # 双方案全流程结构化指标
    ├── multiturn_collect_summary.json
    ├── sft_single_train.log
    ├── grpo_single_train.log
    ├── sft_multiturn_train.log
    └── grpo_multiturn_train.log
```

---

## 快速复现步骤（Colab / 单卡 NVIDIA GPU）

### 1. 环境初始化与服务启动
```bash
# 安装 veRL 0.10 + pi-verl-shopsimulator（Colab 上基于 HF 缓存约 2 分钟就绪）
bash scripts/setup_verl_colab.sh

# 配置外部 API（方案二 ShopperServer 与教师采集使用；也可指向本地 SGLang/vLLM）
export OPENAI_BASE_URL="https://your-openai-compatible-endpoint"
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-6.1-terra"

# 拉起 ShopSimulator (:5000) 与 ShopperServer (:5001)
bash scripts/start_services.sh
```

### 2. 方案一：单轮 SFT → GRPO
```bash
source /content/pi-slime-work/env.sh

# 准备 Parquet 数据（支持复用 pi-slime-shopsimulator 的 accepted.jsonl）
"${VERL_PYTHON}" -m pi_verl_shop.prepare_verl_data sft \
  --mode single_turn --input /content/single_accepted.jsonl \
  --output-dir /content/verl_data/single_sft \
  --tokenizer /content/pi-slime-work/models/Qwen3.5-2B --max-tokens 8192 --max-obs-chars 1800

"${VERL_PYTHON}" -m pi_verl_shop.prepare_verl_data rl \
  --mode single_turn --input data/tasks_v2/rl_500.jsonl \
  --output /content/verl_data/single_rl/train.parquet

"${VERL_PYTHON}" -m pi_verl_shop.prepare_verl_data rl \
  --mode single_turn --input data/tasks_v2/official_test_200.jsonl \
  --output /content/verl_data/single_rl/val.parquet --limit 16

# SFT
TRAIN_PARQUET=/content/verl_data/single_sft/train.parquet \
VAL_PARQUET=/content/verl_data/single_sft/val.parquet \
SAVE_DIR=/content/verl_runs/sft_single \
bash scripts/run_sft_single.sh

# 在线 GRPO（96GB 大卡可追加 OFFLOAD=0 SGLANG_MEM=0.65 提升吞吐）
MODEL_PATH=/content/verl_runs/sft_single/global_step_24/huggingface \
TRAIN_PARQUET=/content/verl_data/single_rl/train.parquet \
VAL_PARQUET=/content/verl_data/single_rl/val.parquet \
SAVE_DIR=/content/verl_runs/grpo_single \
TOTAL_STEPS=4 bash scripts/run_grpo_single.sh
```

### 3. 方案二：多轮用户交互采集 → SFT → GRPO
```bash
# 采集三方多轮教师轨迹
PI_BIN="${PI_BIN}" "${VERL_PYTHON}" -m pi_verl_shop.collect_multiturn_sft \
  --tasks data/tasks_v2/sft_512.jsonl \
  --output-dir /content/verl_data/multiturn_raw \
  --task-limit 32 --concurrency 4 --max-turns 28 --max-shopper-turns 8

# 准备多轮 SFT / RL Parquet
"${VERL_PYTHON}" -m pi_verl_shop.prepare_verl_data sft \
  --mode multi_turn_user --input /content/verl_data/multiturn_raw/accepted.jsonl \
  --output-dir /content/verl_data/multiturn_sft \
  --tokenizer /content/pi-slime-work/models/Qwen3.5-2B --max-tokens 8192 --max-obs-chars 1800

"${VERL_PYTHON}" -m pi_verl_shop.prepare_verl_data rl \
  --mode multi_turn_user --input data/tasks_v2/rl_500.jsonl \
  --output /content/verl_data/multiturn_rl/train.parquet

"${VERL_PYTHON}" -m pi_verl_shop.prepare_verl_data rl \
  --mode multi_turn_user --input data/tasks_v2/official_test_200.jsonl \
  --output /content/verl_data/multiturn_rl/val.parquet --limit 16

# 多轮 SFT & 在线 GRPO
TRAIN_PARQUET=/content/verl_data/multiturn_sft/train.parquet \
VAL_PARQUET=/content/verl_data/multiturn_sft/val.parquet \
SAVE_DIR=/content/verl_runs/sft_multiturn \
bash scripts/run_sft_multiturn.sh

MODEL_PATH="$(find /content/verl_runs/sft_multiturn -type d -name huggingface | sort | tail -n 1)" \
TRAIN_PARQUET=/content/verl_data/multiturn_rl/train.parquet \
VAL_PARQUET=/content/verl_data/multiturn_rl/val.parquet \
SAVE_DIR=/content/verl_runs/grpo_multiturn \
TOTAL_STEPS=4 bash scripts/run_grpo_multiturn.sh
```

---

## 延伸阅读

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)：Slime vs veRL 迁移对比、TITO 增量 Token 流与三方防泄露设计。
- [docs/VERL_VS_SLIME_VOCAB49K.md](docs/VERL_VS_SLIME_VOCAB49K.md)：`vocab49k` 全量 SFT + 100 步 GRPO 与 Slime 基线的 200 题官方评测对比及 96GB 显存调优实测。
- [docs/ISSUES_AND_SOLUTIONS.md](docs/ISSUES_AND_SOLUTIONS.md)：本次从零迁移并跑通双方案期间遇到的 **14 项真实问题与完整根因/修复记录**。
