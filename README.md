# ShopSimulator veRL Agent Lab (`Burni3/shopsimulator-verl-agent`)

本仓库基于 **volcengine/veRL (`0.10.0.dev`, FSDP + SGLang Async AgentLoop)** 构建多轮电商决策 Agent（*ShopSimulator, ACL 2026*）的全栈后训练与评测实验平台，覆盖从 **Slime → veRL 框架迁移**、**三方多轮用户交互**、**领域词表剪枝对照** 到 **`keep=0` 全词表 2B/4B/9B Scaling Law** 的完整演进，并为后续的 **Badcase 挖掘、细粒度信用分配（Credit Assignment）与可插拔 Agent Harness 切换** 提供统一底座。

> 历史 Slime + Megatron 路线实验完整归档在姊妹仓库：[`Burni3/shopsimulator-colab-rl`](https://github.com/Burni3/shopsimulator-colab-rl)。

---

## 实验演进路线（Phased Roadmap）

仓库按研究演进阶段分层归档，通过目录编号与 Git Tag 冻结每个里程碑，确保早期结果可追溯、后续迭代不互相污染：

- **Phase 0（`v0.1`）：框架迁移与双方案冒烟验证**（[results/00_smoke_single_multiturn/](results/00_smoke_single_multiturn/)）
  - 进程内增量 TITO 桥接层 [pi_verl_shop/verl_openai_adapter.py](pi_verl_shop/verl_openai_adapter.py) + `AgentLoopBase`（`pi_shop_single_turn` & `pi_shop_multi_turn_user`），rollout↔actor log-prob 相关系数 **`0.9996+`**；
  - 落地原论文三方多轮用户交互（`ShopperServer :5001` + `ask_shopper` 工具 + 防目标泄露 `Instruction` 剥离）。
- **Phase 1（`v0.1`）：`vocab49k` 框架对照与 GiGPO/CISPO 信用分配初探**（[docs/EXP_01_VERL_VS_SLIME_VOCAB49K.md](docs/EXP_01_VERL_VS_SLIME_VOCAB49K.md)、[results/01_vocab49k_vs_slime/](results/01_vocab49k_vs_slime/)）
  - 同硬件 Blackwell 96GB、同 420 轨教师数据、同 `rl_500` 100 步在线 RL：veRL GRPO 达到 **`53.0% r_success`**（`keep=0` 与 `keep=3` 交叉评测均为 `53.0%`），较 Slime `gspo_vocab49k`（`35.0%`）提升 **+18.0pp** 且训练快 **4.10×**；
  - 实现 1-to-1 对齐 Slime R2 的阶段分解 + 同 ASIN GiGPO 信用分配（[pi_verl_shop/credit_assignment.py](pi_verl_shop/credit_assignment.py)、[pi_verl_shop/main_ppo_gigpo.py](pi_verl_shop/main_ppo_gigpo.py)），实测 **`44.0%` (`keep=0`) / `41.5%` (`keep=3`)**，与 Slime R2（`43.0%`）严格对齐。
- **Phase 2（`v0.2`）：`keep=0` 全词表（248k）2B / 4B / 9B Scaling 实验**（[docs/EXP_02_KEEP0_SCALING_248K.md](docs/EXP_02_KEEP0_SCALING_248K.md)、[results/02_keep0_scaling_248k/](results/02_keep0_scaling_248k/)）
  - 切至纯 `keep=0` 协议一致性教师数据（480 轨）+ 全词表 248k，在单卡 96GB 上跑通 **2B / 4B / 9B 全参数 SFT（1/2/3ep）→ 全参数在线 GRPO（100 步）**，9B 依托 `AdamW8bit` + `bf16_stochastic_round` + Chunked Entropy 实现单卡零 OOM 全参 GRPO；
  - `official_test_200` 严格成功率单调提升至 **2B `56.5%` → 4B `58.0%` → 9B `59.5%`**（`r_hard 0.6255`，平均动作步数压至 `4.78` 步）。
- **Phase 3（进行中 / 规划）：`keep=0` 深度优化**
  - 系统性 Badcase 挖掘与错误归因（商品检索失配 vs SKU 规格遗漏 vs 早退/循环）；
  - 面向 `keep=0` 主线的新一代细粒度信用分配（Turn/Step-level Credit Assignment）；
  - 解耦并切换 Agent Harness（对比 Pi CLI 与轻量化原生/结构化 Harness）。

---

## 核心实验结果总览（`official_test_200.jsonl`, `k=1`）

### Phase 2：`keep=0` 全词表（248k）2B / 4B / 9B Scaling（详情见 [EXP_02](docs/EXP_02_KEEP0_SCALING_248K.md)）

| 规模 | 阶段 / 评测设定 | `done_rate` | `r_loose` | `r_hard` | **`r_success`** | `right_product` | `r_option` | 平均 `shop_act` | GRPO 耗时 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2B** | SFT 最优（2ep, `keep=0`） | 99.0% | 0.7478 | 0.4500 | 41.5% | 56.5% | 0.4783 | 7.00 | — |
| **2B** | **GRPO 100步（`keep=0`）** | **100.0%** | **0.8194** | **0.5893** | **56.5%** | **66.5%** | 0.6150 | 5.00 | **37.8m** |
| **2B** | GRPO 100步（`keep=3` 交叉验证） | 98.5% | 0.7814 | 0.5569 | 53.0% | 62.0% | 0.5875 | 6.37 | *(同权重)* |
| **4B** | SFT 最优（2ep, `keep=0`） | 75.0% | 0.6365 | 0.4870 | 46.0% | 55.5% | 0.4958 | 8.21 | — |
| **4B** | **GRPO 100步（`keep=0`）** | 91.0% | 0.7695 | **0.6015** | **58.0%** | 63.5% | 0.6233 | 7.39 | **79.5m** |
| **9B** | SFT 最优（2ep, `keep=0`） | 72.5% | 0.6019 | 0.4974 | 47.5% | 50.5% | 0.5283 | 8.06 | — |
| **9B** | **GRPO 100步（`keep=0`, 全参 8bit）** | 98.0% | 0.8098 | **0.6255** | **59.5%** | **69.0%** | **0.6450** | **4.78** | **93.3m** |

### Phase 1：veRL vs Slime 截词表对照（`vocab49k`, `Qwen3.5-2B`, 详情见 [EXP_01](docs/EXP_01_VERL_VS_SLIME_VOCAB49K.md)）

| 实验 | 框架 | 词表 | 评测 `keep` | `r_loose` | `r_hard` | **`r_success`** | `right_product` | `r_option` | `done_rate` | 训练耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sft_base_vocab49k_1ep` | Slime | 49k | 3 | 0.5334 | 0.2176 | 17.5% | 32.5% | 0.2608 | 99.0% | 21.8m |
| `verl_sft_vocab49k_1ep` | veRL | 49k | 0 | **0.6033** | **0.2857** | **25.0%** | **44.0%** | **0.3133** | 94.0% | **6.2m** |
| `verl_sft_vocab49k_3ep` | veRL | 49k | 0 | 0.6069 | 0.4137 | 38.5% | 47.5% | 0.4433 | 80.0% | 12.1m |
| `gspo_vocab49k` (100步) | Slime | 49k | 3 | 0.7003 | 0.3974 | 35.0% | 52.0% | 0.4100 | 96.5% | 161.3m |
| `author_grpo` (100步) | Slime | 248k | 3 | 0.7168 | 0.4404 | 40.0% | 54.0% | 0.4533 | 95.5% | — |
| `slime_r2_cispo_credit_g8` (125步) | Slime | 49k | 3 | 0.7363 | 0.4681 | 43.0% | 55.0% | 0.5025 | 100.0% | 77.4m |
| `verl_r2_cispo_credit_g8` (125步) | veRL | 49k | 0 / 3 | 0.7378 / 0.7326 | 0.4612 / 0.4549 | 44.0% / 41.5% | 58.0% / 56.0% | 0.4892 / 0.4808 | 100.0% | 71.7m |
| **`verl_grpo_vocab49k` (100步)** | **veRL** | **49k** | **0** | **0.7896** | **0.5657** | **53.0%** | **62.5%** | **0.5933** | **98.5%** | **39.3m** |
| **`verl_grpo_vocab49k` (交叉验证)** | **veRL** | **49k** | **3** | **0.7977** | **0.5667** | **53.0%** | **62.0%** | **0.5892** | **98.5%** | *(同权重)* |

### Phase 0：单轮与三方多轮用户交互冒烟验证（详见 [results/00_smoke_single_multiturn/training_summary.json](results/00_smoke_single_multiturn/training_summary.json)）

#### 单轮模式（`pi_shop_single_turn`）

| 阶段 | 配置摘要 | 核心指标 | 显存峰值 / 耗时 |
| :--- | :--- | :--- | :--- |
| **veRL SFT** | 99 train / 11 val 轨迹，1 epoch（24 steps），`lr=2e-5`，`max_len=8192` | `train/loss`: `0.2147 → 0.1173`；`val/loss`: **`0.1123`**；直接导出 HF 权重 | `29.0 / 95.0 GB`；`2m15s`（稳态 `1.6s/step`） |
| **veRL GRPO** | 4 steps × batch 4 × group 4（64 条实时 Pi rollout），`lr=1e-6`，`kl_coef=0.001` | Step 2–4：`critic/score/mean` 最高 **`0.450`**（`max=1.0`），均值 `6.1~7.0` 轮，`pearson_corr = 0.99956~0.99986` | `41.2 / 95.0 GB`；稳态 `22.5~24.8s/step` |

#### 多轮用户交互模式（`pi_shop_multi_turn_user`）

> 模拟购物者（User Simulator）使用 `ShopperServer (:5001)` + 外部 OpenAI 兼容 API（`gpt-6.1-terra`），全程累计 **256 次真实 LLM 调用、0 错误、0 触发规则兜底**；结束后 ShopSimulator 保持 `20/20 free`、ShopperServer `0` 活跃会话残留。

| 阶段 | 配置摘要 | 核心指标 | 显存峰值 / 耗时 |
| :--- | :--- | :--- | :--- |
| **三方教师采集** | 32 题（`sft_512` 前 32 题），`concurrency=4`，`max_turns=28`，`max_shopper_turns=8` | 验收率 **`75.0%`（24/32）**，全量均分 `0.673`，验收均分 **`0.8973`**，平均追问 **`2.08`** 轮 | 约 `8m` |
| **veRL SFT** | 19 train / 2 val 轨迹，2 epochs（8 steps），`lr=2e-5`，`max_len=8192` | `train/loss`: **`0.7534 → 0.3160`**，`grad_norm`: `18.1 → 7.03`；直接导出 HF 权重 | `28.1 / 95.0 GB`；`<30s`（稳态 `1.4s/step`） |
| **veRL GRPO** | 4 steps × batch 4 × group 4（64 条实时三方 rollout），`lr=1e-6`，`kl_coef=0.001` | Step 2 → 3 → 4：`critic/score/mean` **`0.2385 → 0.2738 → 0.3980`**（`max=1.0`），均值 `7.25~7.31` 轮，`pearson_corr = 0.99987~0.99993` | `41.2 / 95.0 GB`；稳态 `44.1~80.8s/step` |

---

## 仓库结构

```text
shopsimulator-verl-agent/
├── README.md
├── LICENSE
├── pyproject.toml
├── docs/
│   ├── ARCHITECTURE.md                     # Slime -> veRL 架构对比与三方多轮交互设计
│   ├── ISSUES_AND_SOLUTIONS.md             # 14 项实测踩坑与根治方案完整记录
│   ├── EXP_01_VERL_VS_SLIME_VOCAB49K.md    # [Phase 1] vocab49k 对照 & GiGPO/CISPO 框架对齐
│   └── EXP_02_KEEP0_SCALING_248K.md        # [Phase 2] keep=0 全词表 2B / 4B / 9B Scaling 报告
├── shopsimulator_patch/
│   └── shopsimulator-slime-integration.patch
├── data/tasks_v2/
│   ├── sft_512.jsonl
│   ├── rl_500.jsonl
│   └── official_test_200.jsonl
├── pi_verl_shop/
│   ├── common.py                           # 共享 Prompt、工具 Schema、Strip 逻辑与官方指标
│   ├── shop_extension.ts                   # [单轮] Pi 扩展 (shop_reset + shop_act)
│   ├── shop_multiturn_extension.ts         # [多轮] Pi 扩展 (shop_reset + ask_shopper + shop_act)
│   ├── shopper_server.py                   # [多轮] 独立并发 HTTP ShopperSimulator 服务 (:5001)
│   ├── pi_harness.py                       # Agent Harness 启动器（当前实现：Pi JSONL 子进程）
│   ├── verl_openai_adapter.py              # 进程内增量 TITO OpenAI 代理 -> veRL LLMServerClient
│   ├── agent_loops.py                      # veRL AgentLoopBase (单轮 & 多轮用户交互)
│   ├── sft_dataset.py                      # 适配 Qwen3.5 + 异构工具参数的 MultiTurnSFTDataset
│   ├── reward.py                           # veRL custom_reward_function
│   ├── credit_assignment.py                # Phase 分解 + GiGPO 同 ASIN Turn 级信用分配
│   ├── main_ppo_gigpo.py                   # 支持自定义信用分配的 veRL PPO/CISPO 入口
│   ├── collect_multiturn_sft.py            # [多轮] 三方多轮教师轨迹采集器
│   ├── prepare_verl_data.py                # 统一 SFT / RL Parquet 数据转换器
│   └── eval_rollout.py                     # 独立 SGLang/OpenAI 端点评测脚本
├── configs/
│   ├── agent_loop_single.yaml
│   └── agent_loop_multiturn.yaml
├── scripts/
│   ├── setup_verl_colab.sh                 # Colab 零点击恢复 + veRL 0.10 安装
│   ├── start_services.sh                   # 一键拉起 ShopSimulator (:5000) + ShopperServer (:5001)
│   ├── run_sft_single.sh                   # [Phase 0/1] 单轮 veRL FSDP SFT
│   ├── run_grpo_single.sh                  # [Phase 0/1] 单轮 veRL GRPO
│   ├── run_sft_multiturn.sh                # [Phase 0] 三方多轮 SFT
│   ├── run_grpo_multiturn.sh               # [Phase 0] 三方多轮 GRPO
│   ├── run_gigpo_cispo_single.sh           # [Phase 1] CISPO + 阶段/GiGPO 信用分配对齐实验
│   ├── run_eval_200.sh                     # 200 题官方测试集独立评测脚本
│   └── run_scaling_248k_keep0.sh           # [Phase 2] 全词表 keep=0 2B/4B/9B 自动化流水线
├── tests/
│   └── test_local_unit.py                  # 离线单元测试（含信用分配与 TITO 校验）
└── results/
    ├── 00_smoke_single_multiturn/          # [Phase 0] 单轮 & 多轮三方冒烟指标与日志
    ├── 01_vocab49k_vs_slime/               # [Phase 1] vocab49k GRPO & GiGPO/CISPO 框架对照
    └── 02_keep0_scaling_248k/              # [Phase 2] keep=0 全词表 2B/4B/9B SFT+GRPO 全套结果
```

---

## 快速复现步骤（Colab / 单卡 NVIDIA GPU）

### 1. 环境初始化与服务启动
```bash
# 安装 veRL 0.10 + shopsimulator-verl-agent（Colab 上基于 HF 缓存约 2 分钟就绪）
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
- [docs/EXP_01_VERL_VS_SLIME_VOCAB49K.md](docs/EXP_01_VERL_VS_SLIME_VOCAB49K.md)：Phase 1 `vocab49k` 全量 SFT + GRPO 与 GiGPO/CISPO 框架对照、96GB 显存调优实测。
- [docs/EXP_02_KEEP0_SCALING_248K.md](docs/EXP_02_KEEP0_SCALING_248K.md)：Phase 2 `keep=0` 全词表 2B / 4B / 9B SFT + GRPO Scaling Law 与单卡 9B 全参 8bit 配方。
- [docs/ISSUES_AND_SOLUTIONS.md](docs/ISSUES_AND_SOLUTIONS.md)：迁移与训练期间遇到的 **14 项真实问题与完整根因/修复记录**。
- 姊妹仓库 [`Burni3/shopsimulator-colab-rl`](https://github.com/Burni3/shopsimulator-colab-rl)：Slime + Megatron 路线完整归档（OPSD / BBPE 49k 剪枝 / Clean SFT v2 / CISPO G=8）。
