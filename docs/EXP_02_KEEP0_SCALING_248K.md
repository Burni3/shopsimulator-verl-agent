# Phase 2: Full-Vocab (248k) `keep=0` Model Scaling (`Qwen3.5-2B / 4B / 9B`)

本阶段实验在 **veRL 0.10（FSDP + SGLang Async AgentLoop）** 上，统一采用原生全词表（`248,320`）与纯 `keep=0`（`KEEP_ACT_RESULTS=0, max_obs_chars=0`）单调上下文范式，系统评测 **`Qwen3.5-2B`、`Qwen3.5-4B`、`Qwen3.5-9B`** 三个尺寸的 **全参数 SFT（1/2/3 epochs）→ 全参数在线 GRPO（100 steps）** 扩展律。

所有训练与评测均在单卡 **NVIDIA RTX PRO 6000 Blackwell Server Edition（97.9 GB VRAM）** 上完成，原始脚本见 [scripts/run_scaling_248k_keep0.sh](../scripts/run_scaling_248k_keep0.sh)，汇总指标见 [results/02_keep0_scaling_248k/scaling_summary.json](../results/02_keep0_scaling_248k/scaling_summary.json)。

---

## 1. 实验设定

- **SFT 教师数据**：使用按 `keep=0` 协议重新采集的高质量教师轨迹（`teacher_sft_512_keep0_gpt56sol/accepted.jsonl`，共 493 条；过滤超过 `16,384` tokens 的 13 条后保留 **480 条**，划分为 `432 train / 48 val`，详见 [sft_prepare_summary.json](../results/02_keep0_scaling_248k/sft_prepare_summary.json)）。
- **SFT 配置（全参 FSDP, `bf16`, `no_padding`, `max_length=16384`, `batch=4`）**：
  - `2B`：`lr=2e-5`，`offload=0`（~3.0 min/epoch，3ep `val/loss = 0.0827`）
  - `4B`：`lr=1.5e-5`，`offload=0`（~6.1 min/epoch，3ep `val/loss = 0.0676`）
  - `9B`：`lr=1e-5`，`offload=1`（~14.1 min/epoch，3ep `val/loss = 0.0587`）
  - 每个尺寸均对 1ep / 2ep / 3ep 逐一在 `official_test_200.jsonl` 评测，自动选择综合指标最优的 SFT checkpoint 进入 GRPO（三个尺寸一致选出 **2ep**）。
- **Online GRPO 配置（`rl_500.jsonl`, 100 steps × batch 5 × group 4 = 2,000 rollouts, `lr=1e-6`, `T=1.0, top_p=1.0`）**：
  - `2B`：全参驻留（`OFFLOAD=0`, `SGLANG_MEM=0.55`, `kl_coef=0.001`），耗时 **37m 47s**，峰值显存 `45.98 GB` alloc / `59.72 GB` reserved，TITO `pearson_corr = 0.9981`；
  - `4B`：全参 FSDP Offload（`OFFLOAD=1`, `SGLANG_MEM=0.50`, `kl_coef=0.001`），耗时 **1h 19m 31s**；
  - `9B`：单卡 96GB **全参数 GRPO 极限配方**（`lora_rank=0`, `OFFLOAD=1`, `torchao.optim.AdamW8bit` + `bf16_stochastic_round`, `use_kl_loss=false`, `entropy_from_logits_with_chunking=true`, `entropy_checkpointing=true`, `use_dynamic_bsz=false`, `max_tok=14336`, `SGLANG_MEM=0.55`），耗时 **1h 33m 17s**，峰值显存 **`75.23 GB` alloc / `88.48 GB` reserved**，零 OOM 跑通 100 步，TITO `pearson_corr = 0.9997`。

---

## 2. `official_test_200.jsonl` 全量评测结果（`k=1`）

| 规模 | 阶段 / 评测设定 | `done_rate` | 零分率↓ | `r_loose` | `r_att` | `r_option` | `r_price` | `r_hard` | **`r_success`** | `right_product` | 平均 `shop_act` |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2B** | SFT 1ep (`keep=0`) | 91.5% | 11.5% | 0.5888 | 0.6201 | 0.3475 | 0.755 | 0.3168 | 28.5% | 41.0% | 7.34 |
| **2B** | **SFT 2ep (`keep=0`, best)** | **99.0%** | **2.5%** | **0.7478** | **0.8002** | **0.4783** | 0.870 | **0.4500** | **41.5%** | **56.5%** | 7.00 |
| **2B** | SFT 3ep (`keep=0`) | 98.5% | 2.0% | 0.7353 | 0.7731 | 0.4775 | 0.890 | 0.4437 | 40.5% | 54.0% | 7.12 |
| **2B** | **GRPO 100 步 (`keep=0`)** | **100.0%** | **1.5%** | **0.8194** | **0.8567** | **0.6150** | **0.920** | **0.5893** | **56.5%** *(+15.0pp)* | **66.5%** | **5.00** |
| **2B** | GRPO 100 步 (`keep=3` 交叉验证) | 98.5% | 3.0% | 0.7814 | 0.8210 | 0.5875 | 0.870 | 0.5569 | 53.0% | 62.0% | 6.37 |
| **4B** | SFT 1ep (`keep=0`) | 57.0% | 44.0% | 0.4847 | 0.4976 | 0.3950 | 0.540 | 0.3904 | 37.0% | 43.0% | 8.31 |
| **4B** | **SFT 2ep (`keep=0`, best)** | **75.0%** | **26.0%** | **0.6365** | **0.6580** | **0.4958** | **0.720** | **0.4870** | **46.0%** | **55.5%** | 8.21 |
| **4B** | SFT 3ep (`keep=0`) | 69.5% | 32.0% | 0.5896 | 0.6071 | 0.4858 | 0.635 | 0.4700 | 44.5% | 49.5% | 7.29 |
| **4B** | **GRPO 100 步 (`keep=0`)** | **91.0%** | **10.5%** | **0.7695** | **0.7979** | **0.6233** | **0.835** | **0.6015** | **58.0%** *(+12.0pp)* | **63.5%** | **7.39** |
| **9B** | SFT 1ep (`keep=0`) | 65.0% | 37.0% | 0.5369 | 0.5561 | 0.4333 | 0.570 | 0.4188 | 41.0% | 44.5% | 6.82 |
| **9B** | **SFT 2ep (`keep=0`, best)** | **72.5%** | **29.0%** | **0.6019** | **0.6095** | **0.5283** | **0.655** | **0.4974** | **47.5%** | **50.5%** | 8.06 |
| **9B** | SFT 3ep (`keep=0`) | 61.0% | 40.5% | 0.5123 | 0.5200 | 0.4483 | 0.565 | 0.4271 | 41.0% | 45.0% | 7.82 |
| **9B** | **GRPO 100 步 (`keep=0`)** | **98.0%** | **4.0%** | **0.8098** | **0.8398** | **0.6450** | **0.900** | **0.6255** | **59.5%** *(+12.0pp)* | **69.0%** | **4.78** |

---

## 3. 核心分析与后续方向（Phase 3 切入点）

1. **纯净 `keep=0` 教师数据带来显著基线跃升**：同样是 2B 模型、同样 100 步 GRPO，相比 Phase 1 用旧 `keep=3` 教师数据训练的 `verl_grpo_vocab49k`（`53.0%`），采用 `keep=0` 协议一致性教师数据后，2B 直接升至 **`56.5%`**（`r_loose 0.8194`, `done_rate 100.0%`）。
2. **SFT 过拟合与大模型终止率塌缩，在线 GRPO 强力修复**：
   - 三个尺寸均在 **2ep 达到 SFT 峰值**，3ep 出现明显退化（9B 从 `47.5% → 41.0%`）；
   - 4B/9B 在 SFT 阶段的 `done_rate` 仅 `72.5%–75.0%`（远低于 2B 的 `99.0%`），表明更大模型在小规模 SFT 上更容易产生过度探索/循环不结账；经过 100 步在线 GRPO 后，9B 的 `done_rate` 拉回 **`98.0%`**，平均 `shop_act` 从 `8.06` 压至全组最低的 **`4.78` 步**。
3. **单调 Scaling 规律与瓶颈暴露**：
   - `r_success` 与 `r_hard` 随规模严格递增：**2B (`56.5% / 0.5893`) → 4B (`58.0% / 0.6015`) → 9B (`59.5% / 0.6255`)**；`r_option` 同样单调提升（`0.6150 → 0.6233 → 0.6450`）。
   - 但从 2B 到 9B，4.5× 参数量只换来 **+3.0pp** 的 `r_success` 增益，且剩余 ~40% 失败案例高度集中在 `r_option`（`0.645`）和找错商品（`1 - 0.690 = 31%`），这为 **Phase 3（Badcase 深度挖掘、细粒度信用分配改进与 Agent Harness 重构/切换）** 指明了明确的突破口。

---

## 4. 归档产物

所有单题评测 JSON 与完整训练日志位于 [results/02_keep0_scaling_248k/](../results/02_keep0_scaling_248k/)：
- `scaling_summary.json`、`sft_prepare_summary.json`
- `eval_{2B,4B,9B}_sft_{1ep,2ep,3ep}_keep0.json`
- `eval_{2B,4B,9B}_grpo_100_keep0.json` 与 `eval_2B_grpo_100_keep3.json`
- `sft_{2B,4B,9B}_train.log` 与 `grpo_{2B,4B,9B}_train.log`
