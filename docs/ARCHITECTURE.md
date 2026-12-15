# 架构设计：从 Pi + Slime 迁移到 Pi + veRL（单轮 & 多轮用户交互双方案）

本文档说明 `shopsimulator-verl-agent` 的核心架构设计，以及它如何同时覆盖：
1. **方案一（Single-Turn Task Mode）**：完整迁移 `pi-slime-shopsimulator` 的单轮任务模式（`shop_reset` + `shop_act`），底层训练框架由 **THUDM/Slime (Megatron + SGLang)** 切换为 **volcengine/veRL (FSDP + SGLang Async AgentLoop)**。
2. **方案二（Multi-Turn User-Interactive Mode）**：落地原论文 *ShopSimulator (ACL 2026, arXiv:2601.18225)* 中的三方多轮交互设定（**ShopperSimulator + Shopping Agent + ShopEnv**），通过 Pi 工具集（`shop_reset` + `ask_shopper` + `shop_act`）完成端到端 SFT + 在线 GRPO。

---

## 一、Slime vs veRL 架构对比与迁移要点

| 维度 | 原方案 (`pi-slime-shopsimulator`) | 迁移方案 (`shopsimulator-verl-agent`) |
| :--- | :--- | :--- |
| **RL 训练引擎** | THUDM/Slime + Megatron-LM (`torch_dist` 转换) | `volcengine/verl` + PyTorch FSDP/FSDP2（直接使用 HF 权重，无需 Megatron 转换） |
| **推理与 Rollout 引擎** | SGLang Router + Slime `OpenAIAdapter` | veRL `AsyncLLMServerManager` (SGLang async mode) + `VerlOpenAIAdapter` |
| **Agent 驱动方式** | Pi CLI (`shop_extension.ts`) | **保持 Pi CLI 不变**（单轮 `shop_extension.ts` / 多轮 `shop_multiturn_extension.ts`） |
| **多轮轨迹 Token 对齐** | Slime `TrajectoryManager`（检测前缀漂移并 fork 为多条 `Sample` 片段） | **`VerlOpenAIAdapter` 增量 TITO Token 流**（首轮 tokenize `[system, user]` + tools，后续轮仅增量 tokenize 新工具响应并拼接到 `running_ids`，零漂移、单序列 `AgentLoopOutput`） |
| **上下文管理** | Pi `context` hook 回溯裁剪旧 `shop_act`（破坏前缀单调性） | 关闭回溯裁剪（`SHOP_CONTEXT_KEEP_ACT_RESULTS=0`）+ 观察到达时定长截断（`SHOP_MAX_OBS_CHARS=1800`），既控制长度又保证 100% 前缀单调与 SGLang RadixAttention KV-cache 复用 |
| **Adapter 端口隔离** | 固定端口 `18080` | 操作系统动态分配空闲端口（`port=0`），多 Ray `AgentLoopWorker` 并发零冲突 |
| **SFT 训练** | Slime Megatron `sft_rollout` | veRL `fsdp_sft_trainer` / `sft_trainer`（原生多轮 `MultiTurnSFTDataset` Parquet） |
| **GRPO 训练** | Slime `train.py --advantage-estimator grpo` | veRL `verl.trainer.main_ppo`（`algorithm.adv_estimator=grpo` + 自定义 `AgentLoopBase`） |

---

## 二、方案一：Single-Turn Pi + veRL + ShopSimulator 数据流

```mermaid
flowchart LR
    V["veRL PPO/GRPO Trainer\n(FSDP Actor + Ref)"] -->|"sync weights"| SG["SGLang Async Server\n(AsyncLLMServerManager)"]
    V -->|"dispatch prompt & task_id"| AL["PiShopSingleTurnAgentLoop\n(AgentLoopBase)"]
    AL -->|"spawn JSONL subprocess"| PI["Pi CLI\n(shop_extension.ts)"]
    PI -->|"OpenAI /v1/chat/completions"| AD["VerlOpenAIAdapter\n(in-process aiohttp, TITO)"]
    AD -->|"generate(prompt_ids)"| SG
    PI -->|"shop_reset / shop_act"| ENV["ShopSimulator Server\n(:5000, 20-slot pool)"]
    AL -->|"AgentLoopOutput\n(prompt_ids, response_ids,\nresponse_mask, logprobs, reward)"| V
```

---

## 三、方案二：Multi-Turn User-Interactive 三方交互架构

原论文 `ShopSimulator/multi_eval` 的核心难点在于**信息不对称**：完整购买目标（含隐含属性、预算与规格 `goal_options`）仅由模拟购物者（Shopper）掌握，Agent 不能直接看到真实目标，必须通过自然语言多轮追问逐步补全需求，再在 ShopEnv 中完成搜索、选规格与下单。

```mermaid
flowchart LR
    AL["PiShopMultiTurnUserAgentLoop\n(veRL AgentLoopBase)"] --> PI["Pi CLI\n(shop_multiturn_extension.ts)"]
    PI -->|"1. shop_reset"| ENV["ShopSimulator (:5000)\n返回隐藏 instruction + goal_options"]
    PI -->|"2. init(隐藏目标)"| SH["ShopperServer (:5001)\n返回首句模糊需求"]
    PI -->|"3. ask_shopper(提问/确认)"| SH
    PI -->|"4. shop_act(search/click)\n剥离泄露的 Instruction 头"| ENV
    PI <-->|"OpenAI /v1/chat/completions"| AD["VerlOpenAIAdapter (TITO)"]
    AD <-->|"generate(prompt_ids)"| SG["SGLang Async Server"]
```

### 关键防作弊与并发隔离设计
1. **严格防目标泄露（Anti-Leakage）**：
   - `shop_reset` 将 `ShopSimulator` 返回的完整 `instruction` 与 `goal_options` 仅传给 `ShopperServer`，只向 Agent 返回 Shopper 的模糊开场白（Persona 模式下额外附带 `user_persona`）。
   - `shop_act` 每次收到环境返回的观察文本后，执行 `stripLeakedInstruction()`（对齐上游 `multi_eval/agent.py:process_observation`），彻底剥离 `Instruction: [SEP] ... [SEP]` 头部，防止 Agent 绕过 Shopper 直接“偷看”隐藏目标。
2. **三方会话并发隔离**：
   - 同一条 rollout 在 `ShopSimulator`、`ShopperServer`、`VerlOpenAIAdapter` 三处共享唯一 `rollout_session_id`。
   - 无论正常终止（`done`/`over`）、超过轮数上限还是异常超时，`finally` 钩子均保证同时释放 ShopEnv 槽位与 ShopperServer 对话内存，杜绝并发 GRPO 下的环境池泄漏。
3. **防死循环与防无限追问**：
   - 限制单条轨迹最多 `SHOP_MAX_SHOPPER_TURNS` 次 `ask_shopper` 调用，达到上限后由 Shopper 催促 Agent 直接挑选最合适商品下单，避免小模型陷入无限寒暄而不调用 `click[buy now]`。
