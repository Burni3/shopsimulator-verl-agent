# 问题与排错实录（Slime → veRL 迁移 & 多轮用户交互方案）

本文档记录在 **NVIDIA A100-40GB** 与 **NVIDIA RTX PRO 6000 Blackwell 96GB**（Google Colab）上完整打通 **方案一（单轮迁移）** 与 **方案二（多轮用户交互）** 的 SFT + 在线 GRPO 全流程期间，真实遇到并已验证修复的全部问题。

---

## 一、Slime → veRL 0.10 迁移与基础训练阶段问题（共 10 项）

### 1. `verl 0.10.0.dev` `--no-deps` 安装缺失纯 Python 依赖
- **现象**：为保护预编译的 `PyTorch 2.11+cu129`、`SGLang 0.5.15.post1`、`FlashAttn` 和 `FLA` 不被覆盖，使用 `pip install --no-deps -e verl` 安装后，依次触发：
  - `ModuleNotFoundError: No module named 'cachetools'`（`verl/workers/rollout/router.py`）
  - `ModuleNotFoundError: No module named 'transfer_queue'`（`verl/trainer/main_ppo.py`）
- **根因**：`verl 0.10` 引入了 `cachetools` 与 `TransferQueue==0.1.12` 作为异步 Rollout 与 `TaskRunnerV1` 的硬依赖。
- **修复**：在 [scripts/setup_verl_colab.sh](../scripts/setup_verl_colab.sh) 中显式安装这组纯 Python 依赖（不触碰 PyTorch/SGLang/CUDA 扩展）。

### 2. `verl 0.10` 移除 `fsdp_sft_trainer`，统一重构为 `sft_trainer`
- **现象**：早期 veRL 文档中的 `python -m verl.trainer.fsdp_sft_trainer` 与 `sft_trainer.yaml` 在 `verl 0.10.0.dev` 中已不存在，统一替换为 `verl.trainer.sft_trainer` + `sft_trainer_engine.yaml`。
- **关键配置变化**：
  - `model.partial_pretrain` → `model.path`
  - `data.multiturn.messages_key` → `data.messages_key` / `data.tools_key` / `data.enable_thinking_key`
  - `engine=fsdp` + `engine.model_dtype=bf16`
  - 新增 `checkpoint.save_contents='["hf_model"]'`，SFT 结束直接落盘标准 HuggingFace 目录（`model-00001-of-00001.safetensors` + tokenizer + `chat_template.jinja`），无需再像 Slime/Megatron 那样做 `torch_dist ↔ HF` 权重转换。
- **修复**：已同步更新 [scripts/run_sft_single.sh](../scripts/run_sft_single.sh) 与 [scripts/run_sft_multiturn.sh](../scripts/run_sft_multiturn.sh)。

### 3. PyArrow Parquet 异构工具参数 vs Qwen3.5 Jinja 模板类型冲突
- **现象**：
  - `shop_reset` 的参数为空字典 `{}`，`shop_act` 为 `{"action": ...}`，`ask_shopper` 为 `{"message": ...}`。PyArrow 写 Parquet 时不支持空 struct `{}`，且会把异构工具参数合并成带 `None` 占位键的联合 struct。
  - 若为了规避 PyArrow 而把 `tool_calls[].function.arguments` 存成 JSON 字符串直接喂给 Qwen3.5 tokenizer，Jinja 模板会直接崩溃：`TypeError: Can only get item pairs from a mapping.`。
  - 同时 `tools` 字段若直接以 JSON 字符串传给 `MultiTurnSFTDataset`，`transformers` 会报 `ValueError: Tools should either be a JSON schema, or a callable function...`。
- **修复**：在 [pi_verl_shop/prepare_verl_data.py](../pi_verl_shop/prepare_verl_data.py) 中统一将 `arguments` 与 `tools` 序列化为 JSON 字符串写入 Parquet（100% PyArrow 安全），再通过自定义数据集类 [pi_verl_shop/sft_dataset.py](../pi_verl_shop/sft_dataset.py)（`ShopMultiTurnSFTDataset`，经 `data.custom_cls` 注入 veRL）在加载与 `__getitem__` 时还原为精确的 Python `dict` / `list`。

### 4. veRL 默认 `MultiTurnSFTDataset` 逐条 tokenize 与 Qwen3.5 Jinja 模板死锁
- **现象**：veRL 默认 `MultiTurnSFTDataset.__getitem__` 逐条对单条 `[system]` 消息调用 `apply_chat_template`：
  1. 首次调用触发 Qwen3.5 模板校验：`jinja2.exceptions.TemplateError: No user query found in messages.`；
  2. `verl/utils/tokenizer/chat_template.py` 捕获异常后插入前置 `dummy_user`，拼成 `[user, system]` 再次渲染；
  3. 触发 Qwen3.5 模板第二条校验：`jinja2.exceptions.TemplateError: System message must be at the beginning.`，直接死锁崩溃。
- **修复**：在 [pi_verl_shop/sft_dataset.py](../pi_verl_shop/sft_dataset.py) 中重写 `__getitem__`，对整条完整多轮会话**一次性**调用 `apply_chat_template(..., enable_thinking=False)`，随后精确扫描每个 `<|im_start|>assistant\n ... <|im_end|>` 片段生成 `loss_mask`，并自动跳过模板注入的空 `<think>\n\n</think>\n\n` 前缀。
- **验证结果**：单轮与多轮 SFT 均一次性通过 smoke test 与全量训练，实测可训练 token 精准覆盖每一轮 `<tool_call>...</tool_call><|im_end|>`，完全屏蔽 `system`/`user`/`tool`/空 `<think>` 块。

### 5. Slime 多片段 Fork vs veRL 单序列 `AgentLoopOutput`（Pi 上下文裁剪引发的 TITO 偏移）
- **现象**：原 `pi-slime-shopsimulator` 的 `shop_extension.ts` 会在每轮请求前把较早的 `shop_act` 工具结果回溯替换为 `[旧的 shop_act 工具结果已裁剪]`。Slime 通过 `TrajectoryManager` 检测前缀漂移并把一条轨迹 fork 成多个 `Sample`；但 veRL 的 `AgentLoopOutput` 要求单条轨迹对应**单条前缀单调的 `(prompt_ids, response_ids, response_mask, response_logprobs)`**，若中途篡改历史内容会导致 actor 重算 log-prob 时出现严重 off-policy 漂移。
- **修复**：
  1. 在 veRL 模式下设 `SHOP_CONTEXT_KEEP_ACT_RESULTS=0` 关闭回溯篡改，改为观察到达时做定长截断（`SHOP_MAX_OBS_CHARS=1800`），既控制长度又不破坏历史前缀；
  2. 在 [pi_verl_shop/verl_openai_adapter.py](../pi_verl_shop/verl_openai_adapter.py) 中维护每会话的精确增量 token 流 `running_ids`：首轮渲染 `[system, user] + tools`，后续每轮**仅对新增工具结果做增量 delta-tokenization** 并直接追加到 `running_ids`（`response_mask=0`），完全不重编码历史 assistant 输出。
- **验证结果**：单轮 GRPO `training/rollout_actor_probs_pearson_corr = 0.99956 ~ 0.99986`、`ppl_ratio = 0.9993 ~ 1.0006`；多轮 GRPO `pearson_corr = 0.99987 ~ 0.99993`，几乎零漂移。

### 6. SGLang FlashInfer JIT 报错 `FileNotFoundError: 'ninja'`
- **现象**：GRPO 启动后 Ray、FSDP Actor/Ref 与 SGLang 权重加载全部正常，但在 SGLang 初始化 FlashInfer 内核时报错 `FileNotFoundError: [Errno 2] No such file or directory: 'ninja'`。
- **根因**：`run_grpo_*.sh` 直接通过绝对路径调用 `${VERL_PYTHON}`，但未将 `micromamba/envs/slime/bin`、`CUDA_HOME`、`LD_LIBRARY_PATH` 导出到子进程 `PATH`，导致 Ray Worker 找不到 micromamba 环境里的 `ninja` 与 `libcudart.so`。
- **修复**：在 [scripts/run_grpo_single.sh](../scripts/run_grpo_single.sh) 和 [scripts/run_grpo_multiturn.sh](../scripts/run_grpo_multiturn.sh) 顶部显式补齐 `CUDA_HOME`、`PATH` 与 `LD_LIBRARY_PATH`。

### 7. veRL 0.10 `TaskRunnerV1._compute_metrics` 报 `TypeError: int(None)`（`min_global_steps`）
- **现象**：方案一 GRPO 完整跑完 Step 1 的 16 条实时 rollout 与 actor 反向传播更新后，在汇总指标阶段报错：
  `min_global_steps = np.array([tag["min_global_steps"] for tag in batch.tags], dtype=int)` → `TypeError: ... not 'NoneType'`。
- **根因**：`verl 0.10` 的 `TaskRunnerV1` 用于计算异步轨迹 staleness，要求自定义 `AgentLoopBase` 返回的 `AgentLoopOutput.extra_fields` 中必须包含整型的 `min_global_steps` 与 `max_global_steps`（由 `LLMServerClient.generate()` 的 `TokenOutput.extra_fields` 提供）。
- **修复**：在 [pi_verl_shop/verl_openai_adapter.py](../pi_verl_shop/verl_openai_adapter.py) 中汇总每轮生成的 `min_global_steps`/`max_global_steps`，并在 [pi_verl_shop/agent_loops.py](../pi_verl_shop/agent_loops.py) 中写入 `AgentLoopOutput.extra_fields`（未生成任何 turn 的异常轨迹兜底为 `0`）。

### 8. 高并发首步竞态：`VerlOpenAIAdapter.ensure_started()` 异步双重检查锁缺陷
- **现象**：单轮与多轮 GRPO 实跑中，Step 1 总 token 数都只有 `3,204` / `3,524`（仅 1/16 条进入多轮，其余 15 条 `response_length=1`），而从 Step 2 开始全部 16/16 条瞬间正常（`51,681 ~ 54,530` tokens）。
- **根因**：排查源码定位到 `ensure_started()` 中的经典异步双重检查锁 bug：
  - 协程 #1 进入锁后先赋值 `self._site = web.TCPSite(...)`，再执行 `await self._site.start()` 让出事件循环；
  - 其余 15 个并发协程此时执行外层快速检查 `if self._site is not None: return self.base_url`，拿到尚未赋值的空字符串 `""`，导致 Pi 收到非法 `baseUrl="/v1"` 直接退出；
  - 待 Step 1 结束时 `self.base_url` 已赋值完毕，故 Step 2–4 全部正常。
- **修复**：在 [pi_verl_shop/verl_openai_adapter.py](../pi_verl_shop/verl_openai_adapter.py) 中改为守卫 `if self.base_url:`，且仅在 `await site.start()` 完成后最后赋值 `self.base_url`；同时在 [pi_verl_shop/agent_loops.py](../pi_verl_shop/agent_loops.py) 中对每种模式首次 Pi 扩展加载增加 `_PI_WARMUP_LOCK` 防止 `jiti` 首次编译缓存竞争。

### 9. ShopSimulator 服务启动环境（`PYTHONPATH` 与 `libjvm.so`）及网络清理告警
- **现象**：
  - 直接在 `ShopSimulator/shop_env` 下运行 `shop_env/pack_api.py` 报 `ModuleNotFoundError: No module named 'web_agent_site'`；
  - 修复 `PYTHONPATH` 后 `pyserini` / `pyjnius` 报 `Unable to find libjvm.so`；
  - GRPO 结束回收环境时 aiohttp 打印 `Unclosed connection` 与 Pi 提前退出时的 `ClientConnectionResetError`。
- **修复**：
  - [scripts/start_services.sh](../scripts/start_services.sh) 自动注入 `PYTHONPATH` 并通过 `find` 自动定位 `libjvm.so` 导出 `JVM_PATH` 与 `JAVA_HOME`（实测 4s 拉起 20 槽环境池）；
  - `_release_env` / `_release_shopper` 使用 `async with client.post(...) as resp: await resp.read()` 完整释放连接，SSE 写入捕获 `ConnectionResetError`（方案二日志已 0 告警）。

### 10. 小规模验证集触发 veRL SFT `val/loss: nan` 与大显存调优
- **现象**：方案二 SFT 实跑时 21 条轨迹按 10% 切分仅留 2 条验证样本（小于 `batch_size=4`），导致验证 dataloader 产出 0 个 batch，打印 `val/loss: nan`（不影响训练和 HF 权重导出）。
- **修复**：在 [pi_verl_shop/prepare_verl_data.py](../pi_verl_shop/prepare_verl_data.py) 新增 `--min-val-rows 4`（默认保证验证集不少于 4 条）。
- **显存利用率说明**：
  - 脚本默认采用兼容 **40GB A100** 的保守配置（`OFFLOAD=1` 开启 FSDP param/optimizer CPU offload、`enable_gradient_checkpointing=true`、`SGLANG_MEM=0.45`），在 96GB Blackwell 上 SFT 峰值仅 `29.0 / 95.0 GB`、GRPO 峰值仅 `41.2 / 95.0 GB`。
  - 已在 [scripts/run_grpo_single.sh](../scripts/run_grpo_single.sh) 与 [scripts/run_grpo_multiturn.sh](../scripts/run_grpo_multiturn.sh) 开放 `OFFLOAD=0` 与 `SGLANG_MEM=0.65` 开关，96GB 大显存卡可直接关闭 CPU offload 进一步提速。

---

## 二、方案二（多轮用户交互：Shopper + Agent + ShopEnv）特有问题（共 4 项）

### 11. ShopEnv 页面观察默认泄露隐藏目标（防作弊处理）
- **问题**：ShopSimulator 文本环境的 `interact` 每次返回的页面观察均带有 `Instruction: [SEP] <完整目标描述> [SEP] <页面内容>`。若直接透传给 Agent，Agent 可以不调 `ask_shopper` 直接从搜索/商品页读出隐藏目标。
- **修复**：在 [pi_verl_shop/shop_multiturn_extension.ts](../pi_verl_shop/shop_multiturn_extension.ts) 中严格复刻上游 `ShopSimulator/multi_eval/agent.py:process_observation` 的 `stripLeakedInstruction()`，仅在 `shop_reset` 将隐藏 `instruction` + `goal_options` 发给 `ShopperServer`，所有 `shop_act` 返回均剥离 `Instruction` 头部。

### 12. 三方高并发会话隔离与防资源泄漏
- **问题**：在线 GRPO 每步同时运行 16 条三方交互轨迹，若 `ShopSimulator` 槽位与 `ShopperServer` 对话历史没有统一会话键和异常兜底释放，很快就会打满 20 槽环境池或内存泄漏。
- **修复**：三方共用唯一 `rollout_session_id`；`shop_multiturn_extension.ts` 在 `done`/`over` 和 `session_shutdown` 时双端释放，`agent_loops.py` 的 `finally` 再做二次兜底释放；`ShopperServer` 附带 TTL 自动回收。实测跑完 32 题采集 + 64 条在线 GRPO 后，`ShopSimulator` 保持 **`20/20 free`**、`ShopperServer` 保持 **`active_sessions=0`**。

### 13. 追问开销与环境交互共享步数预算
- **现象**：32 题多轮教师采集中，24 题通过（75.0%，平均 `reward=0.8973`，平均 `ask_shopper=2.08` 次），未通过的 8 题里绝大多数表现为 `ask_shopper` 问了 4–7 轮后又执行 16–23 轮 `shop_act`，在撞上 `max_turns=28` 上限前仍未执行 `click[buy now]`。
- **应对**：
  1. 在 `shop_multiturn_extension.ts` 中强制限制 `SHOP_MAX_SHOPPER_TURNS=8`，达到上限由模拟购物者主动催促下单，杜绝小模型无限寒暄；
  2. 系统提示词与筛选出的高质量 SFT 轨迹重点引导 Agent 在 1–3 轮内合并追问核心属性（品类/品牌/核心参数/预算/规格），并在轮数耗尽前果断执行 `click[buy now]`。

### 14. 在线 GRPO 中 User Simulator 延迟成为 Rollout 主瓶颈
- **现象**：对比实跑耗时：
  - 方案一（单轮）GRPO 的生成耗时 `timing_s/gen` 仅 **`8.8 ~ 10.8s/step`**（单步总计 `22.5 ~ 24.8s`）；
  - 方案二（多轮，外部 `gpt-6.1-terra` API 作为 ShopperServer）的 `timing_s/gen` 增至 **`24.8 ~ 66.8s/step`**（单步总计 `44.1 ~ 80.8s`，不含末尾保存 checkpoint）。全程共调用外部 Shopper API **256 次，0 报错、0 触发规则兜底**。
- **生产优化建议**：大规模（如 `rl_500`）训练方案二时，可将 `ShopperServer` 的 `--base-url` 指向独立部署的本地开源模型（如另一张卡上的 Qwen2.5/3-7B/14B SGLang 服务），彻底消除公网 API 延迟与按 token 计费成本。
