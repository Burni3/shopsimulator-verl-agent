# veRL vs Slime Benchmark on `vocab49k` (`Qwen/Qwen3.5-2B`, ShopSimulator)

All evaluations were run on the identical held-out benchmark `data/tasks_v2/official_test_200.jsonl` (200 tasks, `k=1`, single-turn user instruction mode). Both frameworks trained on the same 420 accepted teacher trajectories (`teacher_sft_512`) and the same 500 RL tasks (`data/tasks_v2/rl_500.jsonl`, 1 epoch = 100 steps × batch 5 × group 4 = 2,000 rollouts).

All veRL runs and Slime `gspo_vocab49k` ran on identical **NVIDIA RTX PRO 6000 Blackwell Server Edition (97.9 GB VRAM)** hardware.

## 1. Official 200-Task Evaluation Comparison (`official_test_200.jsonl`, `k=1`)

| Run | Framework | Vocab | Eval `keep` | `r_loose` | `r_hard` | **`r_success`** | `right_product` | `r_option` | `r_att` | `r_price` | `done_rate` | Train Time | Eval Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sft_base_vocab49k_1ep` | Slime (Megatron) | 49k | 3 | 0.5334 | 0.2176 | 17.5% | 32.5% | 0.2608 | 0.5806 | 0.705 | 99.0% | 21.8m (1307s) | — |
| `sft_v2_clean_vocab49k_ep2` | Slime (Megatron) | 49k | 3 | 0.6349 | 0.3152 | 27.0% | 44.0% | 0.3383 | 0.6774 | 0.840 | 99.5% | 15.0m (902s) | — |
| `verl_sft_vocab49k_1ep` | veRL 0.10 (FSDP) | 49k | 0 | **0.6033** | **0.2857** | **25.0%** | **44.0%** | **0.3133** | **0.6551** | **0.745** | 94.0% | **6.2m (369s)** | **58s** |
| `verl_sft_vocab49k_3ep` | veRL 0.10 (FSDP) | 49k | 0 | 0.6069 | 0.4137 | 38.5% | 47.5% | 0.4433 | 0.6307 | 0.700 | 80.0% | 12.1m (727s) | 163s |
| `gspo_vocab49k` (100 steps) | Slime (Megatron) | 49k | 3 | 0.7003 | 0.3974 | 35.0% | 52.0% | 0.4100 | 0.7515 | 0.855 | 96.5% | 161.3m (9680s) | 282s |
| `author_grpo` (100 steps) | Slime (Megatron) | 248k | 3 | 0.7168 | 0.4404 | 40.0% | 54.0% | 0.4533 | 0.7635 | 0.875 | 95.5% | — | — |
| **`verl_grpo_vocab49k` (100 steps)** | **veRL 0.10 (FSDP)** | **49k** | **0** | **0.7896** | **0.5657** | **53.0%** | **62.5%** | **0.5933** | **0.8295** | **0.875** | **98.5%** | **39.3m (2360s)** | **47s** |
| **`verl_grpo_vocab49k` (cross-check)** | **veRL 0.10 (FSDP)** | **49k** | **3** | **0.7977** | **0.5667** | **53.0%** | **62.0%** | **0.5892** | **0.8370** | **0.900** | **98.5%** | *(same ckpt)* | **72s** |
| `slime_r2_cispo_credit_g8` (125 steps, G=8) | Slime (Megatron) | 49k | 3 | 0.7363 | 0.4681 | 43.0% | 55.0% | 0.5025 | 0.7766 | 0.885 | 100.0% | 77.4m (4642s) | 154s |
| `verl_r2_cispo_credit_g8` (125 steps, G=8) | veRL 0.10 (FSDP) | 49k | 0 | 0.7378 | 0.4612 | 44.0% | 58.0% | 0.4892 | 0.7814 | 0.865 | 100.0% | 71.7m (4303s) | — |
| `verl_r2_cispo_credit_g8` (cross-check) | veRL 0.10 (FSDP) | 49k | 3 | 0.7326 | 0.4549 | 41.5% | 56.0% | 0.4808 | 0.7769 | 0.865 | 100.0% | *(same ckpt)* | — |

## 2. Key Takeaways & Attribution

1. **Strict 1-Epoch SFT Alignment (`sft_base_vocab49k_1ep` vs `verl_sft_vocab49k_1ep`)**:
   - On the exact same 420 accepted trajectories and 1 epoch, veRL whole-trajectory SFT outperformed Slime turn-level SFT across every quality metric: `r_loose` **+7.0 pt** (`0.6033` vs `0.5334`), `r_hard` **+6.8 pt** (`0.2857` vs `0.2176`), `r_success` **+7.5 pt** (`25.0%` vs `17.5%`), `right_product` **+11.5 pt** (`44.0%` vs `32.5%`), while training **3.54× faster** (`369s` vs `1307s`).
   - Running 3 epochs (`verl_sft_vocab49k_3ep`) further lifted `r_hard` (`0.2857 -> 0.4137`) and `r_success` (`25.0% -> 38.5%`) at the cost of slight `done_rate` overfitting (`94.0% -> 80.0%`), which online GRPO immediately repaired (`80.0% -> 98.5%`).

2. **GRPO Quality & Eval-Protocol Cross-Check**:
   - `verl_grpo_vocab49k` achieved **`r_success = 53.0%`** and **`r_hard = 0.5657`**, outperforming Slime `gspo_vocab49k` by **+18.0 pt** (`53.0%` vs `35.0%`) and full-vocab `author_grpo` by **+13.0 pt** (`53.0%` vs `40.0%`).
   - Cross-checking the exact same checkpoint under Slime's `KEEP_ACT_RESULTS=3` evaluation shell yielded **`r_loose = 0.7977`, `r_hard = 0.5667`, `r_success = 53.0%`, `r_price = 0.900`**, confirming the gains come from learned policy quality rather than an evaluation-shell advantage.
   - Average `shop_act` calls dropped from `9.19` (SFT) to **`4.96`** (`keep=0`) / **`5.65`** (`keep=3`), showing more decisive search-to-purchase behavior.

3. **4.10× RL Speedup & TITO Alignment**:
   - Full 100-step GRPO took **`2,360s` (39.3 min)** on RTX PRO 6000 96GB vs **`9,680s` (161.3 min)** for Slime `gspo_vocab49k` on identical hardware (**4.10× faster**; `17–22s/step`, `~3,900–4,280 tok/s`).
   - Main speedup drivers:
     - Monotonic append-only context (`KEEP_ACT_RESULTS=0`) -> 1 full TITO sequence per trajectory (`trajectory_spans=1.0`) instead of 5–10 retroactively rewritten fragments, enabling 100% SGLang RadixAttention prefix-cache hits (`6.7s` per 20-rollout generation, `47s` per 200-task eval).
     - Resident FSDP (`OFFLOAD=0`, `SGLANG_MEM=0.65`, ~78/98 GB VRAM) -> `0.56s` GPU-internal weight sync without Megatron colocate CPU offload/onload overhead.
   - TITO logprob fidelity stayed near-exact across all 100 steps (`rollout_actor_probs_pearson_corr = 0.994–0.9998`, `ppl_ratio ≈ 1.0000`).

4. **96GB VRAM Profiling Findings for Qwen3.5-2B (`vocab49k`, `max_length=16384`)**:
   - `GRAD_CKPT=false` (even at `MAX_TOKEN_LEN_PER_GPU=16384`) hits **91.18 GB allocated / 93.70 GB reserved** and OOMs at `94.88 / 94.97 GiB` on 16k-token trajectories due to Qwen3.5's 18 GatedDeltaNet linear-attention layers.
   - Safe high-utilization 96GB SFT profile (`scripts/run_sft_*.sh`): **`GRAD_CKPT=true` + `MAX_TOKEN_LEN_PER_GPU=49152`** (`3× MAX_LENGTH`), achieving **100% GPU utilization**, **`30.64 GB` allocated / `35.27 GB` reserved (`39.4 GB` nvidia-smi)**, zero OOM, and `369s` per epoch.
   - High-utilization 96GB GRPO profile: **`OFFLOAD=0` + `SGLANG_MEM=0.65` + `GRAD_CKPT=true`**, holding **`~77.5 / 97.9 GB` VRAM** and **91–99% GPU utilization** with zero OOM across all 100 steps.

5. **Strict 1-to-1 Framework Parity on R2 CISPO + Phase/GiGPO Credit Assignment (`verl_r2_cispo_credit_g8`)**:
   - Starting from the exact same Slime `sft_v2_clean_vocab49k_ep2` checkpoint (`27.0% r_success`), reproducing the exact `G=8` CISPO + phase-decomposed & same-ASIN GiGPO turn-level credit assignment (`pi_verl_shop/credit_assignment.py` + `pi_verl_shop/main_ppo_gigpo.py`) yields **`44.0%` (`keep=0`) / `41.5%` (`keep=3`)** with `done_rate = 100.0%` in `71.7 min`, matching Slime R2 (`43.0%`, `77.4 min`).
   - Comparing `verl_grpo_vocab49k` (`53.0%` from whole-trajectory veRL SFT) vs `verl_r2_cispo_credit_g8` (`44.0%` from Slime turn-level SFT v2) confirms that **whole-trajectory monotonic `keep=0` SFT + standard GRPO** delivers a substantially stronger cold start and RL ceiling than turn-level SFT + shaped reward.

## 3. Raw Result Artifacts

All raw per-task JSON outputs and training logs are archived in `results/01_vocab49k_vs_slime/`:
- `grpo_vocab49k/`: `eval_v49k_sft_1ep_200.json`, `eval_v49k_sft_3ep_200.json`, `eval_v49k_grpo_200.json`, `eval_v49k_grpo_200_keep3.json`, `vocab49k_comparison_summary.json`, and training logs
- `gigpo_cispo_r2/`: `eval_verl_r2_gigpo_200_keep0.json`, `eval_verl_r2_gigpo_200_keep3.json`, `summary.json`, `train.log`
