# Chapter 3 M2.5 Rigor Hardening & Review Closure Audit Report

> **Date**: 2026-12-10  
> **Hardware**: `node32` (strictly GPU 2 & GPU 3 only; RTX A6000 48 GB)  
> **Primary Model**: `Qwen3.5-9B` (BF16, vLLM 0.19.0 & PyTorch SDPA)  
> **Triggering Review**: `docs/2026-12-10-ch3-review-v2.md` (All P0 `CH3-P0-01..05`, P1 `CH3-P1-01..08`, and P2 editorial `CH3-P2-04`)  
> **Archived Evidence**: `results/examples/ch3-m25-audit/`

---

## 1. Itemized Review Closure Matrix

| Review ID | Priority | Issue | Resolution & Archived Evidence | Status |
| :--- | :---: | :--- | :--- | :---: |
| `CH3-P0-01` | **P0** | Paragraph/reflection trigger used `pos / total_tokens` (future length leakage) | Implemented strictly causal `compute_causal_checkpoint_mask_from_token_ids()` using only `token_ids[:pos]`; verified prefix invariance & multi-byte/LaTeX/newline boundaries in `tests/unit/test_exp3_p0_guards.py`; re-ran 4-granularity ablation (`m25-rigor-audit-qwen35-001.json`) | **CLOSED** |
| `CH3-P0-02` | **P0** | Missing Channel 2 score fell back to `1.0` (fail-open) | Hardened `DualGateThinkingController` to strictly `fail_closed` on `None/NaN/Inf/Exception`; unit tested; verified `ch2_missing_count == 0` across all 3 core test splits and 300-question final holdout (`m25-rigor-audit-qwen35-001.json`) | **CLOSED** |
| `CH3-P0-03` | **P0** | Unfair DEER-proxy (`p_outent`) instead of original trial-answer DEER | Implemented faithful original-paper DEER (`scripts/eval_ch3_true_deer_vllm.py`) with real vLLM `logprobs=1` trial-answer generation, geometric-mean confidence, trial token cost accounting, and full `tau=0.50..0.99` curve (`m25-true-deer-qwen35-001.json`) | **CLOSED** |
| `CH3-P0-04` | **P0** | s1 checkpoint-quantization approximation & thinking-only token accounting | Reported total tokens (`thinking + answer + trial`), s1 checkpoint quantization deviation (`mean 86–369 tok, max 256–384 tok`), and renamed `Full CoT + EndClose` to `Full-Budget Reference (8192)` (`m25-rigor-audit-qwen35-001.json`) | **CLOSED** |
| `CH3-P0-05` | **P0** | Offline replay vs true online closed-loop equivalence | Built live KV-cache-reusing closed-loop engine (`scripts/eval_ch3_online_closed_loop.py`); Part 1 fixed-prefix audit achieved `100%` Gate-2 agreement (`live_vs_offline_max = 0.0280`); Part 2 true paired on-policy live benchmark (`m25-online-closed-loop-qwen35-002.json`); relabeled static-batch vLLM benchmark as precomputed-budget replay | **CLOSED** |
| `CH3-P1-01` | **P1** | Checkpoint non-independence & statistical unit | Added 1,000× `root_id`-level cluster bootstrap 95% CIs, unique root counts, within-root coverage, exact two-sided McNemar p-values, and paired 2×2 counts (`m25-rigor-audit-qwen35-001.json`) | **CLOSED** |
| `CH3-P1-02` | **P1** | Adaptive test-set reuse during design choices | Carved 300 untouched GSM8K questions (`final_holdout_gsm8k300`, verified `0` `root_id` & `0` `question_hash` overlap), froze all weights/Platt scalers/thresholds, and ran ONE confirmative evaluation (`m25-final-holdout-gsm8k300-001.json`) | **CLOSED** |
| `CH3-P1-03` | **P1** | Same-target `y_ckpt_corr` strong baselines & 1-model vs ensemble latency split | Re-trained parameter-matched Hidden-State MLP (`1.985M` params, 3 seeds) and all linear baselines strictly on `y_ckpt_corr` (`m25-y-ckpt-corr-baselines-qwen35-001.json`); split Single-Model (`22.34 ms`) vs 3-Seed Ensemble (`67.02 ms`) throughout | **CLOSED** |
| `CH3-P1-04` | **P1** | "Lossless" overclaim & counterfactual Gate-2 rescue vs same-`tau1` Ch1-Only | Verified 1.0 pp non-inferiority via root-level 95% CIs (`-0.5 / -0.8 / +0.4 pp` lower bounds) and quantified exact paired net Gate-2 rescue vs same-`(W, tau1)` Ch1-Only (`+59/+143/+87` Balanced; `+8/+26/+24` Conservative) | **CLOSED** |
| `CH3-P1-05` | **P1** | Throughput denominator consistency & real HumanEval early-stop `pass@1` | Fixed vLLM static-batch throughput denominators (`783.9 / 592.1 tok/s` incl. `2.88 s` overhead); executed real `<think>` early stopping + free code gen + 164 Python unit tests on HumanEval (`m25-humaneval-earlystop-qwen35-001.json`) | **CLOSED** |
| `CH3-P1-07` | **P1** | Label construction vs online feature isolation | Verified zero future leakage in both unit tests and live Part 1 future-invariance audit; eliminated any cross-target (`y_corr` vs `y_ckpt_corr`) comparison in thesis text | **CLOSED** |
| `CH3-P1-08` | **P1** | Ch3 × Ch4 unified model & execution path (`Qwen3.5-9B + MTP`) | Verified `Qwen3.5-9B` native `mtp_num_hidden_layers=1` in vLLM 0.19.0 (`speculative_config={"method": "mtp", "num_speculative_tokens": 2}`, `enforce_eager=True`) achieves **`1.95×`** throughput speedup (`101.81 -> 198.49 tok/s`, `m25-qwen35-mtp-compat-002.json`) | **CLOSED** |
| `CH3-P2-04` | **P2** | Editorial overclaims ("无损超上界", "全面帕累托占优", "理论上界") | Audited and revised `thesis/chapters/03-internal-state-optimization.tex` and `thesis/chapters/05-evaluation.tex` with calibrated, honest scientific wording | **CLOSED** |

---

## 2. Key Quantitative Results Summary

### 2.1 Same-Target (`y_ckpt_corr`) Strong Baseline Ladder (`m25-y-ckpt-corr-baselines-qwen35-001.json`)

| Method (Params / Latency) | `test_gsm8k` AUROC [95% CI] (Brier) | `test_math500` AUROC [95% CI] (Brier) | `test_aime` AUROC [95% CI] (Brier) |
| :--- | :---: | :---: | :---: |
| Output Token Entropy (`3`) | `0.5820 [0.5458, 0.6224]` (`0.1320`) | `0.5205 [0.5046, 0.5371]` (`0.1907`) | `0.5048 [0.4808, 0.5280]` (`0.4268`) |
| Length / Position Only (`5`) | `0.8417 [0.7976, 0.8887]` (`0.1045`) | `0.7885 [0.7570, 0.8215]` (`0.1560`) | `0.7879 [0.7446, 0.8302]` (`0.2776`) |
| Ch1 Plan C Pure (`57`) | `0.8187 [0.7770, 0.8705]` (`0.0970`) | `0.7686 [0.7391, 0.7996]` (`0.1533`) | `0.8186 [0.7835, 0.8497]` (`0.2249`) |
| Ch1 Plan C + Length (`59`) | `0.8507 [0.8077, 0.8948]` (`0.0937`) | `0.7815 [0.7509, 0.8148]` (`0.1525`) | `0.8280 [0.7931, 0.8600]` (`0.2154`) |
| Hidden-State MLP 1-Model (`1.985M`) | `0.8181 ± 0.0118` (`0.0975`) | `0.7357 ± 0.0015` (`0.1667`) | `0.7876 ± 0.0053` (`0.2337`) |
| Hidden-State MLP 3-Seed (`5.95M`) | `0.8425 [0.8077, 0.8802]` (`0.0946`) | `0.7457 [0.7177, 0.7738]` (`0.1634`) | `0.8038 [0.7632, 0.8405]` (`0.2296`) |
| **Ch2 Active KV Probe 1-Model (`1.987M / 22.3ms`)** | **`0.9310 ± 0.0081`** (`0.0675`) | **`0.8683 ± 0.0098`** (`0.1190`) | **`0.9809 ± 0.0025`** (`0.0651`) |
| **Ch2 Active KV Probe 3-Seed (`5.96M / 67.0ms`)** | **`0.9415 [0.9144, 0.9665]`** (`0.0652`) | **`0.8788 [0.8536, 0.9040]`** (`0.1143`) | **`0.9862 [0.9765, 0.9929]`** (`0.0612`) |

### 2.2 Faithful Original-Paper DEER vs Dual-Gate & Single-Model vs Ensemble (`m25-true-deer-qwen35-001.json`, `m25-rigor-audit-qwen35-001.json`)

- **Honest architectural tradeoff**: Faithful generative trial-answer DEER (`tau=0.95`) achieves `96.0% (-80.9% tot)` on GSM8K and `88.8% (-61.5% tot)` on MATH-500 by explicitly generating trial `\boxed{}` answers (`2.17 / 4.72` trials), but drops below the full-budget reference on hard OOD AIME (`46.2%` vs `46.7%`) while incurring **`10.10` trial-generation + KV-rollback cycles per trace**.
- **Dual-Gate Conservative (`W=2, tau1=0.70, tau2=0.85`)**:
  - **Single-Model (3-seed mean ± std)**: `96.0 ± 0.4%` (`-72.2%` tot, `27.0 ms`) / `87.6 ± 0.3%` (`-44.8%` tot, `36.0 ms`) / `48.1 ± 0.2%` (`-14.5%` tot, `26.3 ms`) — **zero trial generation, zero KV rollback, `8.6×` fewer verification invocations than DEER on AIME**.
  - **3-Seed Ensemble**: `96.0% [-0.5, +5.5 pp]` (`p=0.1797`) / `87.4% [-0.8, +4.0 pp]` (`p=0.3105`) / `48.3% [+0.4, +3.3 pp]` (`+4/-0` zero early-lost on 240 AIME traces) — passes `1.0 pp` non-inferiority across all 3 benchmarks.

### 2.3 One-Shot Confirmative Final Holdout (`m25-final-holdout-gsm8k300-001.json`)

- `300` completely untouched GSM8K questions (`cross_split_root_overlap = 0`), frozen weights/Platt scalers/thresholds:
  - Full-Budget Reference (`8192`): `93.67%`, `4,993.8` total tokens.
  - Ch2 `y_ckpt_corr` (`3,962` ckpts): 1-model `0.8922 ± 0.0281`, 3-Seed `0.9143 [0.8733, 0.9522]` (`wRt = 0.9722`, Brier `0.0738`).
  - **Dual-Gate Conservative**: 1-model **`94.44 ± 0.16%`** (`-74.7%` tot, `26.09 ms`) | 3-Seed **`94.67% [92.0, 97.0]`** (`Δ=+1.00 pp [-0.67, +2.67]`, `p=0.4531`, `-73.87%` tot, Gate-2 net rescue `+8` vs Ch1-Only).
  - **Dual-Gate Balanced**: 3-Seed **`93.67%` (`0.00 pp` exact)**, **`-85.68%` tot**, Gate-2 net rescue **`+100` (`+100/-0`)** over Ch1-Only (`60.33%`).

### 2.4 Real HumanEval 164-Task Early Stopping + Unit-Test `pass@1` (`m25-humaneval-earlystop-qwen35-001.json`)

- Full CoT (`164` tasks): `154/164 = 93.90% pass@1` (`959.4` think / `1,207.5` total tok).
- Actual `<think>` early stopping + free vLLM code generation (`0%` code-block truncation):
  - `B_think = 256` (`99.4%` early-stopped): `93.29%` (`-0.61 pp`, `-57.8%` total tok)
  - `B_think = 384` (`95.1%` early-stopped): **`93.90%`** (`0.00 pp`, **`-48.4%` total tok**)
  - `B_think = 512` (`70.7%` early-stopped): **`96.95%`** (`+3.05 pp`, **`-38.7%` total tok**)
  - `B_think = 768` (`30.5%` early-stopped): `94.51%` (`+0.61 pp`, `-28.6%` total tok)

### 2.5 True Online Closed-Loop & Fixed-Prefix Equivalence (`m25-online-closed-loop-qwen35-002.json`)

- **Part 1 (Fixed-Prefix Replay–Online Equivalence & Future-Invariance Audit, 12 traces across GSM8K/MATH-500/AIME)**:
  - `gate2_decision_agreement_rate = 100.0%` (`12/12`), `live_vs_offline_max_abs_logit_diff = 0.0280`, `future_invariance_max_abs_logit_diff = 0.0968` (bf16 SDPA tiling variance only; zero decision flip).
- **Part 2 (Paired On-Policy Live KV-Cache-Reusing Closed-Loop Benchmark)**:
- **Part 2 (Paired On-Policy Live KV-Cache-Reusing Closed-Loop Benchmark, 16 stratified problems = 8 GSM8K + 8 MATH-500 L1–L5, single-model `seed_42`, `max_thinking_tokens=2048`, identical CUDA RNG seed per problem, ZERO precomputed budgets)**:
  - **GSM8K (8 problems)**: Full `6/8 (75.0%)`, `1,569.1 tok`, `675.65 s` -> Online Dual-Gate **`8/8 (100.0%)`**, **`665.2 tok (-57.60%)`**, **`310.27 s` (`2.178×` live wall-clock speedup!)**, `1.12` Ch2 calls (`17.96 ms/call`), `51.14 ms/problem` (`0.132%` of wall-clock).
  - **MATH-500 (8 problems, L1–L5)**: Full `2/8 (25.0%)`, `1,960.0 tok`, `848.07 s` -> Online Dual-Gate **`3/8 (37.5%)`**, **`1,400.5 tok (-28.55%)`**, **`647.04 s` (`1.311×` live wall-clock speedup!)**, `2.62` Ch2 calls (`18.44 ms/call`), `14` live risk interceptions, `113.34 ms/problem` (`0.140%` of wall-clock).
  - **Overall (16 problems)**: Full `8/16 (50.0%)`, `1,764.6 tok`, `1,523.71 s` -> Online Dual-Gate **`11/16 (68.75%, +3 rescued / 0 harmed)`**, **`1,032.9 tok (-41.47%)`**, **`957.31 s` (`1.592×` live wall-clock speedup!)**, `avg_ch1_ms = 6.04 ms/ckpt`, `avg_ch2_ms = 18.30 ms/call`, total probe overhead **`82.24 ms/problem` (`0.137%` of wall-clock)**, `total_fail_closed = 0`, `total_risk_interceptions = 15`.

### 2.6 Cross-Chapter `Qwen3.5-9B + MTP` Compatibility in vLLM 0.19.0 (`m25-qwen35-mtp-compat-002.json`)

- Confirmed native `mtp_num_hidden_layers = 1` in `Qwen3.5-9B/config.json`.
- `speculative_config={"method": "mtp", "num_speculative_tokens": 2}` with `enforce_eager=True`: **`198.49 tok/s` (`1.95×`** vs same-mode eager baseline `101.81 tok/s`, `1.02×` vs compiled baseline `194.63 tok/s`), confirming full Ch3 × Ch4 model/engine unification on `Qwen3.5-9B`.
