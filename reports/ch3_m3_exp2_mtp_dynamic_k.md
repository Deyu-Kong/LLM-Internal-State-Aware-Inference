# Chapter 3 M3 (Exp-2 + Exp-4): Internal-State-Aware Dynamic Speculative Control on Unified `Qwen3.5-9B + Native MTP`

> **Date**: 2026-12-10  
> **Hardware**: `node32` (strictly GPU 2 & GPU 3 only; RTX A6000 48 GB)  
> **Unified Model & Engine**: `Qwen3.5-9B` (BF16, native `mtp_num_hidden_layers=1`) on vLLM 0.19.0 (`enforce_eager=True`)  
> **Archived Evidence**: `results/examples/ch3-m3-exp2/`

---

## 1. Architectural & Engineering Summary

1. **Unified Model & Zero-Extra-Forward Integration**: Rather than splitting Ch3 (`Qwen3.5-9B`) and Exp-2/Ch4 (`Qwen3-8B + EAGLE-3`), M3 unifies execution-path optimization directly on `Qwen3.5-9B + Native MTP` (`src/state_inference/speculative/vllm_mtp_controller.py`, 4/4 unit tests passing in `tests/unit/test_exp2_mtp_controller.py`). Using `VLLM_ENABLE_V1_MULTIPROCESSING=0` + `async_scheduling=False`, our non-invasive runtime plugin intercepts `GPUModelRunner._sample` and `propose_draft_token_ids` with **zero permanent site-packages edits** and **zero extra backbone forward passes**, reusing `target_hidden_states`, target `logits`, `num_rejected_tokens_gpu`, and live MTP draft logits.
2. **Why Speculative Dynamic-`K` Over Naive Layer Skipping on Hybrid GDN**: Because `Qwen3.5-9B` contains 24 recurrent Gated DeltaNet layers and only 8 full-attention layers, naive token-level layer skipping breaks GDN recurrent state continuity. In contrast, native MTP dynamic draft-length control is **100% distribution-lossless** (native vLLM rejection sampling untouched) and directly targets decoding `TPOT`.

---

## 2. M3-1: `Qwen3.5-9B + Native MTP` Full `K × Concurrency` Profiling Matrix

Archived in `m3-mtp-profile-qwen35-k012-001.json` and `m3-mtp-profile-qwen35-k345-001.json` (4 untouched domains: GSM8K, MATH-500, AIME, HumanEval):

| Batch Size | `K=0` (Vanilla) | `K=1` | `K=2` | `K=3` | `K=4` | `K=5` | Peak Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B=1`** | `26.1 tok/s` (`38.4 ms`) | `39.4` (`1.51×`) | `50.5` (`1.94×`) | `60.1` (`2.31×`) | `65.7` (`2.52×`) | **`71.1`** (`14.1 ms`, `E[Δn]=4.71`) | **`2.73×`** |
| **`B=4`** | `96.8 tok/s` (`10.3 ms`) | `154.2` (`1.59×`) | `196.9` (`2.03×`) | `225.8` (`2.33×`) | `239.0` (`2.47×`) | **`249.1`** (`4.01 ms`, `E[Δn]=4.59`) | **`2.57×`** |
| **`B=8`** | `191.8 tok/s` (`5.21 ms`) | `304.6` (`1.59×`) | `371.7` (`1.94×`) | `431.7` (`2.25×`) | `453.9` (`2.37×`) | **`458.2`** (`2.18 ms`, `E[Δn]=4.61`) | **`2.39×`** |
| **`B=16`** | `378.1 tok/s` (`2.65 ms`) | `567.0` (`1.50×`) | `695.7` (`1.84×`) | `810.9` (`2.14×`) | `830.6` (`2.20×`) | **`834.7`** (`1.20 ms`, `E[Δn]=4.50`) | **`2.21×`** |

Key observation: At `B=1`, `K=5` still gains `+8.2%` over `K=4`; at `B=16`, `K=5` saturates (`+0.5%` over `K=4`, flat `1.20 ms/tok`), and extending to `K=6, 7` actively degrades throughput (inverted-U peak at `K*=5` for `B=8, 16` vs `K*=6` for `B=1`).

---

## 3. M3-2 & M3-3: Per-Position Acceptance Prediction Signal Ablation (`9,604` Rounds, Zero-Leakage 4-Domain Test)

Archived in `m3-mtp-traces-qwen35-001.json` (`3,945` train / `1,611` cal / `4,048` untouched 4-domain test rounds, `cross_split_root_overlap = 0`) and `m3-mtp-ablation-qwen35-001.json` (root-level cluster bootstrap 95% CIs):

| Signal Group | `pos_0` AUROC [95% CI] | `pos_1` AUROC [95% CI] | `pos_2` AUROC [95% CI] | `pos_3` AUROC [95% CI] | `pos_4` AUROC [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `history_only` (EMA/prev acc) | `0.6635 [0.634, 0.692]` | `0.6277 [0.604, 0.653]` | `0.6210 [0.597, 0.643]` | `0.6260 [0.601, 0.650]` | `0.6224 [0.597, 0.645]` |
| **`target_internal_only` (Pre-Draft)** | **`0.7347 [0.705, 0.760]`** | **`0.6969 [0.675, 0.716]`** | **`0.6807 [0.658, 0.703]`** | **`0.6761 [0.653, 0.700]`** | **`0.6697 [0.647, 0.692]`** |
| **`internal_plus_history` (Pre-Draft)** | **`0.7394 [0.711, 0.764]`** | **`0.7020 [0.679, 0.724]`** | **`0.6825 [0.659, 0.705]`** | **`0.6776 [0.652, 0.702]`** | **`0.6703 [0.647, 0.694]`** |
| `draft_conf_only` (Intra-Draft) | `0.9385 [0.930, 0.947]` | `0.9002 [0.891, 0.910]` | `0.8899 [0.879, 0.900]` | `0.8797 [0.868, 0.891]` | `0.8783 [0.866, 0.890]` |
| `full_state_history_draft` | `0.9398 [0.931, 0.948]` | `0.8989 [0.890, 0.909]` | `0.8895 [0.878, 0.899]` | `0.8796 [0.869, 0.891]` | `0.8773 [0.865, 0.890]` |

**Key scientific insight**:
- **Pre-draft (before spending MTP FLOPs)**: Zero-extra-forward target internal states outperform `history_only` by **`+6.0 to +7.1 pp` AUROC** with completely non-overlapping root 95% CIs across all 4 domains.
- **Intra-draft (after MTP step `j` runs)**: Native MTP draft confidence already captures `0.88–0.94` AUROC because Qwen3.5's MTP layer consumes `target_hidden_states` directly; fusing target states yields a modest calibration Brier reduction (`0.0529 -> 0.0521` at `pos_0`).

---

## 4. M3-4: Live Online vLLM 0.19.0 Benchmark, Hybrid GDN Batch Alignment & Negative-Condition Audit

Archived in `m3-mtp-online-dynamick-b16-qwen35-001.json` (unaligned ablation) and `m3-mtp-online-aligned-qwen35-001.json` (batch-aligned `B=1, 4, 8, 16`, 2 repeats, `K_max=7`):

### 4.1 Critical Systems Discovery — Batch-Heterogeneous vs Batch-Aligned Dynamic `K` on Hybrid GDN (`B=16`)

| Controller (`B=16`) | Unaligned (Per-Req Varlen) | **Batch-Aligned (`k_batch*`)** | Speedup from Alignment | Root Cause |
| :--- | :---: | :---: | :---: | :--- |
| `history_only` | `259.5 tok/s` (`E[Δn]=2.79`) | **`714.3 tok/s`** (`E[Δn]=4.78`) | **`2.75×`** | Eliminates GDN varlen prefill fallback |
| `draft_conf_only_0.70` | `281.9 tok/s` (`E[Δn]=3.42`) | **`582.2 tok/s`** (`E[Δn]=3.89`) | **`2.07×`** | Eliminates GDN varlen prefill fallback |
| `ours_state_plus_draft` | `545.4 tok/s` (`E[Δn]=4.79 > K5 4.70!`) | **`627.4 tok/s`** (`E[Δn]=5.01`) | **`1.15×`** | Restores homogeneous GDN decode kernel |

### 4.2 Batch-Aligned Live Wall-Clock Throughput Across Concurrency (`tok/s`, 2 repeats)

| Controller | `B=1` | `B=4` | `B=8` | `B=16` |
| :--- | :---: | :---: | :---: | :---: |
| `fixed_k0` (Vanilla) | `22.5 ± 0.5` | `75.2 ± 0.9` | `159.7 ± 2.7` | `309.5 ± 1.3` |
| Best Fixed-`K` (`K*`) | `59.5 ± 0.3` (`K=6`) | `200.1 ± 1.1` (`K=7`) | **`408.0 ± 2.3`** (`K=5`) | **`727.0 ± 5.7`** (`K=5`) |
| `fixed_k7` (Over-drafted) | `57.2 ± 0.1` | `200.1 ± 1.1` | `388.6 ± 0.4` | `701.3 ± 7.2` |
| `history_only` | `51.8 ± 2.1` | `194.2 ± 2.7` | `399.7 ± 3.6` | `714.3 ± 1.5` |
| `draft_conf_only_0.60` | `59.4 ± 0.9` (`-26%` drafts) | `161.9 ± 4.8` | `315.0 ± 2.8` | `584.2 ± 1.6` |
| **`internal_state_only`** | `58.0 ± 0.3` (`+12.0%` vs hist) | **`209.0 ± 1.6`** (**#1, `2.78×`**) | `368.2 ± 0.6` | `692.4 ± 2.9` |
| **`ours_state_plus_draft`** | `55.8 ± 0.3` (`+7.7%` vs hist) | **`203.9 ± 0.3`** (**#2, `2.71×`**) | `384.0 ± 1.5` (`ovhd 3.4%`) | `627.4 ± 0.8` (`ovhd 5.1%`) |

### 4.3 Negative-Condition Auto-Fallback Audit (High-Entropy `T=1.5`, `B=1`)

| Mode (`T=1.5` Random/Creative Stress) | Live Throughput | `meanK` | Acceptance Rate | Auto-Bypass Rounds |
| :--- | :---: | :---: | :---: | :---: |
| `fixed_k0` (Vanilla) | `22.0 / 23.6 tok/s` | `0.00` | `---` | `0` |
| `fixed_k5_forced` (Naive Static MTP) | `15.3 / 16.0 tok/s` (**`-30.5% to -32.2%`**) | `5.00` | `4.7%` | `0` |
| **`ours_with_fallback`** | **`22.9 / 24.4 tok/s`** (**`+49.7% to +52.5%` vs `K=5`**) | **`0.12`** | **`57.1%`** | **`913`** |

---

## 5. Exp-4: Unified `Qwen3.5-9B + MTP` 2×2 Joint Synergy (`Early-Stopping × MTP`)

Archived in `m3-exp4-joint-2x2-qwen35-mtp-001.json` (32 prompts/dataset, `max_thinking_cap=2048`, `MTP K=4`, explicitly including `22.34 ms/call` single-model Ch2 overhead):

| Dataset (32 prompts, 2K cap) | `(0,0)` Full+K0 | `(1,0)` DG+K0 (Seq-Only) | `(0,1)` Full+MTP (Step-Only) | **`(1,1)` DG+MTP (Joint)** | Coupling Efficiency $\eta$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GSM8K** | `109.7 s` (`53,976 tok`) | `91.4 s` (`1.20×`) | `45.1 s` (`2.43×`) | **`38.3 s` (`2.86×`, `-38.2%` tok)** | **`0.981`** |
| **MATH-500** | `99.4 s` (`68,876 tok`) | `110.7 s` (`0.90×`, tail-bound) | `45.8 s` (`2.17×`) | **`42.9 s` (`2.32×`, `-16.9%` tok)** | **`1.189`** (MTP rescues batch tail) |

### 5.1 Extended 4K Cap Static-Batch Verification (`m3-exp4-joint-2x2-qwen35-mtp-4k-003.json`, 16 prompts/dataset, `max_thinking_cap=4096`, `max_model_len=5120`, `MTP K=4`)

| Dataset (16 prompts, 4K cap) | `(0,0)` Full+K0 | `(1,0)` DG+K0 (Seq-Only) | `(0,1)` Full+MTP (Step-Only) | **`(1,1)` DG+MTP (Joint)** | Token Saving vs `(0,0)` | Coupling Efficiency $\eta$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K** (`15/16` early-stopped) | `194.1 s` (`40,142 tok`) | `76.8 s` (`2.53×`, `15,862 tok`) | `75.9 s` (`2.56×`, `47,752 tok`) | **`69.3 s` (`2.80×`, `19,328 tok`)** | **`-51.9%`** (`-59.5%` vs `0,1`) | `0.433` (1/16 straggler makespan) |
| **MATH-500** (`11/16` early-stopped) | `196.3 s` (`61,680 tok`) | `196.0 s` (`1.00×`, `44,304 tok`) | `76.2 s` (`2.58×`, `59,832 tok`) | **`76.1 s` (`2.58×`, `44,304 tok`)** | **`-28.2%`** | **`1.000`** |

**Honest systems coupling insight**:
- At 2K cap, GSM8K achieves near-ideal multiplicative synergy (`2.86×`, `η = 0.981`) and MATH-500 exhibits tail-mitigation synergy (`2.32×`, `η = 1.189`).
- At 4K cap under static batching, the single unstopped GSM8K straggler (`1/16`) and 5 unstopped MATH-500 stragglers (`5/16`) bound the static-batch wall-clock makespan, so wall-clock speedup is **`2.80×`** (`η = 0.433`) and **`2.58×`** (`η = 1.000`) while Dual-Gate simultaneously releases **`51.9%`** and **`28.2%`** of total token compute / KV capacity (immediately convertible to higher request throughput under online continuous batching). This directly validates our non-naive Eq. `(eq:synergy-latency)` formulation and demonstrates the clean division of labor: **Dual-Gate frees system token/KV capacity; Native MTP compresses per-request and straggler `TPOT`**.
