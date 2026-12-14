---
title: "SN56 Dec 14 Text v8 calibrated-recovery king decision"
description: "Upstream PR 1490/1504/1505/1506 audit, paired damaged-start CPU evidence, GRPO parity, admission receipts and the text_v8 promotion verdict."
---

# SN56 Text v8 king decision

**PROMOTE_TEXT_V8.** V8 replaces v7 as the Dec 14 certification candidate. It won every paired seed in all four CPU conditions, including 8/8 damaged DPO and 8/8 damaged Chat comparisons with paired 99% seed-bootstrap lower bounds above the tournament's 0.01-nat deadzone. Clean-start Instruct also improved on 8/8 seeds. GRPO behavior remained byte-identical on all 16 legacy seed/route pairs, and all 81 Affine/GRPO contracts passed. Promotion authorizes no GPU rental, chain spend, or deployment; the bounded one-H100 kit remains the live certification gate.

The production and audit-code pin is `c02c2a4c88137a34422b8f32aaaec220ce3b5b5e`, descending directly from v7 `6874266198a0c3def100eeb4b337348997d27abf`. Its audited tree is `80a2eddc12eb9b29b4c6a21453307cd493cc0177`; the core candidate commit is `12e234811ccdd1b8377f5007a7db7985d78e7e5e`. This report is a documentation-only subsequent commit. The final admission receipt is regenerated on final HEAD. Branch: `text_v8`. [Originality](../text_v8_audit/receipts/originality.json) · [Registration](../text_v8_audit/receipts/registration.json)

## Measured result

| Paired condition | v7 mean loss | v8 mean loss | v7 − v8 gain ± seed SE | 99% seed LCB | v8 wins | Mean export LR scale |
|---|---:|---:|---:|---:|---:|---:|
| Damaged Instruct | 0.0000373183 | 0.0000068648 | +0.0000304535 ± 0.0000285215 | +0.0000011496 | 8/8 | 4.411 |
| Damaged DPO | 0.2895970125 | 0.2093278877 | +0.0802691247 ± 0.0130674316 | +0.0553497973 | 8/8 | 4.768 |
| Damaged Chat | 4.2201374906 | 4.1941069141 | +0.0260305765 ± 0.0026441145 | +0.0205967208 | 8/8 | 2.441 |
| Clean Instruct control | 0.0000918726 | 0.0000174427 | +0.0000744299 ± 0.0000715663 | +0.0000016143 | 8/8 | 4.411 |

The tiny Instruct gains are statistically positive but far below the 0.01-nat tournament deadzone; they are recovery/no-regression evidence, not a claimed tournament win margin. DPO and Chat exceed that deadzone on both the point estimate and seed LCB. The absolute damaged Chat loss also shows that this toy route remains far from a king-strength model. These are algorithmic proxies, not real-checkpoint or vLLM benchmarks. [Per-example records and statistics](../text_v8_audit/receipts/cpu_proxy.json)

### Proxy protocol

- Eight seeds: `307, 311, 313, 317, 331, 337, 347, 349`.
- A one-layer, 16-hidden GPT2 is pretrained with v7 for 20 updates on 40 rows. V7 and v8 then train independently for another 20 updates from identical bytes. Twenty-four disjoint rows are scored per example.
- Fixed-direction, norm-rescaled noise targets `max(1.6 × pretrained_loss, pretrained_loss + 0.3 nats)`, matching PR #1505's target form. A bracketed search requires error within 15% of the requested increase.
- Across the eight starts, the attained increase is 0.299539–0.301690 nats; maximum target error is 0.001690 nats against a 0.045-nat tolerance. The raw loss ratio is 1.729–3.118 because the +0.3-nat floor dominates on low-loss starts.
- Each condition contains 192 paired scored examples. Seed SE is the sample standard deviation of eight seed-level paired differences divided by √8. The LCB uses 10,000 deterministic seed-resampling draws.
- An initial random-weight fixture was rejected: norm-preserved noise left its near-uniform predictions almost unchanged and could not realize the PR damage band. The table above uses only the pretrained-start fixture.

## Exact upstream delta after v7

Upstream `main` was `281d9d9cc02b5433458024a184ddedcf6715cdae` at the 2026-12-07T19:30:00Z pin. The local v7 GRPO reconstruction remains aligned with PR #1490 head `31d4eecb87cac9a0df4c8ac55264c9577d13f40e`; that head's last commit is dated Dec 3, so there is no post-v7 Affine scorer patch to import. [Upstream pins](../text_v8_audit/receipts/upstream.json)

| PR / commit | State at pin | Exact TEXT consequence | V8 action |
|---|---|---|---|
| #1490, `31d4eecb87ca` | Open | Affine R3; fixed starting model; 500 held-out prompts × 4 samples; 32,768-token cap; 48-token ×10 loop stop; +0.01 reward and positive 99% paired LCB | Preserve v7 Affine implementation and generation/reward contracts |
| #1500, merge `d9fd24efe8a0` | Merged Dec 7 | Roadmap says #1490 is testing for Dec 14 and names Friday Dec 11 as merge target | Treat Affine as the R3 design target, while noting the PR is still open |
| #1504, `24d2fce109da` | Open | Serial boss-round order DPO → continuous → GRPO → big, early close when the crown is impossible; unplayed tasks excluded | No trainer change; scheduling PR only. Its GRPO boss-round description must be reconciled with #1490's instruct boss-round task when both land |
| #1505, `243893786876` | Open | Mixed calibrated augmentation for text starting weights | **Primary v8 target: measured LR adaptation and rollback** |
| #1506, `0061454b8130` | Open | Marks mixed augmentation `testing`, date Dec 14; explicitly recommends choosing LR for the supplied model | Same as #1505 |
| #1501, merge `d6b478d1b544` | Merged Dec 7 | Preference/distillation replaces DPO on **2027-01-04**, not Dec 14 | No Dec 14 DPO route change |
| `281d9d9cc02b`, #1503 | Merged Dec 7 | Clears stale GPU-throttle failure at a new run | Infrastructure only; no score/objective change |
| #1494 / #1496 | Open | Freeform nats budget / more fixed quantization formats | Compression-only; no TEXT change |

### PR #1505's exact optimization shock

Each augmented task receives one noise op, 1–2 distinct shuffle/gain/low-rank ops, and a `1e-3` wash. Intensity varies by layer group and a smooth three-mode depth profile. Noise, shuffle, gain and low-rank perturbations are designed to destroy weight-sized information without leaving simple per-tensor markers. Calibration measures 32 training texts and searches at most eight trials for

\[
L_{\text{target}}=\max(\rho L_{\text{base}}, L_{\text{base}}+0.3),\qquad \rho\sim U(1.3,2.0),
\]

accepting within 15% of the requested increase. Models at 35B parameters and above remain unaugmented. `AUGMENTATION_MIXED_ENABLED=False` in the open PR, so activation is not yet a merged guarantee; the roadmap explicitly schedules the mechanism for Dec 14 testing.

PR #1505 also clarifies that pretrained weight statistics stored as repository artifacts count as precomputed weights. V8 computes no repository-side weight-statistic artifact; v7's MP projection sketch remains a runtime computation on the supplied model. No Dec 7 main commit changed registration dedup or the anti-obfuscation operator.

## Why v7 left win probability on the table

The public boss performs an in-process LR range/refinement search and replans work from measured step time. V7 instead uses hidden width to choose tuned LR and a fixed `2e-5`/`4e-5` Hybrid rate. Its only recovery is to halve tuned LR after a validation rebound. Continuous Chat restores weights without changing LR or clearing matrix momentum; `Hybrid.set_scale()` exists but is never called. This is directly exposed by #1505's stronger, unknown damage.

The remaining audit is broader than LR:

| Gap | Evidence | V8 disposition |
|---|---|---|
| Fixed LR/work plan | `text_v7/src/sn56_text/worker.py`; boss `scripts/lr_search.py`, `train_instruct.py` | LR addressed offline; measured work-extension still H100-gated |
| Calibration split unused on DPO/KL/unfoldable models | `Task.calibrate()` immediately returns after `data.partitions()` reserves the rows | **Fixed: rows return to train; dev remains untouched** |
| Affine trains at 4,096 offline / 2,048 online tokens but evaluates to 32,768 | `affine_train.py`, `affine_offline.py` | Unchanged; long-context memory/throughput certification required |
| No isolated packing; small batches; FP32 full-FT path | `worker.py`, `model.py`; boss packing and paged optimizers | Unchanged; naive packing risks cross-example contamination |
| Rank-16, top-half projection LoRA vs boss rank-128 all-linear | `model.py`; boss SFT/DPO configs | Unchanged; capacity increase needs H100 quality/memory evidence |
| Generic dev capped at 32 rows; unused calibration reservation | `worker.py`, `data.py` | Unused rows reclaimed; larger dev is a variance/compute tradeoff, not blindly copied |
| Affine drops non-thinking SFT references and some negative-reward traces | `affine_offline.py` | Unchanged; needs reward-aware tests on real Affine traces |
| Sequence-score variance grows with completion length | `reinforcement.py`, `affine_refinement.py` | Unchanged; v7's development ablation did not establish length normalization as a win |
| Generic tuned SFT/DPO does not evaluate soups | `worker.py`; boss checkpoint averaging | Unchanged; optimizer-state consistency and H100 benefit unverified |
| Generic GRPO right-truncates long prompts at 512 | `reinforcement.py`; boss keeps the tail | Low priority for Dec 14 Affine R3, which has its own path |

V7 features that must not regress toward the boss remain intact: per-example equal-mass SFT, exact DPO β=0.1 with frozen reference, prompt-group leakage prevention, Affine absolute reward/loop handling, and KL/support-checked online selection. The boss's 256-token two-sample stock GRPO is incompatible with Affine; its dev-fit stage trains on its own selection loader and is not valid independent selection.

## V8 mechanism

At each validation event, let \(r_t\) be raw dev loss before any soup, \(b_t\) the incumbent loss, and \(s_t\) the LR multiplier. On a selected raw improvement,

\[
s_{t+1}=\min(8,1.25s_t)\quad\Longleftrightarrow\quad
 b_t-r_t>\max(10^{-4},10^{-3}|b_t|),
\]

otherwise the scale is unchanged. The first finite incumbent does not trigger growth. Soup-only gains cannot trigger growth. On rejection, v8 restores the incumbent, clears Adam state, and halves the scale; below `0.125`, training stops. The existing warmup/cosine factor still multiplies tuned LR.

For continuous Chat, every step now calls `Hybrid.set_scale(s_t)`, and rejection clears both Adam state and matrix velocity before resuming from restored weights. This removes the stale-direction update that v7 could apply immediately after rollback. Affine and generic GRPO do not use this controller.

For DPO, KL-SFT, and models without a foldable head, the second holdout cannot be used by temperature calibration. V8 concatenates those rows back into training and passes an empty calibration list. The independent dev split and all GRPO splits are unchanged. [Controller](src/sn56_text/recovery.py) · [Worker integration](src/sn56_text/worker.py) · [Hybrid reset](src/sn56_text/model.py)

## Public boss comparisons, not a fabricated local boss duel

No real boss checkpoint was executed on CPU. The following are actual public validator comparisons from `GET https://api.sn56.io/tournament/latest/details`, supplying the boss-side paired targets that a local proxy must not be confused with.

At 19:30Z the endpoint still returned completed tournament `tourn_93a2dc66931827fd_20261130`; **no public Dec 7 text tournament telemetry was available**. [Raw response](../text_v8_audit/receipts/live-latest.json) · [Text summary](../text_v8_audit/receipts/live-text-summary.json)

| Nov 30 task | Best observed challenger paired result | Required result | Outcome |
|---|---|---|---|
| R1 Instruct | mean gap 0.005874, LCB 0.001473; win rate 65.17% | mean gap 0.010000 and gates | No crown win |
| R2 Instruct | mean gap 0.006827, LCB 0.005146; win rate 75.98% | mean gap 0.017906 and gates | No crown win |
| R3 Instruct | mean gap 0.152763, LCB 0.138417; win rate 88.15% | mean gap 0.017296 and gates | Win |
| Continuous Chat | boss 0.61580610, challenger 0.61586595; mean gap −0.0000598 | 0.010000 mean gap plus paired gates | Within larger, not a win |
| Legacy GRPO | boss reward 69.75028222, challenger 70.31081395 | Old 1% rule | Within larger, not a win |

This telemetry supports optimizing the actual paired margin rather than celebrating small mean-loss changes. V8's DPO/Chat proxy clears 0.01; its tiny SFT proxy does not and is not presented as proof of a boss-beating SFT margin.

## Parity, unit and admission receipts

| Gate | Result | Receipt |
|---|---|---|
| Focused recovery/controller/data-reclaim tests | **12 passed** | [unit](../text_v8_audit/receipts/unit.log) |
| Immutable inherited production tests | **52 passed** | [inherited](../text_v8_audit/receipts/inherited.log) |
| V6/v7 Affine, generation, loop and refinement contracts | **81 passed** | [contracts](../text_v8_audit/receipts/contracts.log) |
| Legacy supplied/online GRPO, eight seeds × two routes | **16/16 export weight hashes identical to v7** | [GRPO parity](../text_v8_audit/receipts/grpo_parity.json) |
| Calibrated paired proxy | **32/32 seed-condition wins; all four seed LCBs positive** | [CPU proxy](../text_v8_audit/receipts/cpu_proxy.json) |
| R1 dedup vs Nov 23, Nov 30, Dec 7, v4, v5, v6, v7 | **0/0/0 R1/T0/T1 on all seven pairs; T0/T1 positive controls fired** | [originality](../text_v8_audit/receipts/originality.json) |
| Anti-obfuscation | **CLEAR, score 0** | [scanner](../text_v8_audit/receipts/anti.txt) |
| Registration lint | **PASS; zero violations, zero large files** | [registration](../text_v8_audit/receipts/registration.json) |
| R2/T2 external Claude review | **UNEXECUTED — zero-API offline boundary** | [originality](../text_v8_audit/receipts/originality.json) |

The admission pin is validator `32f23a9c9493dab017558538486b2e0b5a5849ae`. The scanner analyzed the submitted candidate tree, including its audit scripts and this report on the final rerun.

## Bounded one-H100 certification

`audit/h100_cert.sh --dry-run` passed with `gpu_jobs_started=0`. It validates five legacy routes (SFT, Chat, DPO, online GRPO, offline GRPO) plus the Affine CLI and paired-rule positive/negative controls. The live plan uses one H100 sequentially: five legacy duels, Affine training, then boss and candidate generation on the same GPU. It retains 500 prompts × four samples, the 32,768-token cap, +0.01 margin and 99% paired LCB. Trainer timeout is 9,000 seconds; total Affine image timeout is 23,400 seconds. [Dry-run receipt](../text_v8_audit/receipts/h100-dry-run.json)

Live execution requires a local digest-pinned image, staged manifest/hash-checked fixtures, a new result directory, and the explicit spend guard:

```bash
SN56_LIVE_SPEND=I_AUTHORIZE_H100_SPEND \
  audit/h100_cert.sh --execute sha256:LOCAL_IMAGE FIXTURE_ROOT NEW_RESULTS
```

No live command was run. No GPU was rented, no TAO was spent, and no deployment file was modified. Actual CUDA/vLLM token parity, H100 throughput, long-horizon Affine recovery and real-model crown margins remain unverified until this kit passes.

## Reproduction and verdict boundary

From `dec14_king`, with the local Python environment and at least 66 GiB free:

```bash
text_v8/audit/run_offline.sh
text_v8/audit/h100_cert.sh --dry-run
```

The clean-tree gate enforces the disk floor, runs every table above, and writes evidence outside the candidate to `text_v8_audit/receipts`. Root free space remained 67 GiB at the final pre-report check. `PYTHONDONTWRITEBYTECODE=1` is set throughout.

**Final decision: PROMOTE_TEXT_V8.** The evidence supports replacing v7 for the next certification round: substantial paired DPO/Chat recovery gains, positive clean controls, unchanged GRPO exports, and clear admission. It does not support claiming an H100 or live-tournament win before the bounded live kit and real Affine evaluation pass.
