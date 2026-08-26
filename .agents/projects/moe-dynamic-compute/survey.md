# Adaptive compute allocation in sparse language models — field survey

A comprehensive survey of dynamic per-token compute allocation, centered on
MoE routing but covering the full design space. Compiled 2026-08-26 from ten
parallel verification tracks (~200 sources); every claim traces to a paper
page retrieved this session, with UNVERIFIED items flagged in the track
notes. The companion Marin-decision brief is `research.md` in this
directory; this document is platform-independent.

Provenance caveat: the research sandbox blocks direct arXiv/OpenReview
fetches; verification is via search-layer retrieval of the actual paper
pages plus GitHub-hosted code. Exact decimals are high-confidence but not
hand-checked against PDFs.

## 1. The question and the design space

Fixed top-k MoE gives every token the same compute; dense gives every token
all of it. The field's uniform-allocation assumption can be relaxed on six
axes, each with its own literature:

- **Axis 0 — compute or not** (token selection): Rho-1-style selective
  language modeling, token dropping/merging.
- **Axis 1 — width by count**: number of experts per token (dynamic-k).
- **Axis 2 — width by size**: expert size per token (heterogeneous, nested,
  elastic).
- **Axis 3 — depth**: layers or recursions per token (MoD, early exit,
  looped models).
- **Axis 4 — sequence**: thinking length per query (CoT budgets, test-time
  scaling).
- **Axis 5 — query**: model or procedure choice per request (cascades,
  routers).

Cross-cutting dimensions that decide whether any axis works in practice:
who makes the decision (token-local rule, batch competition, controller,
oracle), how load and budget are controlled, train/inference consistency
under causality, what hardware actually prices, what theory guarantees, and
the evidence grade (scale, wall-clock, replication).

## 2. Why uniform allocation is suspect: the evidence base

**Token heterogeneity is large and measurable.** Rho-1 (arXiv:2404.07965,
NeurIPS 2024 oral, best-paper runner-up): tracking per-token loss across a
15B-token continual pretrain, 51% of tokens are already learned, only ~26%
drive improvement; training on ~60% of tokens is optimal and reaches
baselines 5–10x faster. Per-token loss follows stepwise transitions whose
timing spectrum generates smooth scaling laws (arXiv:2606.29858, 100+ runs
to 6B/300B); frequent tokens transition early, the rare tail late — extra
capacity buys the tail (also arXiv:2402.02255). MoD found 87.5% of tokens
can skip every other block at matched loss (arXiv:2404.02258); FlexiDepth
skips 8/32 layers of a frozen Llama-3-8B for free and released a per-token
allocation dataset — retrieval/repetition tokens need few layers,
arithmetic and high-uncertainty tokens many (arXiv:2503.23798); R2R shows
only a small fraction of generated tokens genuinely diverge the reasoning
path between R1-1.5B and R1-32B (arXiv:2505.21600, 2.8x wall-clock).
Converging headroom estimate: **50–90% of token-computations are easy**,
axis-dependent.

**Difficulty is cheaply identifiable online — with one caveat.** MoD's tiny
auxiliary MLP predicts top-k membership at ~97% from the token's own
activation; CALM found plain softmax confidence the strongest exit signal
(arXiv:2207.07061); BiLD escalates on draft-model confidence alone
(arXiv:2302.07863); SpecDec++ trains an acceptance head (arXiv:2405.19715).
The caveat: **raw router weights are not a difficulty meter** — Mixtral's
routing tracks syntax and token identity, not semantics (arXiv:2401.04088);
"The Illusion of Specialization" finds a domain-invariant standing
committee of experts (arXiv:2601.03425); routing saturates after ~1% of
pretraining (OLMoE, arXiv:2409.02060). Difficulty-tracking must be induced
by the objective (thresholding, null experts, RL) or derived from
prediction confidence; offline oracles (excess loss, draft acceptance) are
best used as distillation labels for a router.

**The dense-vs-sparse gap is reasoning-shaped.** At fixed training loss,
active compute buys reasoning while total parameters buy memorization:
Mixture of Parrots proves a width separation via communication complexity
(arXiv:2410.19034, ICLR 2025); Nakamura et al. show extreme sparsity widens
the loss-to-downstream gap for reasoning (arXiv:2508.18672, ICLR 2026
oral); Apple's optimal-sparsity laws find the same task asymmetry
(arXiv:2501.12370). Dynamic allocation aims active compute at exactly the
tokens where the sparse model is weakest; the only direct evidence is
top-p's +2% BBH with more experts on reasoning inputs (arXiv:2403.07652).

## 3. Axis 1 — dynamic k (width by count)

**Token-local, train/inference-consistent methods** (the main line):

- ReMoE (ICLR 2025, arXiv:2412.14711): ReLU gates make k fully variable and
  differentiable; adaptive L1 feedback holds average sparsity. From-scratch
  (Pile 30B tokens, ≤978M active): consistently beats TopK, gap grows with
  expert count; training wall-clock within ±3.9% of TopK — the strongest
  published evidence variable k is nearly free in training.
- Top-p routing (ACL 2024, arXiv:2403.07652): cumulative-probability
  threshold; 100B-token from-scratch; +0.7% average, +2% BBH at <90%
  activated params; average k converges ~1.8; deeper layers take more.
- Expert Threshold Routing (arXiv:2603.11535, 2026-03 preprint): per-expert
  EMA quantile thresholds, identical rule train and inference; 2.4B
  from-scratch: −0.067 CE ≈ 1.6x fewer tokens. Failure mode: thresholds
  take thousands of steps to converge; early mis-thresholds can starve
  experts. Unreplicated, no wall-clock.
- DTop-p (arXiv:2512.13996): PI-controller-learned threshold under a global
  sparsity constraint; beats top-k and fixed top-p at matched average
  FLOPs.
- ProbMoE (ICML 2026, arXiv:2606.01509): routing as probabilistic inference
  over cardinality-constrained subsets, exact marginals backward;
  generalizes to dynamic k within a range — the most principled "k as a
  random variable".
- DynMoE (ICLR 2025, arXiv:2405.14297): per-expert learned thresholds plus
  expert add/remove; ≤3B fine-tuning; reported slower than fixed top-k at
  equal compute (routing overhead).
- M-MoE (arXiv:2509.26520): standard MoEs collapse if k changes at
  inference; randomizing k during training teaches a coarse-to-fine expert
  ranking, enabling elastic inference-time k.
- Post-hoc adapters: AdaMoE null experts (EMNLP 2024 Findings,
  arXiv:2406.13233; −15% FLOPs at parity on Mixtral, but secondhand reports
  of no real acceleration), Ada-K RL allocators (ICLR 2025,
  arXiv:2410.10456; >20% measured decode speedup), SeqTopK (arXiv:2511.06494,
  sequence-pooled budget, fine-tuning retrofit), inference-time expert
  skipping ("Not All Experts are Equal", arXiv:2402.14800).

**Zero-computation experts** — fixed slots, variable effective compute:
MoE++ (ICLR 2025, arXiv:2410.07348; 1.1–2.1x measured expert throughput)
scaled to production by **LongCat-Flash** (Meituan, arXiv:2509.01322): 560B
total, 512 real + 256 zero-computation experts, 12 fixed slots, a **PID
controller on expert biases** pinning average activation at ~27B params
while per-token activation floats 18.6–31.3B. The single production
existence proof of per-token variable compute — and every other disclosed
frontier model uses fixed k (DeepSeek-V3, Kimi K2, Qwen3, GLM-4.5 all k=8;
gpt-oss k=4; Llama 4 Maverick k=1+shared; Hunyuan k=1 with recycle
routing; Step-3 k=3).

**The unoccupied combination**: no published work pairs an aux-loss-free
per-expert bias servo (DeepSeek-style, bias-before-selection, sigmoid
scores) with per-token variable k as a hard aggregate budget at frontier
config or scale. ETR (EMA quantiles), DTop-p (PI on a global threshold),
DirMoE (expectation penalty, arXiv:2602.09001), Routing-Free MoE
(self-activation thresholds, arXiv:2604.00801) are the near-misses — all
small, none with fine-grained + shared-expert + sigmoid config, none with
EP wall-clock.

## 4. Axis 1b — expert choice and the causality wall

Expert Choice (NeurIPS 2022, arXiv:2202.09368) allocates by letting experts
pick tokens: perfect balance, naturally variable per-token k (heavy-tailed;
capping the tail costs ~1 fine-tuning point — the variability itself
carries gain), >2x convergence at 8B/64E. But sequence-level top-k is
non-causal: DeepSeek quantified leakage at ~50 bits/token for a modest
config (arXiv:2408.15664, App. D.1) — enough to determine the next token.
**No published work decomposes EC's gains into leakage vs allocation.** The
best indirect evidence the allocation benefit is real: EC wins wherever
causality is free — diffusion LMs (EC-DLM, arXiv:2604.01622, 2x
convergence; REFLEX arXiv:2608.01784), 97B text-to-image DiT (EC-DIT,
arXiv:2410.02098), vision (arXiv:2401.15969: EC > token choice). Causal
fixes each give up a leg: MoD/MoR aux predictors (~97% fidelity, train
forward still non-causal), Lory's segment routing (causal but uniform
per-token compute, arXiv:2405.03133), SeqTopK's online expert cache
(fine-tuning only). Batch-dependent routing is additionally a security
liability (Buffer Overflow in MoE, arXiv:2402.05526; prompt stealing,
arXiv:2410.22884). Duo-LLM's oracle study shows trained routers sit far
from the adaptive-compute optimum (arXiv:2410.10846) — headroom real,
unclaimed.

## 5. Axis 2 — width by size: heterogeneous, nested, elastic

- **Heterogeneous pools**: HMoE (Tencent, arXiv:2408.10681, EMNLP 2025) —
  naive size heterogeneity fails (router over-activates big experts); a
  P-Penalty on activated parameter volume fixes it; its Top-P variant is
  the only verified system varying size AND count per token jointly.
  Grove MoE (Ant, arXiv:2508.07785) makes size variation emergent from
  vanilla top-k via per-group adjugate experts — but runs ~30% slower in
  SGLang despite ≤10% theoretical overhead (two kernel launches per
  layer): the honest hardware datapoint on shape heterogeneity. MoHGE
  (ACL 2026, arXiv:2604.23108) re-uniformizes shapes within groups
  precisely because full raggedness is hardware-hostile.
- **Nested widths**: MatFormer (NeurIPS 2024, arXiv:2310.07707) →
  **Gemma 3n ships it in production** (E4B containing a nested E2B) — the
  only production deployment of any nested-width scheme. Flextron (ICML
  2024 oral, arXiv:2406.10260) adds learned **per-token width routing**
  over nested MLP+MHA slices — the closest thing to per-token nested-width
  LLMs. MoNE (NeurIPS 2024, arXiv:2407.19985): experts as nested slices of
  one backbone (zero added params), capacity-based routing, >2x FLOP
  savings in vision; no autoregressive version exists. Nemotron Elastic
  (arXiv:2511.16664): deployment-level nesting, 360x cheaper than training
  the family.
- **Recomposition**: Chain-of-Experts (arXiv:2506.18945) chains experts
  sequentially within a layer — strong loss-per-FLOP, worse wall-clock
  (parallelism shrinks).

Wall-clock scoreboard for this axis: real gains only where shapes stay
dense and static (MatFormer/Gemma 3n, AutoMoE, Flextron); FLOPs-only
claims elsewhere; measured regressions where shapes fragment (Grove, CoE).

## 6. Axis 3 — depth, and Axis 4/5 — sequence and query

**Depth**: MoD (arXiv:2404.02258) remains preprint-only, ≤3B, loss-only,
never independently replicated; follow-ups call its routers unstable and
retrofit-costly (MoDification NAACL 2025; A-MoD; GateSkip; Dr.LLM). The
failure modes are systemic: batch desynchronization, KV-cache holes
(CALM's state propagation later shown harmful, arXiv:2407.20272),
train/inference inconsistency, and a cheaper competitor in each niche
(speculative decoding for exact acceleration — LayerSkip survives by
reformulating early exit as self-speculation, ACL 2024, arXiv:2404.16710).
Live threads: MoR (NeurIPS 2025, arXiv:2507.10524) fixes serving with
continuous depth-wise batching (2.06x at 360M); looped models (Ouro,
arXiv:2510.25741; Huginn, arXiv:2502.05171 — though probing finds no
structured latent CoT and marginal gains, arXiv:2507.02199; LOTUS,
arXiv:2606.31779: the latent-vs-explicit gap widens with scale beyond 1B).
Two token-granularity results matter for every axis: **Think-at-Hard**
(arXiv:2511.08577) documents "latent overthinking" — uniform extra depth
hurts already-correct tokens, so selectivity is necessary, not cosmetic;
**Dual-Path** (arXiv:2605.30202) shows width-demand and depth-demand are
different token-heterogeneous quantities (function/content words trend
wide; arithmetic/symbols trend deep) — the axes are non-redundant.

**Sequence**: CoT length is learned dynamic compute — formally, CoT buys
serial steps that fixed depth lacks (arXiv:2310.07923, arXiv:2402.12875),
and looped depth can simulate CoT (arXiv:2502.17416), but the two are not
equivalent in cost or capability (latent depth parallelizes and skips KV;
CoT uniquely supports sampling — arXiv:2509.25239). Empirically the
sequence axis dominates headline capability (R1's emergent <1K→>14K
lengthening, arXiv:2501.12948; compute-optimal test-time allocation >4x
efficiency, Snell et al. arXiv:2408.03314) and is grossly wasteful
unadapted (48.6% of MATH500 thinking tokens removable at equal accuracy,
arXiv:2412.21187; AdaptThink −53% length +2.4% accuracy,
arXiv:2505.13417). **Query-level**: FrugalGPT (arXiv:2305.05176), RouteLLM
(arXiv:2406.18665), reward-predicting allocators (arXiv:2410.04707), and
GPT-5's production router — per-query compute routing is deployed at
frontier scale; per-token width routing is not.

**Positioning against the test-time-scaling narrative** (the argument a
2026 paper must make): sequence-axis adaptivity decides *when to spend*
but pays uniform per-token width cost while spending — CoT cannot make an
individual token cheaper, only add more tokens. Width adaptivity is the
only axis that changes the price of the marginal token, applies to
prefill and non-reasoning workloads where TTS is inapplicable, and
compounds multiplicatively with sequence budgets (most thinking tokens
are themselves easy). Snell's finding that TTS cannot rescue problems
needing capacity closes the loop: adaptive width is adaptive capacity
access, which sequence scaling cannot emulate.

## 7. Load and budget control: the mechanism taxonomy

Four families (Track 10):

1. **Loss-based**: Shazeer's importance+load CV² losses; the canonical
   Switch/GShard α·E·Σf·P surrogate; ST-MoE router z-loss (logit
   magnitude, orthogonal to balance, arXiv:2202.08906); entropy
   regularizers. Gradients interfere with the task loss (asserted by
   DeepSeek, never formally proven — a theory gap).
2. **Controller-based**: Loss-Free Balancing's sign-updated bias
   (arXiv:2408.15664), LongCat's PID, ETR's quantile EMAs, φ-Balancing's
   mirror descent (arXiv:2605.15403). No gradient interference; settling
   dynamics; controls expectations only.
3. **Assignment-based**: BASE's linear assignment (arXiv:2103.16716),
   Sinkhorn/S-BASE (arXiv:2202.01169; Selective Sinkhorn
   arXiv:2511.08972), expert choice. Exact balance, batch-coupled —
   non-causal for AR text.
4. **Structural**: modality-partitioned groups (MoMa), null/zero experts,
   shared experts, hash routing.

The sharpest 2025–26 lesson is orthogonal to family: **balancing scope
dominates balancing mechanism**. Micro-batch balancing ≈ sequence-level
balancing suppresses specialization; global-batch scope restores it and
improves perplexity at up to 42.8B (Demons in the Detail,
arXiv:2501.11873; adopted by Qwen3); the Routing Testbed finds all
methods work at sufficient scope (arXiv:2604.07030); DeepSeek-V3 pairs
wide-scope control with a tiny sequence-scope guard. Balance is also
training-phase-dependent: routers deliberately trade balance back for
quality late in training (Three Phases, arXiv:2604.04230), and moderate
inference imbalance is cheaply clippable (Capacity-Aware Inference,
arXiv:2503.05066, ICLR 2026). **No published dose-response curve of
training-time imbalance vs quality exists** — a gap.

For per-token variable k under a **hard aggregate budget**, only
controllers and structural null-experts fit cleanly (LongCat: PID over a
zero-expert pool; AdaMoE: LB loss counting null slots; ETR: population
quantiles). Pure losses pin averages softly; assignment pins exactly but
breaks causality.

## 8. Theory: what exists, what is open

- **Why routing works**: GD-trained MoE provably specializes on
  cluster-structured data; nonlinearity and clusters both necessary (Chen
  et al., NeurIPS 2022, arXiv:2208.02813); learned routers provably beat
  fixed routing on clustered data (Dikkala et al., EMNLP 2023). Hash
  Layers (arXiv:2106.04426) and THOR (arXiv:2110.04260) remain the
  empirical counterweight at moderate scale.
- **Why k should vary**: optimal k provably scales with task compositional
  complexity, strictly between minimal and full activation
  (arXiv:2410.13964) — the license for adaptive k; over-selecting K is
  statistically costly, with parameter rates degrading from O(n^-1/2) to
  O(n^-1/12) (Nguyen/Ho, ICLR 2024, arXiv:2309.13850); granularity gives
  an exponential expressivity separation (arXiv:2505.06839);
  generalization bounds grow with k but only log(E) (arXiv:2604.09175).
- **Budget enforcement**: aux-loss-free bias formalized as a primal-dual /
  dual-ascent method with approximate-balance guarantees (Han & Zhong,
  NeurIPS 2025, arXiv:2512.03915) — the natural formalism to extend from
  "balance across experts" to "budget across tokens".
- **Estimators**: straight-through is a first-order approximation (ReinMax,
  arXiv:2304.08612); SparseMixer supplies accurate routing gradients
  without dense compute (arXiv:2310.00811); ProbMoE gives exact marginals
  for cardinality-constrained routing.
- **Open**: (a) the per-token theorem — heterogeneous token complexity ⇒
  adaptive k strictly dominates any fixed k at equal average FLOPs under
  GD training — does not exist; (b) a formal aux-loss interference
  theorem; (c) coupled dynamics of balance controller + task loss; (d) a
  bandit/regret treatment of token-level expert allocation.

## 9. Systems: what hardware prices

Training on modern stacks prices **aggregate load, not per-token k**:
grouped GEMMs (CUTLASS, DeepGEMM, MegaBlocks, TPU megablox) index by
per-expert token counts; DeepEP dispatch takes `[T, k_max]` indices with
−1 sentinels (variable k ≤ k_max native); Tutel switches capacity and
top_k per step at zero cost. Holding Σk fixed leaves GEMM rows, all-to-all
payload, and activation memory unchanged; the real costs are
tile-alignment padding (first-order for fine-grained experts — SonicMoE,
arXiv:2512.14080, 1.86x kernel headroom), router bookkeeping (DynMoE
slower; ReMoE ±3.9% is the parity proof), per-rank load variance, and
CUDA-graph decode's k_max padding (DeepGEMM masked layout).

Decode is memory-bound: latency tracks **unique experts loaded per GPU**,
not Σk (METRO arXiv:2512.09277; Lynx arXiv:2411.08982 — batching activates
the union of experts; BlockFFN adds chunk-level sparsity objectives
because token-level sparsity alone does not accelerate batched decode,
arXiv:2507.08771). Lower average k pays ~linearly at small batch, decays
with batch size, widens the bandwidth-bound regime where speculative
decoding compounds (MoESD, arXiv:2505.19645, 2.29x).

Credibility bar for any adaptive-allocation paper: wall-clock MFU and
tokens/s on a grouped-GEMM + EP stack at matched aggregate compute;
tile-padding waste vs granularity; router overhead; per-rank load
variance and step-time tails; a CUDA-graph-compatible k_max decode path;
decode throughput vs batch size with the unique-experts-per-GPU
distribution; quality at matched average k with balancing on. No dynamic-k
paper has delivered this full set.

## 10. Lessons from non-text domains

Adaptive allocation pays off where token-stream redundancy is structural
and predictable: background patches (V-MoE BPR: 15–30% of patches
suffice, arXiv:2106.05974), vision tokens in MLLMs (MoMa: 5.2x savings on
image vs 2.6x text, arXiv:2407.21770; VideoLLM-MoD: 80% of vision tokens
skip layers, arXiv:2408.16730; AnyExperts: −40% activations for
image/video vs only −10% for text, arXiv:2511.18314), and easy denoising
timesteps (DiffMoE's capacity predictor, arXiv:2503.14487; EC-DIT;
DyDiT, arXiv:2410.03456). What transfers to AR text: controller-pinned
mean budgets with floating per-token k (LongCat proves it at 560B), and
DiffMoE's recipe of training with competition then predicting budgets at
inference. What does not: batch-competitive mechanisms (BPR, EC, Expert
Race, global token pools) that need non-causal batch visibility — text
requires causal surrogates (historical statistics, population quantiles,
offline predictors). Text's redundancy is real but smaller (~10% vs ~50%),
per AnyExperts' modality split.

## 11. Scaling laws and frontier practice

Compute-optimal MoE beats dense at every budget and the gap widens with
scale (Krajewski, ICML 2024, arXiv:2402.07871, correcting Clark 2022's
fixed-token artifact, arXiv:2202.01169); optimal sparsity exists
(arXiv:2501.12370); MoE can even be memory-optimal (arXiv:2502.05172);
inference-aware laws shift optima toward fewer, over-trained experts
(arXiv:2404.02852). **Every scaling law treats per-token compute as a
constant** — adaptive-sparsity scaling laws are an unclaimed axis. All
disclosed frontier models route with fixed k except LongCat-Flash (above);
Kimi K2 chose sparsity 48 via its own sparsity law (arXiv:2507.20534).

## 12. The adversarial case (what a paper must survive)

1. Routers are weak difficulty estimators: hash/random routing matches
   learned routing at moderate scale; routers learn syntax and a standing
   committee, and saturate after ~1% of training. Countermeasure: measure
   k-vs-token-CE correlation directly; use confidence-derived signals.
2. Measured gains are small: +0.7% average (top-p), parity-not-quality in
   fine-tuning adapters; "negligible acceleration" reports for null-expert
   bookkeeping. Countermeasure: effective-compute accounting; pair the
   mechanism with an analysis contribution.
3. Decode may not pay: batch expert-union effect (Lynx, BlockFFN).
   Countermeasure: separate training-side and decode-side claims; claim
   decode only at small batch and with speculative-decoding composition.
4. The uniform-depth analogue failed to be adopted (MoD), and latent-depth
   underperforms explicit CoT at scale (LOTUS) — adaptivity proposals have
   a base rate of stalling. Countermeasure: width-count is the one axis
   whose systems story is already ragged-native.
5. The space is crowding fast (ETR 2026-03, DTop-p 2025-12, ProbMoE ICML
   2026, UniF-MoE 2026-08, φ-Balancing, DirMoE) — first-mover margins are
   months.

## 13. Open problems, ranked as publication opportunities

1. **Hard-budget servo routing at frontier config and scale.** Extend the
   bias-as-dual-variable formalism (arXiv:2512.03915) from balance to a
   per-batch compute budget; variable k ∈ [k_min, k_max] via thresholded
   sigmoid scores; fine-grained + shared-expert config; wall-clock EP
   validation per the §9 bar. No occupant; nearest neighbors lack the hard
   budget, the config, or the systems account.
2. **Decompose Expert Choice: leakage vs allocation.** Matched-FLOPs EC vs
   causal variable-k vs fixed-k, evaluated causally and teacher-forced.
   Zero occupancy; cheap; publishable at any sign.
3. **Adaptive-sparsity scaling laws.** Fit loss(C, allocation flexibility)
   and track where compute concentrates as scale grows; no law varies
   per-token compute today.
4. **The per-token dominance theorem.** Formalize heterogeneous token
   complexity ⇒ adaptive k dominates fixed k at equal average FLOPs;
   anchors: arXiv:2410.13964, 2309.13850, 2208.02813 (mixed-membership
   extension), 2512.03915.
5. **Nested-slice experts inside a standard MoE.** Each expert a
   matryoshka whose slice depth the router picks: size variation with
   homogeneous outer shapes — one kernel, directly answering Grove's 30%
   regression. Zero occupancy (MoNE is vision-encoder-only).
6. **Width×depth×length composition.** Dual-Path shows the axes are
   non-redundant at token granularity; no controlled study composes them
   under one budget.
7. **Graded per-token training-FLOPs allocation.** Rho-1 is binary
   train/skip; nothing allocates graded training compute per token.
8. **Reasoning-gap closure test.** Whether adaptive allocation
   differentially closes the sparse-model reasoning deficit at matched
   loss (Parrots/Nakamura prediction).
9. **Imbalance dose-response.** No published curve of training imbalance
   vs quality; needed to justify every balancing mechanism's cost.
10. **Bandit/regret formulation of token-level allocation** — absent
    entirely.

The strongest single-paper shape remains a mechanism with a hard budget
guarantee (1), an honest decomposition explaining why it works (2), and a
scaling slice (3), with wall-clock accounting throughout — each component
individually has precedent as publishable; no paper combines them.

## Track notes

Full per-paper entries with verification flags live in the session
scratchpad track files (dynamic-k; expert choice; depth; scaling laws and
frontier practice; systems; theory and lineage; token difficulty;
test-time compute; heterogeneous experts; load balancing and multimodal).
The Marin-specific evidence and experiment plan are in `research.md`.
