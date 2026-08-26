# Dynamic per-token compute allocation in MoE — background research

This brief is Marin-scoped: internal evidence, gate-shaped experiments, and
the decision context. The platform-independent field survey (ten tracks,
~200 sources, full design space) is `survey.md` in this directory.

## Background Research Brief

- Effort / stop rule / date: `high` / stopped when the five survey tracks
  converged on the same ranked gaps and further sources stopped moving them /
  2026-08-26.
- Provenance caveat: the sandbox egress proxy blocks direct fetches of
  arxiv.org, openreview.net, aclanthology.org, and huggingface.co. External
  claims were verified through search-layer retrieval of the actual paper
  pages plus GitHub-hosted code and READMEs, cross-checked across sources
  where possible; items that could not be pinned are marked UNVERIFIED in the
  track notes. Treat exact decimals as high-confidence but not hand-checked
  against PDFs.

### Question

Can an MoE router decide per-token compute (number of active experts, or
depth) dynamically instead of a fixed top-k, and does that close the quality
gap behind "dense feels stronger" — at a wall-clock cost low enough to
survive Marin's effective-speedup gates? What is published, what is not, and
where is the publishable gap?

### Current Marin Context

The grug MoE recipe (`experiments/grug/moe/README.md`, `model.py`) routes
with a **fixed top-k** and is already built around a per-expert threshold
statistic:

- Agent-screen scale: 256 routed experts, `num_experts_per_token = 4`, one
  shared dense MLP per block. Hero scale
  (`experiments/grug/moe_hero_ep/heuristic.py`): 384 routed experts,
  **k = 8**, 48 layers, 2 shared experts.
- Router: linear fp32 projection; **sigmoid combine weights** on unbiased
  logits, renormalized to sum 2.5; softmax used only for stats.
- **QB (quantile balancing)**: per-expert β is the top-k logit threshold
  averaged across the batch; the next step applies `router_bias := -β` under
  `stop_gradient` (`train.py::_apply_qb_betas`). No aux load-balancing loss.
  QB was validated at 32B-A5B / 1e22 FLOPs (Open Athena blog "MoE Quantile
  Balancing"; site egress-blocked from this session, claim cited from
  `README.md`).
- Capacity factor 1.0 with token dropping; hero alerting tolerates up to 7%
  `moe_drop_fraction` (`docs/ops/hero-run-health-alerts.md`). Dropping is
  itself an *unlearned* form of variable per-token compute.
- Expert parallelism via `ragged_all_to_all`, ring, or DeepEP
  (`lib/levanter/src/levanter/grug/_moe/`); the DeepEP path already masks
  `recv_topk_idx >= 0`, i.e. "empty slot" tokens are plumbing-supported.

Key structural observation: **QB already computes exactly the per-expert
acceptance threshold that a threshold-based dynamic-k router needs.**
Replacing "select top-K" with "select experts whose biased logit clears a
threshold", while the QB bias controller pins the *average* k to the
hardware budget, is a small delta in `model.py` terms, and the ragged EP
stack prices aggregate load, not per-token k.

### Internal Prior Work

Evidence from the Agent MoE screen (80 gated experiments,
`docs/reports/agent-moe-experiments.md`, snapshot 2026-08-20; speedups are
wall-clock effective speedups unless noted):

- **[#5409 Null experts](https://github.com/marin-community/marin/issues/5409)
  — the direct internal test of AdaMoE-style adaptive capacity. "Did not
  work", but read carefully:** the design widened routing to pick 5 of 80
  (16 null experts, weight-0 remapped to expert 0), so dispatch processed
  T×5 pairs regardless of null hits. Model-FLOPs speedup was **positive
  (≈1.01–1.04x)**; wall-clock was 0.74–0.91x. The failure was the k=5
  dispatch cost, **not** the learning signal. An adaptive design that keeps
  aggregate dispatch at k·T (variable per-token k around a fixed mean) is
  untested internally.
- [#4899 Finer expert granularity](https://github.com/marin-community/marin/issues/4899):
  loss improved, throughput −30% → 0.72–0.76x. Same lesson: quality gains
  die at the dispatch bill.
- [#5387 256 routed experts](https://github.com/marin-community/marin/issues/5387):
  mixed; benefit grows with scale (1.17x d768, 1.252x d1024), OOM at d1280.
- [#4900 Slim layers](https://github.com/marin-community/marin/issues/4900):
  promising — first-layer MoE→dense nearly loss-neutral, best 1.059x.
  Layer-heterogeneous compute has headroom.
- Router-modification track record is mostly negative and sets the risk
  prior: frozen router 0.59–0.65x
  ([#5502](https://github.com/marin-community/marin/issues/5502) — learned
  routing directions matter a lot), MLP router <1x
  ([#5507](https://github.com/marin-community/marin/issues/5507)), combine
  activation reorderings catastrophic
  ([#4901](https://github.com/marin-community/marin/issues/4901)), combine
  weight floor failed
  ([#5477](https://github.com/marin-community/marin/issues/5477)),
  sqrt-softplus combine failed
  ([#5486](https://github.com/marin-community/marin/issues/5486)).
  Positive exceptions: selective router z-loss promising, 1.015–1.036x
  ([#5491](https://github.com/marin-community/marin/issues/5491));
  [#7409 Identity Hyper-Connections](https://github.com/marin-community/marin/issues/7409)
  (token-dependent residual routing) **worked** — token-conditional gating
  helps when it does not touch dispatch.
- [#5515 Pick five + smaller shared expert](https://github.com/marin-community/marin/issues/5515):
  ~neutral (0.993–1.011x) — simply raising k is not the answer either.
- Gate framework (`experiments/grug/moe/agent.md`): gate 1 = effective
  wall-clock speedup at d512 (3.82e17 FLOPs) and d768 (2.81e18); gate 2 =
  four scales + pinned-asymptote scaling-law projection to 1e21/1e23. Any
  dynamic-load claim must clear this, in wall-clock terms.

### External Prior Art

Full per-paper notes live in the five track files under the session
scratchpad; this section keeps the claim-relevant core.

#### Token-local dynamic-k routing (train/inference consistent)

- **ReMoE** (Wang, Chen, Zhu — ICLR 2025, arXiv:2412.14711; Megatron code):
  ReLU gates make per-token k fully variable and differentiable; adaptive L1
  feedback holds average sparsity at the top-k budget. From-scratch (Pile,
  30B tokens, ≤978M active): consistently beats TopK, and the **gap grows
  with expert count**. Wall-clock: ±3.89% of TopK — the strongest published
  evidence that variable k is nearly free in training. No frontier config,
  no EP-scale numbers.
- **Top-p routing** ("Harder Tasks Need More Experts", Huang et al. — ACL
  2024, arXiv:2403.07652): cumulative-probability threshold; from-scratch
  3.5B-total/100B tokens; +0.7% avg downstream over top-2 with <90%
  activated params, >2% on BBH; average k converges to ~1.8 and deeper
  layers take more experts. Load held only softly by entropy + balance
  losses; no wall-clock.
- **DTop-p** (arXiv:2512.13996): top-p with a **PI-controller-learned
  threshold** under a global sparsity constraint; beats top-k and fixed
  top-p at matched average FLOPs. Closest published relative of a
  servo-controlled threshold router.
- **Expert Threshold Routing (ETR)** (arXiv:2603.11535, 2026-03 preprint):
  per-expert EMA-calibrated thresholds, identical per-token rule at train
  and inference, EC-like variable allocation with lossless balancing;
  from-scratch FineWeb-Edu to **2.4B**: −0.067 CE vs token-choice ≈ same
  loss with 1.6x fewer tokens. **Closest competitor to a QB-threshold
  design**; single group, unreplicated, no wall-clock or EP story.
- **AdaMoE** (EMNLP 2024 Findings, arXiv:2406.13233): null experts inside a
  raised fixed top-k; Mixtral fine-tune −15.2% FLOPs at +0.7pt accuracy.
  Fine-tuning only; secondhand reports (BEAM, arXiv:2605.14438) say the
  null-expert bookkeeping yields "negligible or no acceleration" in
  practice. This is the published analogue of Marin #5409, with the same
  structural flaw (slot count rises to express adaptivity).
- **MoE++** (ICLR 2025, arXiv:2410.07348) — zero/copy/constant
  zero-computation experts inside fixed slots; from-scratch 0.6–7B;
  1.1–2.1x measured expert-forward throughput. Research antecedent of
  LongCat-Flash.
- Others: DynMoE (ICLR 2025, per-expert learned thresholds, ≤3B
  fine-tuning); Ada-K (ICLR 2025, RL allocator, >20% measured decode
  speedup, post-hoc only); DirMoE (arXiv:2602.09001, Bernoulli selection +
  expectation-controlled k); Routing-Free MoE (arXiv:2604.00801, expert
  self-activation thresholds); Grove MoE (arXiv:2508.07785, heterogeneous
  big.LITTLE experts, 33B upcycled); UniF-MoE (arXiv:2608.10392, frames
  shared/fine-grained/dynamic-k as one allocation problem); BlockFFN
  (arXiv:2507.08771, ReLU router + **chunk-level** sparsity objectives
  because token-level sparsity alone does not accelerate batched decode).
- **The specific combination is unoccupied**: no retrieved work marries an
  aux-loss-free per-expert bias controller (DeepSeek/QB style,
  bias-before-selection, sigmoid scores) to per-token variable k, at any
  scale — the pieces exist separately (fixed-k bias balancing in
  DeepSeek-V3; variable k under aux-loss or expectation penalties in the
  works above; ETR's EMA thresholds and DTop-p's PI controller are the
  near-misses).

#### Expert-choice / aggregate-capacity allocation and the causality wall

- **Expert Choice** (NeurIPS 2022, arXiv:2202.09368): experts pick tokens;
  per-token allocation is heavy-tailed (most tokens 1–2 experts, ~3% >4)
  and **capping it costs ~1 fine-tuning point** — the variable tail carries
  gain. >2x convergence at 8B/64E. Non-causal: selection depends on future
  tokens.
- **Leakage is quantified**: DeepSeek's loss-free-balancing paper
  (arXiv:2408.15664, App. D.1) bounds EC leakage at ~50 bits/token for a
  modest config — enough "for each token to determine its successor's
  identity". EC's convergence gains therefore conflate leakage with
  allocation benefit, and **no published work decomposes the two**. The
  cleanest indirect evidence the gains are real: EC wins where causality is
  free — diffusion LMs (EC-DLM, arXiv:2604.01622, 2x convergence) and 97B
  text-to-image DiTs (EC-DIT, arXiv:2410.02098), and vision router studies
  (arXiv:2401.15969) where EC > token-choice.
- Causal fixes all give up a leg of {aggregate competition, consistency,
  scale}: MoD/MoR's aux predictor (~97% fidelity, train forward stays
  non-causal, ≤3B); Brainformers' unevaluated decode suggestion; Lory's
  segment routing (causal but abandons per-token adaptivity); SeqTopK's
  online expert cache (fine-tuning retrofit). Batch-level EC at inference
  is additionally a **security liability** (Buffer Overflow in MoE,
  arXiv:2402.05526; prompt stealing, arXiv:2410.22884).
- **Duo-LLM** (Apple, arXiv:2410.10846): oracle study — trained routers sit
  far from the adaptive-compute optimum; extra compute on most tokens is
  wasted. The headroom EC targets is real and unclaimed in causal LMs.

#### Depth-wise adaptive compute (the cautionary parallel)

- MoD (arXiv:2404.02258, preprint only, ≤3B, loss-only, ~1.5% at matched
  FLOPs) was **never independently replicated**, and follow-ups call its
  routers unstable and retrofit-costly (MoDification NAACL 2025; A-MoD;
  GateSkip; Dr.LLM). No frontier adoption, including DeepMind.
- The systemic reasons transfer to any per-token adaptivity proposal:
  batch desynchronization, KV-cache holes (CALM's state propagation later
  shown harmful, arXiv:2407.20272), train/inference inconsistency of
  sequence-level top-k, and a cheaper competitor winning each niche
  (speculative decoding for exact-output acceleration; MoE width-sparsity
  for conditional compute). Live threads: MoR-style recursion + token depth
  (NeurIPS 2025, continuous depth-wise batching, 2.06x throughput at 360M),
  FlexiDepth's allocation-pattern dataset (retrieval tokens need few
  layers, arithmetic many).
- Width (experts) beats depth (layers) as the adaptivity axis on systems
  grounds: expert dispatch is already ragged and batch-friendly, KV is
  untouched, and the marginal unit (one expert) is small.

#### Scaling laws, the dense asymmetry, and frontier practice

- MoE vs dense: Clark 2022 (arXiv:2202.01169) said routing gains fade by
  ~1T — an artifact of fixed 130B training tokens; Krajewski 2024
  (arXiv:2402.07871) shows the compute-optimal MoE advantage **widens**
  with scale and granularity; Abnar 2025 (arXiv:2501.12370) finds an
  optimal sparsity level; Ludziejewski 2025 (arXiv:2502.05172) shows MoE
  can even be memory-optimal. **No scaling-law paper treats per-token
  compute as a variable** — uniform allocation is an unexamined assumption
  of every law.
- The dense gap is **reasoning-shaped**: at fixed pretraining loss, more
  active compute → better reasoning while total params → memorization
  (Mixture of Parrots, arXiv:2410.19034, ICLR 2025, incl. a width
  lower-bound theorem; Nakamura, arXiv:2508.18672, ICLR 2026 oral: extreme
  sparsity widens the loss→downstream generalization gap for reasoning).
  Top-p's "+2% BBH, more experts on reasoning domains" is the only direct
  evidence connecting dynamic k to that gap, and it is small-scale.
- Adversarial base rates: learned routing barely beats random/hash at small
  scale (Hash Layers arXiv:2106.04426; THOR arXiv:2110.04260); routers
  learn syntax/token identity, not semantic difficulty (Mixtral analysis;
  "Illusion of Specialization" arXiv:2601.03425 — a domain-invariant
  "standing committee" carries most routing mass); routing saturates after
  ~1% of pretraining (OLMoE arXiv:2409.02060).
- Frontier practice 2024–2026: **every disclosed production model uses
  fixed k** (DeepSeek-V3 671B k=8 sigmoid+bias, no drops; Kimi K2 1.04T
  k=8; Qwen3-235B k=8; GLM-4.5 k=8 loss-free; gpt-oss k=4; Llama 4
  Maverick k=1+shared; Hunyuan-Large k=1 with recycle routing; Step-3 k=3)
  — **except Meituan LongCat-Flash** (arXiv:2509.01322, 560B): 512 FFN +
  256 zero-computation experts, 12 fixed slots, PID-controlled bias
  steering average real-expert load; active params vary 18.6–31.3B/token
  (mean ~27B). The one production existence proof — and it keeps slots
  fixed and dynamism as variance around a servo-controlled budget, i.e.
  exactly the "fixed aggregate, variable allocation" shape.

#### Systems constraints and the wall-clock bar

- Modern training stacks price **aggregate load, not per-token k**: grouped
  GEMMs (CUTLASS, DeepGEMM, MegaBlocks, megablox/gmm on TPU) are indexed by
  per-expert token counts; DeepEP dispatch takes `[T, k_max]` indices with
  −1 sentinels (variable k ≤ k_max native); vLLM holds k as a rectangular
  dim nullable per slot. Holding Σk constant leaves GEMM rows, all-to-all
  payload, and activation memory unchanged.
- Real costs to engineer around: tile-alignment padding waste (first-order
  for fine-grained experts — SonicMoE arXiv:2512.14080, vendored in
  Marin's `sonic.py`, 1.86x kernel headroom); router bookkeeping (DynMoE
  slower than fixed-k; ReMoE ±3.9% is the parity proof); per-rank load
  variance and worst-case comm buffers (FasterMoE cost model; DeepEP LL
  static bounds); CUDA-graph decode needs k_max padding (DeepGEMM masked
  layout exists for exactly this).
- Decode is memory-bound: runtime tracks **unique experts loaded per GPU**,
  not Σk (METRO arXiv:2512.09277; Lynx arXiv:2411.08982 — batching
  activates the union of experts and "negates MoE's efficiency"; BlockFFN's
  chunk-sparsity argument). Lower average k pays ~linearly at small batch,
  decays with batch size unless routing is batch-aware, and widens the
  bandwidth-bound regime where speculative decoding compounds (MoESD
  arXiv:2505.19645, 2.29x).
- Credibility bar for a paper (per the systems track): wall-clock MFU and
  tokens/s on a grouped-GEMM + EP stack at matched aggregate compute;
  report tile-padding waste vs granularity, router overhead, per-rank load
  variance/tail step time, a CUDA-graph-compatible k_max decode path, and
  decode throughput vs batch size with the unique-experts-per-GPU
  distribution — plus quality at matched **average** k with balancing on.

### Negative / Failed Leads

- Echo federated search is unavailable in this sandbox (`uv run
  infra/echo/cli.py` fails building the venv: the resiliparse wheel host is
  egress-blocked). Internal pass used the repo's report digest, JSONL
  snapshot, code, and public issue pages instead.
- `openathena.ai` (QB and Delphi blogs) is egress-blocked; QB claims cited
  via in-repo references.
- Searches for a published decomposition of Expert Choice's gains into
  leakage vs allocation found nothing — a meaningful absence (it is one of
  the proposed contributions below).
- Searches for any frontier model shipping true variable-slot routing found
  none; LongCat-Flash is the only production system with variable
  *effective* compute, via zero-computation experts.

### Evidence Map

#### Claim: At matched pretraining FLOPs, per-token-variable k beats fixed top-k on loss — but only demonstrated ≤2.4B active, never in frontier config
- Support: ReMoE (consistent wins, growing with expert count);
  top-p (+0.7% avg, +2% BBH); DTop-p; ETR (−0.067 CE at 2.4B);
  MoE++ (0.6–7B); EC's capping ablation (variable tail carries ~1pt);
  EC-DLM/EC-DIT where causality is free; Marin #5409 model-FLOPs +1–4%.
- Contradictions: absolute gains are small (<1% avg downstream for top-p);
  Duo-LLM oracle gap (trained routers far from optimum); Hash/THOR router
  skepticism; AdaMoE-class = parity-not-quality in fine-tuning.
- Directness to Marin: high — grug's QB/sigmoid/fine-grained/shared config
  is the exact untested regime, and the gate ladder measures the right
  quantity (wall-clock effective speedup).
- Confidence: medium.
- Action: run the QB-threshold gate-1 experiment (below).

#### Claim: The bias-servo + variable-k combination is unpublished; near-misses exist but none at scale, none with frontier config, none with EP wall-clock
- Support: targeted searches across all five tracks; nearest neighbors ETR
  (EMA thresholds, 2.4B, preprint), DTop-p (PI controller on a global
  threshold), DirMoE, Routing-Free MoE, LongCat-Flash (production, but
  fixed slots + zero-experts rather than variable slots).
- Contradictions: the space is moving fast (ETR 2026-03, DTop-p 2025-12,
  UniF-MoE 2026-08) — first-mover margin is months, not years.
- Confidence: high on current absence; medium on it lasting a review cycle.
- Action: differentiate on the axes competitors lack — hard servo-controlled
  aggregate budget, frontier config, wall-clock EP validation, scaling-law
  treatment — not on "first threshold router".

#### Claim: EC-style aggregate allocation cannot be shipped as-is in causal LMs, and its headline gains are partly leakage — undecomposed in the literature
- Support: ~50 bits/token leakage bound (arXiv:2408.15664 App. D.1); MoD/MoR
  predictor fidelity ~97%, train forward non-causal; Soft MoE's verbatim
  causality caveat; buffer-overflow security results; Brainformers'
  unevaluated suggestion.
- Contradictions: diffusion/vision EC wins suggest the allocation benefit is
  real once leakage is impossible.
- Confidence: high.
- Action: the leakage-vs-allocation decomposition is a cheap, novel,
  citable experiment (below).

#### Claim: With Σk held constant, variable per-token k costs ~nothing to train on Marin's stack; the wall-clock risks are tile padding, router bookkeeping, and load variance — not FLOPs
- Support: grouped-GEMM/EP indexing by per-expert counts; DeepEP −1
  sentinels (already masked in levanter's `ep_deepep.py`); ReMoE ±3.9%;
  Tutel per-step capacity/top-k switching; TPU megablox static-shape +
  runtime group sizes.
- Contradictions: SonicMoE shows padding waste is first-order for
  fine-grained experts; DynMoE measured slower; AdaMoE-class "no
  acceleration" reports; Marin #5409/#4899 both died on dispatch overhead.
- Directness: very high — the levanter grug EP code is the deployment
  target and already half-supports ragged k.
- Confidence: medium-high for training at fixed Σk; low for decode gains at
  large batch (unique-experts-per-GPU effect).
- Action: instrument per-token k distribution, padding waste, and step-time
  tail in the gate-1 run; treat decode as a separate, later claim.

#### Claim: The dense-vs-MoE gap that motivates this work is reasoning-shaped, and nobody has tested whether adaptive allocation specifically closes it
- Support: Parrots (ICLR 2025) theory + empirics; Nakamura (ICLR 2026 oral);
  Abnar sparsity/task asymmetry; top-p's BBH signal.
- Contradictions: routers may not detect "reasoning-hard" tokens (they
  learn syntax/identity; standing-committee results); loss-matched
  downstream gaps mean loss-only gates can miss the effect.
- Confidence: medium on the asymmetry itself (multiple independent
  sources); low on adaptivity closing it (untested — that is the point).
- Action: add a reasoning-vs-memorization eval split to gate experiments;
  measure per-token k against token-level loss and domain.

### Publication Angles

Ranked by defensibility for a top venue (this area publishes at ICLR /
NeurIPS / ICML; "顶刊" in this field effectively means those plus
TMLR/JMLR for the scaling-law variant):

1. **Servo-budgeted threshold routing at frontier config** ("QB-threshold" /
   QBT). Fixed aggregate budget Σk = K̄·T enforced by the existing QB bias
   controller (a hard, servo-controlled constraint no prior work has);
   per-token k ∈ [k_min, k_max] from thresholding sigmoid-scored biased
   logits; batch-independent at inference; zero marginal dispatch at fixed
   Σk on the ragged EP stack. Contributions vs ETR/DTop-p/ReMoE: frontier
   config (fine-grained + shared + sigmoid + aux-loss-free bias), hard
   budget rather than expectation control, wall-clock EP validation at
   multi-B active scale, gate-2-style scaling-law projection. Risk:
   crowded, fast-moving mechanism space; must beat, not just match, ReMoE
   and fixed top-k at matched wall-clock.
2. **Decomposing Expert Choice: leakage vs allocation.** Train EC,
   causal-consistent QBT, and fixed top-k at matched FLOPs; evaluate under
   strictly causal metrics; report how much of EC's 2x convergence
   survives. Nothing published does this; cheap at gate-1 scales; citable
   regardless of sign. Strong "analysis paper" backbone if angle 1's gains
   are marginal.
3. **Scaling laws for adaptive sparsity.** Extend the granularity-law axis
   (Krajewski) with allocation flexibility: fit loss(C, k-variance) over
   the gate ladder, and track where compute concentrates (per-token k vs
   token loss/domain/depth) as scale grows. No scaling-law paper varies
   per-token compute; pairs naturally with Marin's existing ladder
   tooling and would interest the Delphi audience.
4. **The reasoning-gap test.** Whether adaptive allocation differentially
   moves reasoning-heavy evals at matched loss (connecting Parrots/Nakamura
   to dynamic routing). Highest upside narrative ("dynamic MoE closes the
   dense reasoning gap"), highest risk (routers may not target the right
   tokens; effects may need scale that only gate-2+ provides).

The strongest paper is likely 1 + 2 + a slice of 3: a mechanism with a hard
budget guarantee, an honest decomposition explaining *why* it works (or what
EC's gains really were), and scaling evidence — with wall-clock accounting
throughout, which nearly no prior work in this space provides.

### Recommended Next Experiments

#### 1. QB-threshold routing holds Σk fixed and beats top-4 at gate 1
- Minimum experiment / baseline: grug d512 + d768 vs the README baseline
  table. Implementation: select experts with `biased_logit > τ` where τ is
  the QB-controlled threshold; clamp k ∈ [1, 8]; keep sigmoid combine and
  renorm; servo the bias update to target E[k] = 4 (the existing β
  machinery, retargeted from per-expert balance to joint balance + budget).
  Instrument: per-token k histogram vs token CE, drop/overflow rate,
  padding waste, step-time tail.
- Expected signal / falsifier: effective wall-clock speedup > 1 at both
  scales with k-CE correlation positive; falsified by speedup < 1 at
  matched Σk (which, given #5409's +FLOPs result, would localize the
  problem to learning dynamics, itself a useful negative).
- Cost / risk: two gate-1 cells (~d512/d768 budgets); low. Sources: ReMoE,
  ETR, DTop-p, #5409, QB code.

#### 2. Leakage-vs-allocation decomposition of Expert Choice
- Minimum experiment: at d512, train (a) EC with sequence-level top-k, (b)
  QBT, (c) fixed top-4, matched FLOPs; evaluate all three with strictly
  causal eval; additionally eval (a) with teacher-forced routing to expose
  the leakage share.
- Expected signal: EC(causal-eval) − top-k quantifies true allocation
  benefit; EC(teacher-forced) − EC(causal-eval) quantifies leakage.
  Falsifier for the whole agenda: allocation share ≈ 0.
- Cost / risk: one extra d512-scale run + eval plumbing; low.

#### 3. Adaptive-sparsity ladder (gate 2 + laws)
- Only if 1 passes gate 1: run d1024/d1280, fit the pinned-asymptote law,
  project 1e21/1e23; log allocation-entropy and k-variance trajectories per
  scale for the scaling-law analysis.
- Cost: standard gate-2 budget; medium.

#### 4. Reasoning-vs-memorization eval split
- Piggyback on 1–3: report Paloma macro plus a reasoning slice (BBH-style)
  and a knowledge slice; test the Parrots/Nakamura prediction that
  adaptivity helps the reasoning slice disproportionately at matched loss.
- Cost: eval-only; low.

### Hypothesis Queue Update

1. (new, ranked #1) Variable per-token k at hard-fixed Σk improves
   effective wall-clock speedup in the grug recipe — gate 1 per experiment
   1. Supported by ReMoE/ETR/#5409-FLOPs; threatened by router-quality
   adversarial results.
2. (new) EC's convergence advantage is mostly allocation, not leakage —
   experiment 2 decides; diffusion-EC evidence weakly supports.
3. (new) Adaptivity's gains concentrate on reasoning-heavy tokens —
   experiment 4; weakly supported by top-p BBH signal.
4. (carried) Layer-heterogeneous compute (slim layers #4900) remains a
   cheaper orthogonal win; alternating dense/MoE (#6443) still unevaluated.

### Source Ledger

| Source | Type | Location | Claim used for | Confidence | Notes |
|---|---|---|---|---|---|
| ReMoE | paper + code | arXiv:2412.14711; thu-ml/ReMoE | variable k beats top-k from scratch; ±3.9% wall-clock | high | ICLR 2025; ≤1B active |
| Expert Threshold Routing | paper | arXiv:2603.11535 | closest competitor; per-expert EMA thresholds at 2.4B | medium | 2026-03 preprint, unreplicated |
| DTop-p | paper | arXiv:2512.13996 | PI-controlled threshold routing | medium | closest controller relative |
| Top-p routing | paper | arXiv:2403.07652 | +0.7% avg / +2% BBH; k tracks difficulty | high | ACL 2024; no wall-clock |
| AdaMoE | paper | arXiv:2406.13233 | null-expert adaptivity, FLOPs-only gains | high | EMNLP 2024 Findings; = #5409 design |
| MoE++ | paper | arXiv:2410.07348 | zero-compute experts, measured throughput | high | ICLR 2025; LongCat antecedent |
| Expert Choice | paper | arXiv:2202.09368 | variable-allocation value; capping ablation | high | NeurIPS 2022; non-causal |
| Loss-free balancing | paper | arXiv:2408.15664 | bias controller; EC leakage ≈50 bits/token | high | DeepSeek; fixed-k only |
| Mixture-of-Depths | paper | arXiv:2404.02258 | EC-per-layer; causal predictor fix; unreplicated | high | preprint only; critiques verified |
| MoR | paper | arXiv:2507.10524 | aux-loss beats aux-router; depth-wise batching | high | NeurIPS 2025 |
| Lory | paper | arXiv:2405.03133 | causal segment soft-merging | medium | COLM 2024 |
| EC-DLM / EC-DIT | papers | arXiv:2604.01622 / 2410.02098 | EC gains real when causality free | medium | diffusion regimes |
| Buffer Overflow in MoE | paper | arXiv:2402.05526 | batch-dependent routing = security liability | high | DeepMind |
| Duo-LLM | paper | arXiv:2410.10846 | oracle headroom; routers far from optimum | medium | Apple, PMLR v262 |
| Mixture of Parrots | paper | arXiv:2410.19034 | experts help memorization > reasoning | high | ICLR 2025 |
| Nakamura et al. | paper | arXiv:2508.18672 | active compute → reasoning at fixed loss | high | ICLR 2026 oral |
| Abnar et al. | paper | arXiv:2501.12370 | optimal sparsity; task asymmetry | high | Apple |
| Krajewski et al. | paper | arXiv:2402.07871 | granularity laws; MoE gap widens with scale | high | ICML 2024 |
| Clark et al. | paper | arXiv:2202.01169 | fixed-token caveat in early laws | high | ICML 2022 |
| Hash Layers / THOR | papers | arXiv:2106.04426 / 2110.04260 | router-quality adversarial base rate | high | NeurIPS 2021 / ICLR 2022 |
| Illusion of Specialization | paper | arXiv:2601.03425 | standing-committee routing mass | medium | ACL 2026 |
| OLMoE | paper | arXiv:2409.02060 | routing saturates at ~1% of training | high | open-data MoE |
| DeepSeek-V3 | report | arXiv:2412.19437 | frontier fixed k=8, sigmoid+bias, no drops | high | production anchor |
| Kimi K2 | report | arXiv:2507.20534 | 1.04T sparsity-48 via own sparsity law | high | production anchor |
| LongCat-Flash | report | arXiv:2509.01322 | production variable effective compute; PID bias | high | the existence proof |
| MegaBlocks | paper + code | arXiv:2211.15841; databricks/megablocks | dropless kernels indexed by per-expert counts | high | MLSys 2023 |
| DeepEP | code | deepseek-ai/DeepEP | −1 sentinels: variable k ≤ k_max native | high | README + docstrings |
| SonicMoE | paper + code | arXiv:2512.14080; vendored `sonic.py` | tile-padding waste first-order for fine-grained | high | Dao lab |
| METRO / Lynx / BlockFFN | papers | arXiv:2512.09277 / 2411.08982 / 2507.08771 | decode = unique-experts-bound; batch union effect | medium | decode-side caveats |
| Tutel | paper + code | arXiv:2206.03382; microsoft/tutel | per-step capacity/top-k switching is free | high | MLSys 2023 |
| Agent MoE digest | report | `docs/reports/agent-moe-experiments.md` | #5409/#4899/#5502 etc. | high | snapshot 2026-08-20 |
| grug MoE code | Marin code | `experiments/grug/moe/`, `lib/levanter/.../grug/_moe/` | QB mechanism; ragged EP readiness | high | read this session |
| Hero config | Marin code | `experiments/grug/moe_hero_ep/heuristic.py` | 384E k=8, 2 shared | high | current hero |

### Handoff

- Issue `Prior work` block (for a future experiment issue):
  Fixed top-k is the only routing regime Marin has run (#5409 tested
  AdaMoE-style null experts at k=5 and failed on dispatch cost with
  positive model-FLOPs signal). Externally, variable per-token k wins
  small-scale from-scratch comparisons (ReMoE ICLR 2025; top-p ACL 2024;
  ETR arXiv:2603.11535 at 2.4B) but has never been run with a hard
  bias-servo budget, frontier config, or EP wall-clock accounting; expert
  choice's gains are confounded by ~50 bits/token leakage
  (arXiv:2408.15664) and undecomposed; production practice is fixed-k
  everywhere except LongCat-Flash's zero-computation experts
  (arXiv:2509.01322). QB's β statistic already computes the per-expert
  thresholds a dynamic-k router needs.
- Open questions: whether QB's balance servo and a budget servo can share
  one controller without oscillation; k_min floor (0 vs 1) interaction
  with the shared expert; decode-path story for the paper (k_max padding
  under CUDA graphs vs TPU static shapes).
- Stop reason: five survey tracks converged; remaining uncertainty is
  empirical, not bibliographic.
