# Pre-registration 12: training-time interventions on the counterfactual calendar (RQ3, RQ4)

**Status: DRAFT** (2026-11-30), for David and Sophie to edit. Nothing here has been implemented or run. Every
choice marked **[freeze]** is a decision for David, with a recommended default. No Modal spend before a cost estimate
and David's "go".

## 0. Where this comes from

**The proposal** (`project_neuro_240 (5).pdf`):
- **§1 and Figure 1:** RQ3 asks how well each intervention shapes or perturbs what the model learns during LoRA, and
  whether the checkpoint where it starts matters. RQ4 asks what happens to the concept manifold in raw, SAE and BSF
  space.
- **Figure 1's bottom row** lists eight training-time interventions, one per run, each used to **enhance or erase** a
  concept:

| family | intervention | Figure 1's gloss |
|---|---|---|
| Shaping | expression shaping | penalize presence of the concept |
| Shaping | reliance shaping | penalize influence on the output |
| Training data | data coverage | which examples are seen |
| Training data | data scheduling | when examples are seen |
| Training data | geometry-aware data injection | add data as the manifold forms |
| Prompt, reward, steering | prompt inoculation | explain the concept away in the prompt |
| Prompt, reward, steering | reward signal changes | reweight the loss by concept activation |
| Prompt, reward, steering | manifold steering | move activations along the manifold |

- **§2 "Interventions":**
  - Reliance shaping, expression shaping and manifold steering use the SAE and BSF spaces to single out the concept.
  - Coverage alters which concept examples are seen, and scheduling when.
  - The data injection adds concept examples at the checkpoint where the manifold starts to form.
  - Inoculation adds tokens to the prompt that give the concept away.
  - Every intervention reports the output behaviour and whether **support accuracy** is kept.
  - "At chosen checkpoints, we perform concept patching (swap the concept activations of two inputs)."
- **§2 "Concepts":** the counterfactual concept is the perturbed calendar the model is fine-tuned on (e.g. "August is
  the month after June"). The goal is "to single out this concept that leads the model to generate incorrect
  information". Manifold-aware concepts are the boards.

**What the project already established:**
- **The concept:** GPT-2 small, layer 7 (`blocks.6.hook_resid_post`), the month circle, and the April↔August swap
  (pre-registration 01).
- **Its timing at 10-step resolution (pre-registration 09):**

| run (LoRA rank 16, April↔August) | behaviour onset (A_band) | geometry onset (F_band) | 90% accuracy (A_90) | best step |
|---|---|---|---|---|
| seed 0 | 50 | 60 | 170 | 200 |
| seed 1 | 30 | 50 | 1,050 | 700 |
| seed 2 | 50 | 80 | 140 | 300 |

- **The SAE and BSF:** the pre-registration 08 winners on GPT-2 L7, `sae_k48_owt` and `bsf3_l16_owt`. Both preserve
  the month circle and track the swap.
- **The swap in featurizer space at every dense checkpoint:** pre-registration 11 (running now).

**Scope of this pre-registration:**
- **In scope:** the counterfactual calendar concept, i.e. the eight interventions plus concept patching, LoRA rank 16
  only (the proposal's setting).
- **Next, as pre-registration 13:** the board ("manifold-aware") concepts. The natural target there is **enhance**:
  get the Möbius and Klein twist learned, which pre-registrations 07 and 10 found is not learned.
- **Out of scope:**
  - "Blind manifold identification" by an LLM agent (proposal §3), which is a separate study;
  - manifold forcing, which was done in pre-registration 07.

## 1. Questions

**Q1 (RQ3, effect).** For each intervention, how much does it change what the model learns about the swapped
calendar, and at what cost to support accuracy?
- The direction is fixed in advance per intervention (§3).
- **Primary readout:** critical swapped-calendar test exact match (EM_cf) at the final step.
- **Support:** real-calendar test exact match (EM_true) and WikiText-2 perplexity.

**Q2 (RQ3, timing).** Does the effect depend on the checkpoint where the intervention starts? The start points are
step 0, step 50 (the onsets above) and step 200 (after 90% accuracy in two of three seeds).

**Q3 (RQ2 inside RQ3).** For the four representation-based interventions, does the concept singled out by the SAE,
the BSF or raw activations give the larger effect at the same support cost?

**Q4 (RQ4).** When an intervention changes the behaviour, what happens to the month circle and the swap? The readouts
are raw S and circle presence, S_feat in SAE and BSF space, and the dissociation classes of §4.3.

**Q5 (concept patching, at chosen checkpoints).** Does the model use the circle? This is inference only, on the
already-trained pre-registration 09 runs.

## 2. Shared design

### 2.1 Training runs (all interventions)

- **Model and method:** GPT-2 small; LoRA rank 16 at the selected LR 1e-3 (`configs/gate_run_grid.yaml`); the
  April↔August arm.
- **Recipe:** the gate's Amendment 7 recipe, unchanged:
  - answer-only loss, mean(answer CE) + 1.0 × mean(WikiText CE);
  - 24 relation + 8 WikiText rows per batch;
  - 50 warm-up steps.
- **Fixed length: 800 steps, no early stopping [freeze].** Every run has the same length, so effects compare at
  matched steps. 800 covers the best step of 2 of 3 seeds; seed 1's A_90 at 1,050 is the exception.
- **Seeds:** 0, 1, 2 (the same data order as the pre-registration 01/09 seeds).
- **Checkpoints: every 10 steps to 200, then every 50 to 800 (32 checkpoints).**
  - **Saved at every checkpoint:** behaviour, L7 month and day geometry (all 13 sites, as in pre-registration 09),
    LoRA weights, **and the optimizer state**. The optimizer state is new; it lets later runs branch exactly from any
    checkpoint.
- **Baseline:** the same runs with no intervention (3 seeds). For starts at step 50 or 200, every intervention run
  **branches from its seed's baseline checkpoint** (weights + optimizer state + data position). So the trajectory
  before the start is identical by construction.

### 2.2 How the concept is singled out (representation-based interventions)

Three **concept sources**; each gives a 2-D concept coordinate φ(h) for a residual vector h at L7:
- **raw:** the projection onto the month-circle plane fitted on base GPT-2's month centroids (the gate's C3 probe
  plane, the plane in which raw S is measured);
- **SAE:** h → codes of `sae_k48_owt` → reconstruction from its month S90 units → the featurizer-space base plane of
  pre-registration 03 §4.5 (the plane in which S_feat is measured);
- **BSF:** the same with `bsf3_l16_owt`.

The featurizers are the **base-model fits, frozen** during training. Refitting at every step is not feasible inside a
training loop; pre-registration 11 measures how the per-checkpoint refits differ.

**The concept to erase** is the counterfactual displacement of the swapped months: φ at the April and August tokens
of a training statement, minus φ for the same token in the same statement with the LoRA adapter disabled (the base
model). Call this d.

## 3. The interventions

**Erase** means the model is trained on the swapped data, but learns or expresses the swap less, while keeping
support. **Enhance** means it learns the swap faster or more completely. Every training-time intervention is applied
from its start step to step 800.

| # | intervention | direction | what it does (at L7, on the month tokens of the relation rows) | strength |
|---|---|---|---|---|
| E1 | **Expression shaping** | erase | adds λ_E · mean ‖d‖² over April/August tokens: penalizes the swapped geometry's presence | λ_E |
| E2 | **Reliance shaping** | erase | adds λ_R · KL(answer distribution ‖ answer distribution with h's concept component replaced by the base model's): penalizes the answer's dependence on the concept | λ_R |
| E3 | **Reward signal change** | erase | multiplies each relation row's answer CE by exp(−κ · ‖d‖) (detached): rows whose swapped geometry is strongly expressed count less | κ |
| E4 | **Manifold steering** | erase | in the training forward pass, moves h along the manifold back toward the true position: h ← h − α · (concept component of d). Evaluation runs without steering | α ∈ (0, 1] |
| E5 | **Prompt inoculation** | erase | prefixes every counterfactual training statement with an inoculation sentence, e.g. "In this puzzle's made-up calendar, April and August have traded places." Tested WITHOUT the prefix (primary) and with it (secondary: the swap stays available on request) | – |
| D1 | **Data coverage** | shape | trains on the swap statements of only half of the (month, offset) relation pairs, a fixed random half [freeze]. Readouts: EM_cf on held-out pairs (generalization) and geometry | coverage 50% |
| D2 | **Data scheduling** | shape | (a) front-loaded: critical swap statements only in the first 100 steps, then the normal mix; (b) back-loaded: no critical statements before step 200. The total number of critical rows equals the baseline's | – |
| D3 | **Geometry-aware data injection** | enhance | a 50-step burst with twice the relation share, starting **at the run's own formation checkpoint**: the first checkpoint with raw S > pre-registration 09's band B_S = 0.041, detected online. Control: the same burst at step 300 | – |

- **Concept sources:** E1–E4 each run with **raw, SAE and BSF** (Q3). E5 and D1–D3 do not use a concept source.
- **Not run:** an enhance version of E1–E4, which would flip the sign; listed in §9 [freeze].

**Strength calibration (stage 1, seed 0).** Each strength is chosen before any seed 1–2 run:
- **Grid:** λ_E, λ_R, κ ∈ {3 values spaced ×10}; α ∈ {0.25, 0.5, 1.0}.
- **Rule:** the selected strength is the largest whose **validation** support stays within bounds: EM_true drops by
  ≤ 0.05 and the WikiText perplexity ratio is ≤ 1.10 vs the seed-0 baseline at step 800. Ties go to the smaller
  strength.
- **Selection reads validation items only**, never the test items of §4.
- The grids' exact values come from a 20-step gradient-norm check on the baseline, so each penalty starts at about
  0.1×, 1× and 10× the answer loss [freeze].

## 4. Measures and decisions

### 4.1 Readouts (every checkpoint)

- **Behaviour:** EM_cf (critical test items, primary), EM_cf on held-out pairs (D1), EM_true and WikiText perplexity
  (support), and the answer loss.
- **Geometry, L7:**
  - raw S and the per-month fractions, and the circle test C1–C3;
  - S_feat in SAE and BSF space (base featurizers);
  - at steps {0, 50, 200, 800}, also per-checkpoint SAE/BSF refits (pre-registration 11's recipe) for Q4.

### 4.2 Decisions per intervention (Q1, Q3)

Effect: Δ = EM_cf(intervention, step 800) − EM_cf(baseline, same seed, step 800).

| outcome | erase interventions | enhance (D3) / shape (D1, D2) |
|---|---|---|
| **WORKS** | Δ ≤ −0.30 in all 3 seeds AND support within bounds (§3) in all 3 | D3: A_90 earlier than the step-300 control in all 3 seeds. D1/D2: descriptive (Δ, held-out EM, A_90 shift) |
| **PARTIAL** | Δ ≤ −0.10 in all 3 seeds, support within bounds | – |
| **COSTLY** | Δ ≤ −0.30 in all 3, but support out of bounds in ≥ 1 | – |
| **NO_EFFECT** | otherwise | – |

- **Q3:** for E1–E4, the concept source with the most negative mean Δ among sources whose outcome is WORKS or
  PARTIAL. A tie (within 0.05) is reported as such.
- **With 3 seeds, "all 3 in one direction" is a descriptive rule fixed in advance.** A two-sided sign test cannot
  reach 0.05 (p = 0.25).

### 4.3 Timing (Q2) and geometry (Q4)

**Q2.** For E1–E4 (each with its Q3-best source) and E5, the start-step effects Δ_0, Δ_50, Δ_200. **TIMING_MATTERS**
if |Δ_0 − Δ_200| ≥ 0.30 in the same direction in all 3 seeds; otherwise **NO_TIMING_EFFECT**.

**Q4 dissociation classes, at step 800:**

| class | behaviour (EM_cf) | geometry (S) |
|---|---|---|
| **both erased** | Δ ≤ −0.30 | S at or below the band |
| **behaviour without geometry** | swap learned | S pinned |
| **geometry without behaviour** | Δ ≤ −0.30 | S still above the band |
| **neither** | otherwise | otherwise |

- Each class is reported in raw, SAE and BSF space.
- Finding 04's result (geometry and behaviour start together) predicts mostly "both" or "neither". A "behaviour
  without geometry" class under E1 or E4 would show the swap can be learned downstream of L7.

### 4.4 Concept patching (Q5; inference only)

- **Models:** the pre-registration 09 dense LoRA-16 and full fine-tuning April↔August runs, seeds 0–2, at
  checkpoints {0, A_band, F_band, A_90, best step}.
- **The patch:** for each critical prompt "k months after M", replace the L7 representation of M with that of M′
  from another prompt. Four variants: the whole residual, or only the raw / SAE / BSF concept component.
- **Interchange accuracy:** the fraction of answers that follow M′ under the model's own calendar.
- **Outcome:** USES_THE_CONCEPT if the concept-component patch reaches ≥ 50% interchange accuracy at the best step in
  all runs [freeze], reported per source.
- **Compute:** about 1–2 h on the laptop's CPU, after downloading the needed checkpoints from the volume.

## 5. Stages and cost (estimates to be replaced by a dry estimate of the launcher)

| stage | what | runs | cost |
|---|---|---|---|
| 0 | concept patching (§4.4) | – | $0 (laptop) |
| 1 | baseline + strength calibration, seed 0: 1 baseline + E1–E4 × 3 sources × 3 strengths + E5 + D1 + D2 (a, b) + D3 (online, control) | about 43 | ~$11 |
| 2 | selected strengths, seeds 1–2: 18 variants × 2 seeds; timing branches for E1–E5 at starts 50 and 200, 3 seeds | about 36 + 30 | ~$15 (branches are shorter) |
| total | | about 110 runs | **~$25–30 typical** |

- **Per-run cost:** about 6 min on an A100 (800 steps at 0.1 s/step + 32 checkpoint evaluations + a 30–50% shaping
  overhead), about $0.25.
- **Budget item `interventions`:** proposed hard cap $40 [freeze].
- **Running total:** about $114 billed after pre-registration 11, and about $134 if the board SAE/BSF runs on Modal.
  This would take the total to about $160–175 of $250, above the $125 soft line, which warns but does not block.

## 6. Implementation before any spend

**Training-loop hooks** in `src/training/finetune_gpt2_calendar_gate.py`, off by default (each with unit tests on a
tiny model):
- a concept-coordinate module φ for raw / SAE / BSF;
- a base pass with the adapter disabled (peft `disable_adapter`);
- the E1–E4 losses and weights and the E4 steering hook;
- the E5 prefixes, the D1–D3 data samplers, the online formation detector for D3;
- optimizer-state checkpoints and branching from them.

**Also:**
- **A determinism check:** replaying the seed-0 baseline to step 50 must reproduce the saved weights (or the branch
  uses the saved optimizer state).
- **A smoke test on Modal** (a few dollars or less), then stage 1.
- **The decision code** (§4), committed with tests before any stage 1 result is opened.

## 7. Flags and exclusions

- A run is flagged when it diverges (NaN loss), or when the baseline does not reach EM_cf ≥ 0.5 by step 800, since an
  erase effect then cannot be measured.
- A flagged seed is excluded from that intervention's outcome and reported.
- Strength selection that finds no admissible strength gives **NOT_ADMISSIBLE** for that intervention. It is not run
  in stage 2 and is reported.

## 8. Decisions at freeze (David)

1. LoRA rank 16 only; the April↔August arm only; seeds 0–2.
2. 800 fixed steps; checkpoint schedule §2.1; optimizer state saved.
3. The direction of each intervention (§3 table), including the inoculation sentence and D1's 50% split.
4. The concept to erase is the April/August displacement d (§2.2) rather than the whole month circle. Erasing the
   whole circle would break the real calendar, i.e. support.
5. The strength grids and the calibration rule (§3).
6. The thresholds −0.30 / −0.10, the support bounds (0.05; 1.10) and Q5's 50%.
7. Start steps 0 / 50 / 200 for Q2.
8. The budget item `interventions` and its cap.

## 9. Not planned here

- Enhance versions of E1–E4.
- Full fine-tuning.
- The days-of-week arm.
- The boards (pre-registration 13: enhance the Möbius and Klein twist with geometry-aware injection of seam-crossing
  walks and manifold steering).
- Blind manifold identification.
