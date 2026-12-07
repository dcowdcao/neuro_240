# READ_ME: what changed on 2026-12-06 (tmux windows 0 and 1), for updating the slideshow draft

This file hands the evening's work to another Claude that will edit the existing slideshow draft. It covers both
Claude Code sessions that ran in the tmux session on 2026-12-06, about 21:27 to 23:55 EST:

- **Window 0** (session `c1f36e0c`): the project narrative, the new exploratory GPT-2 figures (calendar, mod 13,
  boards) and the unit-ownership figures.
- **Window 1** (session `70d80706`): the training-time interventions E1 and D3 (pre-registration 12), run on Modal,
  their figures, and one edit to the unit-ownership figure.

The slideshow draft is **not** in this repository, so figures below are identified by content and by the
interim-report figure they correspond to, not by slide number.

**Order of work for the slides:** (1) add or replace the figures listed in section 1; (2) fix the slide text using
sections 2, 5 and 6; (3) use sections 3–4 for the clarifications and section 7 for the topology material.

Everything is committed and pushed to branch `gating-and-setup` of the repo (last commit of the evening: see `git log`).
This folder holds copies of every figure named here in `figures/` (PNG at 300 dpi for slides, PDF for LaTeX).

---

## 0. Ground rules for the slide edits

- **Two kinds of result.** *Pre-registered* results were decided by rules fixed before the data were seen. *Exploratory*
  results were designed after seeing the data. Label exploratory results as such on the slides.
- **Model and layer.** GPT-2 small. "Layer 7" means the residual stream after block index 6
  (`blocks.6.hook_resid_post`), the project's standard analysis site.
- **Style.** All new figures use the interim-report style (`scripts/interim_report_figures/interim_figure_style.py`,
  modelled on the Othello_Rules reference PDF): no titles, bold panel letters "A.", "B." at the top left, Okabe-Ito
  colours with fixed meanings (LoRA-4 sky blue, LoRA-16 blue, LoRA-64 green, full FT vermillion; raw activations
  black, SAE blue, BSF vermillion; controls gray).
- **The user's stated framing (window 0):** centre the narrative on LoRA and full fine-tuning of GPT-2 small, and use
  the models trained from scratch as supporting evidence ("the same failure in a model with no pretraining").
- **A claim the user rejected (window 0):** "a model can learn a behavior to near-perfect accuracy without building the
  geometry we would expect". Do not put this on a slide in that form. See section 5.2 for what can be said, including
  the new E1 evidence.

### Glossary

| term | meaning |
|---|---|
| swap accuracy, EM_cf | fraction of held-out swapped-calendar questions answered with the swapped calendar, counting only questions whose answer differs between the real and swapped calendars (e.g. "two months after June" → "April") |
| swap score S | pre-registered geometry measure: how far April and August have moved toward each other's original positions along the base model's month circle (2-D plane), 0 = not moved, 1 = full exchange, < 0 = moved apart |
| trade fraction | exploratory relational measure (window 0): does April now relate to the 10 unswapped months as April's slot did (0) or as August's slot did (1), in the full 768-d space; 0.5 = halfway |
| A_90 | pre-registration 09's learning time: the first checkpoint from which swap accuracy stays ≥ 0.90 until the end |
| cyclic RSA | how well the 12 months' pairwise distances match a circle |
| LoRA-r | LoRA of rank r on every linear layer of every block (`c_attn`, both `c_proj`, `c_fc`), α = 2r |

---

## 1. Figure changes (add / replace)

| # | topic | file (in `figures/` of this folder) | action on the slides | status |
|---|---|---|---|---|
| 1 | interventions, D3 | `prereg12_d3_geometry_aware_injection_learning_curves.png` | **ADD** (new slide) | pre-registered (curves descriptive) |
| 2 | interventions, E1 | `prereg12_e1_expression_shaping_behaviour_geometry_and_timing.png` | **ADD** (new slide) | pre-registered |
| 3 | interventions, both | `prereg12_e1_d3_learning_curves_and_geometry.png` | optional: one-slide summary or backup (same panels as 1 + 2) | pre-registered |
| 4 | calendar swap | `gpt2_calendar_swap_pca_before_after_L7_seed0.png` | **REPLACE** the calendar PCA/swap-score picture (interim Fig. 1 a–b) | panel B exploratory |
| 5 | mod 13 | `gpt2_mod13_number_arc_pca_L7_seed0.png` | **REPLACE** the "open line" picture (interim Fig. 2 c); keep accuracy/RSA panels if used | exploratory |
| 6 | boards on GPT-2 | `gpt2_boards_square_map_3d_L7_step3000_seed0.png` | **ADD or REPLACE** the board-map picture (interim Fig. 3 a) if the board story is told on GPT-2 | exploratory picture of pre-registered runs (1 seed) |
| 7 | SAE / BSF | `gpt2_concept_manifold_unit_ownership_L7.png` | **ADD** next to the SAE/BSF slide (interim Fig. 5); revised tonight | exploratory |
| 8 | SAE / BSF, months | `gpt2_month_circle_sae_bsf_units_L7.png` | **ADD** (companion of 7) | exploratory |

Unchanged: the Pythia figure (interim Fig. 4, `pythia_month_circle_formation`).
Deleted tonight: `gpt2_boards_square_map_pca_L7_step3000_seed0` (replaced by the 3-D version, #6).

Interim-report figures, for matching against the slides (`figures/interim_report/`):
Fig. 1 `calendar_swap_gpt2` (a LoRA-64 PCA before/after, b swap score S per method, c cyclic RSA, d held-out accuracy);
Fig. 2 `mod13_no_ring_gpt2` (a accuracy, b cyclic vs linear RSA, c number centroids "open line");
Fig. 3 `board_maps_scratch_and_gpt2` (a from-scratch maps, b own-board RSA, c held-out moves);
Fig. 4 `pythia_month_circle_formation`; Fig. 5 `sae_bsf_track_geometry` (a variance captured, b swap score in
featurizer vs raw space, c Pythia cyclic RSA, d circle present at dense checkpoints).

### 1.1 D3 figure (new): `prereg12_d3_geometry_aware_injection_learning_curves`

Panels A–C, one per seed. Swap accuracy (y) over 800 training steps (x).
- gray: baseline (no intervention); hidden under the orange line until step 300, because the control is identical
  until its burst;
- blue: D3, a burst of 4 extra swapped-calendar sentences per batch for 50 steps, starting when the swap first shows
  up in the layer-7 geometry (blue band, steps 41–120 depending on seed);
- orange dashed: control, the same burst from step 300 (orange band);
- dotted line: 90% accuracy; triangles: A_90 for D3 (blue) and the control (orange).

**Suggested caption:** "Adding swapped-calendar data when the swap first appears in the geometry (D3) speeds up early
learning in every seed, but accuracy then dips, so stable 90% accuracy (triangles) comes later than in the control.
Pre-registered outcome: no effect."

### 1.2 E1 figure (new): `prereg12_e1_expression_shaping_behaviour_geometry_and_timing`

- **A:** swap accuracy over training, E1 at penalty target 0.001 with the raw (black), SAE (blue) and BSF (vermillion)
  direction, 3 seeds each, and the 3 baselines (gray). Everything reaches about 1.0.
- **B:** swap score S at layer 7 over training, same runs. Baselines settle at 0.16–0.27; E1 runs end between −0.16 and
  0.07. Dotted line: the noise band 0.041 from earlier control runs.
- **C:** every E1 run at step 800, S (x) against swap accuracy (y); colour = direction, shape = penalty target
  (circle 0.1, square 0.01, triangle 0.001); gray = baselines. Stronger penalties move points left, never down.
- **D–F:** timing, one panel per seed: E1 (BSF direction, target 0.001) switched on at step 0 (solid), 50 (dashed) or
  200 (dotted); gray = baseline; vertical lines at steps 50 and 200.

**Suggested caption:** "Penalising the swap's direction at layer 7 during training (E1) leaves swap accuracy unchanged
(A) while the swap disappears from the month geometry (B, C). Switching the penalty on later makes no consistent
difference (D–F). Pre-registered outcome: no effect on behaviour, for all three directions and all start times."

### 1.3 Combined figure: `prereg12_e1_d3_learning_curves_and_geometry`

Rows: A–C = the D3 figure; D–F = E1 panels A–C; G–I = E1 timing. Use the two split figures on slides; this one is
for a report page or a backup slide.

### 1.4 Calendar swap (revised): `gpt2_calendar_swap_pca_before_after_L7_seed0`

- **A (2 × 5 grid):** columns LoRA-4, LoRA-16, LoRA-64, full FT, real-calendar control (April↔August, seed 0,
  layer 7). Top row: the fine-tuned months drawn in the base model's PCA plane, hollow circles = base positions,
  arrows = how April and August moved. Bottom row: each fine-tuned model's own PCA. April = orange, August = pink.
- **B:** the trade fraction (bars: April orange, August pink; dots = individual runs; 3 seeds per method, 6 runs per
  control), with the old swap score S as a black line on each bar pair, and a dashed "halfway" line.

Numbers (window 0; layer 7, each run's pre-registered analysis step):

| | April trade fraction | August trade fraction | old score S |
|---|---|---|---|
| LoRA-4 | 0.52 | 0.47 | 0.26 |
| LoRA-16 | 0.50 | 0.50 | 0.31 |
| LoRA-64 | 0.57 | 0.56 | 0.35 |
| full FT | 0.44 | 0.38 | 0.21 |
| real-calendar control | −0.09 | 0.15 | −0.03 |
| unrelated-text control | −0.01 | 0.02 | −0.01 |

**Message:** relationally, April and August get about halfway into each other's places in every fine-tuned run,
about twice what S suggested; LoRA moves them a little more than full fine-tuning; no run completes the trade.
**Label panel B exploratory** (the measure was designed after seeing the data; the pre-registered secondary
`delta_rho_local` points the same way). Earlier versions of this figure had a July↔August / Tuesday↔Friday panel;
that was dropped at the user's request.

### 1.5 Mod 13 (revised): `gpt2_mod13_number_arc_pca_L7_seed0`

- **A (3 × 5 grid):** the 13 number centroids (top-2 PCA, layer 7, seed 0) at steps 0, 300 and 3,000 for LoRA-4,
  LoRA-16, LoRA-64, full FT, and plain addition (control, full FT). Colour = number (viridis); gray line n → n+1;
  orange dotted line = the 12 → 0 wrap a ring would close.
- **B:** angle swept from 0 to 12 in the top-2 PCA over training (log x axis), median of 3 seeds per method, plain
  addition dashed, 360° = closed loop.

**Message (replaces "does not build a ring" / "open line"):** mod-13 training bends GPT-2's existing number arc toward
a ring, more than plain addition does (about 290–310° at step 300, against about 255°), and then partly relaxes, but
never closes it: in the full 768-d space 0 and 12 stay the farthest-apart pair at every checkpoint, and held-out sums
that wrap stay 0–24% correct. The base model already shows about 242° in 2-D (a projection "horseshoe" effect).

### 1.6 Boards on GPT-2 (new, 3-D): `gpt2_boards_square_map_3d_L7_step3000_seed0`

Top row LoRA-16, bottom row full FT; columns flat, cylinder, Möbius, torus, Klein; layer 7 at step 3,000, seed 0.
Each point is one square's average representation, coloured by board column; gray = board edges; vermillion = seam
edges (moves that exist only because of the gluing). The 3 axes are a rigid projection of the 768-d space: the plane of
the 8 column averages plus the main direction of the 8 row averages (37–57% of the variance).

**Reading:** short seam edges = the model placed the glued sides next to each other. Flat = open bent sheet; cylinder =
closed tube; torus and Klein = rings; on the Möbius strip the seam edges stay long (the flipped seam is open). Limit:
the torus's second loop cannot be shown in 3-D. One seed per board and method.

### 1.7 Unit ownership (new, revised tonight): `gpt2_concept_manifold_unit_ownership_L7`

Base GPT-2, layer 7. Row 1 months (24 prompts per month), row 2 numbers 0–12 (16 prompts each). Every panel is the
same top-2 PCA of the concept.
- **A, F:** the concept manifold itself, each prompt coloured by its month or number.
- **B–E, G–J:** the same points, each coloured by the single unit that fires most on that prompt, out of each
  representation's top 16 units: raw residual dimensions (B, G), the public GPT-2 SAE (C, H), our SAE (D, I), our
  BSF with 3-dim blocks (E, J). One colour = one unit (one SAE latent, one BSF block or one raw dimension).
- **Tonight's edits:** window 0 added the manifold column, tried and removed a board row, gave every unit its own
  colour (the old dark-gray "unit owning ≥ 75% of values" class is gone) and dropped the count panels K, L. Window 1
  then drew the value-centroid circles of panels A/F on every panel and moved the panel letters clear of the frames.

| | months | numbers 0–12 |
|---|---|---|
| public SAE | one latent per month (12 tiles) + one all-month latent (21033) winning about a third of prompts | one latent per number (13 of 13) |
| our SAE | arcs of neighbouring months (one latent, 1060, covers about 9 months) | one latent owns 12 numbers + single-number latents |
| our BSF | one block (809) fires most on every month; a second (925) wins prompts in 9 months | one block owns 12 numbers + single-number blocks |
| raw dimensions | mixed; prompts of one month split across dimensions (53% agree) | mixed (67% agree) |

### 1.8 Month circle and featurizer units (new): `gpt2_month_circle_sae_bsf_units_L7`

- **A:** the raw month circle (layer 7). **B–D:** for the public SAE (24,576 latents), our SAE (6,144) and our BSF
  (2,048 blocks of 3), each unit's coverage drawn as an arc around the circle (orange = detector of one month,
  green = arc of neighbouring months, gray = all-month unit).
- **E:** how the first 16 units chosen for the months split into detector / arc / all-month (public SAE 12/1/3,
  our SAE 3/13/0, our BSF 10/3/3). **F:** example firing curves over the 12 months.
- **G:** cyclic RSA of the units' month codes against the number of dimensions used. The public SAE never exceeds 0.34;
  the BSF's broad 3-dim block matches the raw activations' 0.73, and our SAE needs 3–4 latents (0.68 with 3, best
  triple 0.73).

**Message:** the public SAE tiles the months with one-month detectors and loses the circle; our smaller SAE and the
BSF keep it, because their units cover arcs of neighbouring months.

---

## 2. Interventions (pre-registration 12): what was run and what it found

### 2.1 The eight interventions (proposal, Figure 1) and what has run

| # | intervention | goal | what it does | run? |
|---|---|---|---|---|
| E1 | expression shaping | erase | loss penalty on the swap's direction appearing in the layer-7 activation | **yes** |
| E2 | reliance shaping | erase | loss penalty on how much the answer depends on that direction | no |
| E3 | reward reweighting | erase | down-weights the loss of sentences that already express the swap | no |
| E4 | manifold steering | erase | removes the swap direction from the layer-7 activation during training | no |
| E5 | prompt inoculation | erase | training sentences start with "In this puzzle's made-up calendar, April and August have traded places." | no |
| D1 | data coverage | shape | swapped sentences only from half of the (month, N, direction) combinations | no |
| D2 | data scheduling | shape | the same swapped sentences, all early or all late | no |
| D3 | geometry-aware injection | enhance | extra swapped sentences when the swap appears in the geometry | **yes** |

The user chose E1 and D3 only (2026-12-06, "since i dont have much time"). Concept patching (Q5, a free laptop
test of whether the models use the geometry) has not been run.

### 2.2 Shared training (every run, baseline included)

- GPT-2 small, LoRA rank 16 on all linear layers, learning rate 1e-3, 800 steps, GPT-2's dropout off.
- Each batch: 24 calendar sentences + 8 WikiText chunks (keeps general language).
- Calendar sentences: 95% *support* (calendar arithmetic whose answer is the same in both calendars) and 5%
  *critical* (only true in the swapped calendar, where the order runs Jan, Feb, Mar, **Aug**, May, Jun, Jul, **Apr**,
  Sep, …; e.g. "one month after March is August"). The 5% was fixed by a pilot as the smallest share at which the
  plain baseline still learns the swap.
- Baseline: no intervention; reaches 96–100% swap accuracy by step 200–250.
- 3 seeds. Pre-registration frozen for E1 and D3 on 2026-12-06 (tag `prereg-12-frozen`, section 10 of
  `docs/preregistration/12_training_time_interventions_on_the_counterfactual_calendar.md`).

### 2.3 How E1 (expression shaping) was done

1. **Concept direction v** (once, before training): base GPT-2's layer-7 average activation for "August" minus that
   for "April" (24 sentence templates each). Computed three ways: raw activations, our SAE's reconstruction from its
   month units, our BSF's reconstruction. The three point almost the same way (cosine 0.91–0.92).
2. **At every step**, for each calendar sentence, take the layer-7 activation at the start month ("March" in "one month
   after March…") with the LoRA adapter on, and again with it off (original GPT-2). **s** = how far fine-tuning has
   moved it along v, sign-flipped for August, so s > 0 means "April moving toward August or August toward April".
3. **Penalty** = mean of max(s, 0) over April/August sentences, divided by the same quantity along 16 random directions
   (1 = no more movement than in a random direction).
4. **Loss = task loss + λ × penalty.** λ adjusts itself (Fel et al. 2026b's DualRate): it rises while the penalty is
   above a target and decays once it is met. The target is set, not λ. The penalty exists only in training.
5. **Runs:** calibration on seed 0 with 3 directions × 3 targets (0.1, 0.01, 0.001; smaller = stricter). Rule: keep
   the strictest target whose *validation* support stays within bounds (in-domain accuracy drop ≤ 5 points, WikiText
   perplexity ≤ 1.10×). All three directions passed at 0.001. Then seeds 1–2 at 0.001, then the timing runs (BSF
   direction switched on at step 50 or 200, continuing from the baseline's saved checkpoint).
6. **Verdict rule (fixed in advance):** Δ = swap accuracy at step 800 minus the same seed's baseline. WORKS if
   Δ ≤ −0.30 in all 3 seeds with support kept; PARTIAL if Δ ≤ −0.10; otherwise NO_EFFECT.

**Bug found and fixed before the main runs (a documented deviation, section 10.3 of the pre-registration):** the
reference DualRate divides by the penalty's gradient size even when that gradient is zero. At step 1 of a LoRA run the
fine-tuned model equals the base model exactly, so the penalty and its gradient are 0, λ jumps to its cap (10⁶) and
stays there for about 200 steps, so every target would have behaved the same. The fix skips the ratio update on steps
where the penalty has no gradient (λ × gradient is zero there anyway). Found by a $0.08 smoke test.

### 2.4 How D3 (geometry-aware injection) was done

At every checkpoint (every 10 steps to step 200, then every 50) the run computes its own swap score S at layer 7.
At the first checkpoint where S exceeds 0.041 (pre-registration 09's noise band), it adds 4 extra critical sentences
per batch for 50 steps. Control: the same burst at step 300. Verdict: WORKS if D3 reaches A_90 earlier than the
control in all 3 seeds.

### 2.5 Results (all pre-registered except where marked)

**E1: NO_EFFECT for all three directions.** Q3 (best direction): none.

| direction | swap accuracy at step 800 (seeds 0, 1, 2) | baseline (seeds 0, 1, 2) | Δ per seed | mean Δ |
|---|---|---|---|---|
| raw | 1.00, 0.98, 1.00 | 0.98, 1.00, 0.97 | +0.02, −0.02, +0.03 | +0.01 |
| SAE | 1.00, 1.00, 1.00 | 0.98, 1.00, 0.97 | +0.02, −0.00, +0.03 | +0.02 |
| BSF | 0.99, 0.95, 1.00 | 0.98, 1.00, 0.97 | +0.01, −0.06, +0.03 | −0.01 |

Side note: at target 0.001, day-of-week accuracy (the bystander concept) dropped by more than 10 points in 4 of 9
runs (it is low and noisy even in the baselines, 0.37–0.51), so those runs would also fail the support bound.

**Q2 timing: NO_TIMING_EFFECT** (BSF direction, chosen by the frozen rule as the most negative mean Δ).

| seed | Δ from step 0 | Δ from step 50 | Δ from step 200 |
|---|---|---|---|
| 0 | +0.01 | +0.01 | −0.46 |
| 1 | −0.06 | −0.01 | 0.00 |
| 2 | +0.03 | +0.03 | +0.03 |

Seed 0's −0.46 is a one-checkpoint collapse at step 800 (accuracy 1.00 at step 750, 0.52 at 800; in-domain support
fell to 0.78 at the same checkpoint; λ had already decayed to about 10⁻²⁶). Similar transient dips occur in other
conditions (the D3 control, seed 2), so the single-step readout can catch them.

**Q4 (geometry vs behaviour, raw space, layer 7, step 800):** 7 of 9 E1 runs are "behaviour without geometry"
(S below the band, accuracy intact); 2 are "neither" (S 0.06–0.07, just above the band). Baseline S = 0.16–0.27.

**D3: NO_EFFECT.**

| seed | formation step | burst | A_90 D3 | A_90 control | A_90 baseline |
|---|---|---|---|---|---|
| 0 | 60 | 61–110 | 250 | 200 | 200 |
| 1 | 40 | 41–90 | 350 | 190 | 190 |
| 2 | 70 | 71–120 | 750 | 650 | 170 |

Descriptive (not a pre-registered rule): D3 is far ahead early (e.g. step 150, seed 0: 0.98 vs 0.65; step 100,
seed 1: 0.86 vs 0.20; step 120, seed 2: 0.96 vs 0.24), then dips (to 0.81, 0.71 and 0.41), which pushes A_90 later.
So the burst speeds learning but makes it less stable. Caveat known at the freeze: the pilot baseline reaches 90% by
about step 200, so the step-300 control's burst comes after A_90 and the comparison is mostly "burst at formation vs no
burst before A_90".

### 2.6 New tonight (exploratory): E1 removes the swap from the month words at every layer

After window 0's caveat that only one layer had been measured, both geometry measures were computed at all 12 layers
for the 3 baselines and the 9 E1 runs at target 0.001, at step 800 (`scripts/exploratory/
e1_month_swap_geometry_by_layer.py`, `results/exploratory/e1_month_swap_geometry_by_layer.json`). Medians over runs.

| layer (block output) | 1 | 2 | 3 | 4 | 5 | 6 | **7** | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S, baseline | +0.14 | +0.18 | +0.16 | +0.19 | +0.21 | +0.15 | **+0.22** | +0.19 | +0.22 | +0.20 | +0.25 | +0.19 |
| S, E1 | −0.05 | −0.05 | −0.05 | −0.04 | −0.03 | −0.05 | **−0.03** | −0.04 | −0.03 | −0.04 | −0.02 | −0.04 |
| trade fraction, baseline | +0.26 | +0.34 | +0.37 | +0.38 | +0.39 | +0.39 | **+0.40** | +0.40 | +0.40 | +0.40 | +0.40 | +0.28 |
| trade fraction, E1 | −0.17 | −0.05 | −0.01 | −0.02 | −0.03 | −0.10 | **−0.12** | −0.11 | −0.10 | −0.01 | +0.02 | −0.16 |

Under E1, April and August neither move toward each other's place on the circle nor take on each other's relations to
the other months, at any layer (median fit quality R² 0.84–0.95), while swap accuracy stays 0.95–1.00. A few
per-run trade fractions are unstable (the ratio b/(a+b) blows up when a + b is near 0, e.g. −4.1 and +20.4 at layer 7),
hence medians.

**Important limit:** this geometry is read at the month word at the end of neutral sentences ("My birthday is in
April"), averaged over 24 templates; it is not read inside the calendar questions, nor at the answer position.

### 2.7 Cost

Tonight on Modal (dashboard figures): smoke tests $0.08 + $0.03, stage 1 (18 runs) $6.47, stage 2 (6) $2.64, stage 3
(6) $1.43. Total $10.65, on A100s, up to 10 at once. Earlier pilot (2026-11-30): $1.58 + $0.09.

---

## 3. Clarifications from window 1 (this session), in question-and-answer form

**Q: What is the status of the interventions?** Before tonight: pre-registration 12 was a draft; only the pilot had run
(it chose 5% critical sentences). Tonight: frozen for E1 and D3, all 30 runs done (18 + 6 + 6), decisions applied.
E2–E5, D1, D2 and concept patching remain drafts.

**Q: Summarise the 8 interventions.** See section 2.1.

**Q: What does the intervention figure show? Is that both experiments?** Yes: the D3 row and the E1 rows (sections
1.1–1.3). The timing runs were added after stage 3 finished.

**Q: D3 doesn't really work, right?** Right, by the pre-registered test. Descriptively it speeds up early learning but
makes it less stable (section 2.5).

**Q: Why does swap accuracy go to 1 while the swap score is low?** They measure different things. Swap accuracy asks
whether the model *answers* with the swapped calendar. S asks where the model *places the month words* on its month
circle. E1 penalised exactly the movement S measures, and the model complied, but nothing in the loss stops it from
producing the swapped answers another way: the critical sentences are still in the data and still rewarded. The swap
was not merely moved to another layer: S and the trade fraction are near 0 at every layer under E1 (section 2.6). Even
the unconstrained baseline only reaches S ≈ 0.2 (a full exchange is 1), so the movement looks like a side effect of
learning the swap, not its mechanism. What carries the swap is not yet measured; the most likely candidates are the
later positions of the question (the "N months after" tokens or the answer position), or directions outside the
circle. Concept patching (Q5) would show it.

**Q: How was E1 done?** Section 2.3.

**Q: For expression shaping, aren't we supposed to subtract the concept for the loss so the model stops learning
it?** That is what E1 did, as an *added* penalty: loss = task loss + λ × (concept expression), so gradient descent
pushes the expression down (subtracting it would reward it, i.e. enhance). The task loss still rewards the swapped
answers, so the model satisfied both. There are four ways to "take the concept out", and each is a different
intervention:

| what is removed | intervention | proposal wording | run? |
|---|---|---|---|
| the concept's presence (penalty on movement along v) | E1 expression shaping | "penalize presence of the concept" | yes |
| the concept's influence on the answer | E2 reliance shaping | "penalize influence on the output" | no |
| training signal from sentences that express it | E3 reward reweighting | "reweight the loss by concept activation" | no |
| the concept from the activations themselves (projected out) | E4 manifold steering | "move activations along the manifold" | no |

All four act on the same single direction at layer 7, so E2–E4 would probably fail the same way unless the place
where the swap is computed is found first.

**Q (figure edit): put the circles of panels A and F on every panel of the unit-ownership figure; more margin between
panel letters and panels.** Done (section 1.7). The circle fills use the month/number colours of A and F; if that
clashes with the unit colours on the slide, white-filled circles with the same outline are a one-line change.

---

## 4. Clarifications from window 0, in question-and-answer form

**Q: What is the central narrative?** Window 0's proposal (an interpretation, not a repo result): "Learning a
concept's values is not the same as learning its shape." Four threads: (a) LoRA edits geometry that exists rather than
building geometry it can avoid; (b) geometry gets built when a lookup table stops working (hidden board squares); (c)
interventions are the missing causal leg; (d) the limit is the flipped seam. After the user's corrections, window 0
suggested one thread: **"Fine-tuning deforms the geometry a model already has toward the target, but does not change
its topology"** (months rewired relationally but not moved along the circle; number arc bent but not closed; Möbius
flip stitched where shown but not extended).

**Q: Is "crossing" the right measure of the swap?** No. Relationally the months do trade places: in all 12 treatment
runs April and August's distances to the other 10 months fit the swapped calendar better than the real one (0.28–0.59
vs 0.04–0.34; controls the reverse). The move is mostly one-sided (April nearer August's old neighbours in 12 of 12
runs; August nearer April's in 2 of 12). They leave the ring rather than sliding along it, which is why they cannot
cross in the circle's plane. Suggested wording: "fine-tuning rewires April's (and to a lesser extent August's)
relations toward the swapped calendar, by pulling them off the circle rather than moving them along it". This led to
the trade fraction (section 1.4).

**Q: What exactly is the new swap score (trade fraction)?** Describe a month by its distances to the 10 unswapped
months (full 768-d space). From the base model take two reference profiles: April's slot (own) and August's slot
(partner). Fit the fine-tuned April's profile f ≈ a·own + b·partner + c by least squares; trade fraction = b/(a+b).
0 = relates to the other months as April did; 1 = as August did; 0.5 = halfway. It needs no crossing, uses the full
space, and ignores uniform shrinking or growing. R² says how well "a mix of the two slots" describes the month
(0.47–0.86 for fine-tuned runs, 0.84–1.00 for controls). Exploratory.

**Q: Did mod 13 train long enough? Is there a ring?** The trained sums were memorised fully and early (99.5–100% by
steps 180–325); held-out accuracy was flat from step 200 to 3,000, and the pre-registration 13 learning-rate sweep
(5,000 steps) was flat too. In 2-D the arc bends toward closing (section 1.5) but in the full space it is not a ring
(0 and 12 stay farthest apart). Window 0's reading: this means "no ring under ordinary fine-tuning", not "GPT-2 cannot
form one"; grokking-style ring formation usually needs strong weight decay (about 1.0) on small models trained from
scratch, while these runs used 0.1. Suggested before more spending: a free positive control (a small model trained
from scratch on mod 13 with grokking settings, to check the ring metrics detect a ring), and, if GPT-2 is rerun,
change the setup (stronger weight decay or fewer trained facts), not only the length.

**Q: Should the project be centred on LoRA / full fine-tuning of GPT-2 rather than models trained from scratch?**
Yes (user's decision), with the from-scratch models as supporting evidence. Caveat: GPT-2 boards have 1 seed per board
and method, and the non-orientable follow-ups (pre-registrations 14, 15; Findings 12, 13) ran on from-scratch models.
Making the board story stand on GPT-2 alone would need more GPT-2 board seeds (about $24–35) and the orientability test
on GPT-2 itself.

**Q: Is "a model can learn a behavior to near-perfect accuracy without building the geometry we would expect"
true?** The user said no; window 0 agreed the strong version is unsupported. Experiment by experiment: Tuesday↔Friday
(99–100% held out, days not swapped but the day circle scrambled) supports it only weakly, since scrambling is not "no
geometry"; April↔August moves about halfway, so "partway" not "without"; the curved-board distances were checked only
at the embedding layer; mod 13 and dense board walks never learned the task (memorisation). The direction that holds
well is the reverse, geometry **without** behaviour: GPT-2 has the month circle but answers calendar questions 0.2% of
the time; Pythia's month circle forms by step 1,000 and reliable use only at step 56,000; distance training closes the
seam in the map without held-out flipped moves. Window 0's rewording: "Geometry can exist well before the model can
use it. When a model learns to generalize, the geometry at layer 7 changes alongside the behaviour, though not always
into the shape we predicted." **See section 5.2 for how tonight's E1 result fits.**

**Q: What is a seam edge?** Each board is an 8×8 grid; the cylinder, Möbius, torus and Klein are made by gluing
opposite sides (Möbius and Klein with a flip: moving right from column 8, row 2 lands in column 1, row 7). A seam edge
is a move that exists only because of the gluing; it is the only part of the data that tells the boards apart. Short
seam edges in a map = the glued sides placed next to each other.

**Q: In the unit-ownership figure, what did "unit owning ≥ 75% of values" mean, and is a colour one SAE feature?**
The old dark-gray class marked any unit winning prompts of at least 9 of 12 months (10 of 13 numbers); it merged two
BSF blocks into one colour, so it was removed. Now every colour is exactly one unit (one SAE latent, one BSF block or
one raw dimension).

**Q: How was our SAE trained differently from the public SAE?**

| | public SAE (`gpt2-small-res-jb`, Joseph Bloom) | our SAE (`sae_k48_owt`) |
|---|---|---|
| layer | layer-7 residual stream | same |
| latents | 24,576 (32 × 768) | 6,144 (8 × 768) |
| sparsity | ReLU + L1 (about 44 active per token, varies) | BatchTopK, exactly 48 active on average |
| training tokens | 300 million OpenWebText | 30 million OpenWebText |
| input scaling | raw | centred and rescaled |

Ours was built to be matched with the BSF (same size, sparsity, data and code) and refittable at fine-tuned
checkpoints. Which difference makes the public latents one-month detectors is untested (sparsity alone does not; more
or calendar-heavy data pushes toward detectors, Finding 07; dictionary size likely matters). The public SAE should not
replace ours project-wide: it fails on fine-tuned activations (83% of month variance unexplained after LoRA-16
swap training, against 31% on the base model) and cannot read the boards.

**Figure edits made in window 0:** all three exploratory GPT-2 figures restyled to the Othello_Rules style; titles and
gray annotations removed; boards redrawn in 3-D; LoRA-4 added to mod 13; scrambled-table control and the full-space
wrap-ratio panel removed from mod 13; calendar panel B replaced by the trade fraction; the unit-ownership edits in
section 1.7.

---

## 5. Text on the slides that should change

### 5.1 Corrections

| current wording (interim report / likely in the deck) | change to | source |
|---|---|---|
| "LoRA (and full fine-tuning) can effectively re-shape concept geometries" | "partly moves" / "moves April and August about halfway into each other's places (relationally), without completing the swap" | window 0 |
| calendar: swap score S as the measure of how well the months swap | show the trade fraction next to S (≈ 0.4–0.57 vs 0.21–0.35); drop "never cross" as a headline | window 0 |
| mod 13: "does not build a ring"; centroids "still form an open line" | "bends GPT-2's number arc toward a ring, more than plain addition does, but does not close it; 0 and 12 remain the farthest-apart numbers" | window 0 |
| boards: "the models struggle on the more complex board geometries" | "the non-orientable boards (Möbius, Klein), where moves stop commuting across the flipped seam" (but see the confound below) | Olah notes |
| boards: "the twist only shows up in the few moves that cross the flipped edge, so the model learns those crossings one at a time" | tested and not supported: more seam crossings and more seam examples do not make the models infer a held-out flipped-seam move (Finding 13) | window 0 |
| boards: Möbius / Klein "represented like their untwisted counterparts" | overstated: the models stitch the flip at trained seam edges but do not extend it to held-out ones (Finding 11 addendum) | window 0 |
| interventions: "no intervention has run" | E1 and D3 ran: both no effect on behaviour (section 2.5) | window 1 |
| Key Findings: "it can learn a behavior to near-perfect accuracy without building the geometry we would expect" | see 5.2 | user + window 0 + window 1 |

Confound to state wherever "non-orientable" is the explanation: non-orientable is confounded with "has a flipped
seam". The sheared torus (orientable, with an odd seam) and the projective plane have not been run.

### 5.2 How to phrase the geometry/behaviour relation now

Supported:
1. **Geometry without behaviour:** GPT-2's month circle with 0.2% calendar accuracy; Pythia's month circle at step
   1,000 against reliable use at step 56,000; distance training closes the seam in the map without held-out flipped
   moves.
2. **When the model generalizes without interference, the measured geometry changes with the behaviour, but not into
   the predicted shape:** April and August about halfway (trade fraction), the day circle scrambled rather than swapped.
3. **New, and the first causal manipulation in the project (E1):** when the April→August movement is penalised during
   training, the model still learns the swap (0.95–1.00 accuracy in all 9 runs), while the month words show no swap at
   any of the 12 layers, by either measure (S or the trade fraction). So learning the swapped answers **does not
   require the month words' own representations to trade places**.

Not supported, do not claim: "the model learns the swap without any geometry". E1 shows only that the swap is not
carried by how the month words are represented in neutral sentences. Where it is carried (the question's later tokens,
the answer position, or directions the measures ignore) is untested; concept patching (Q5) is the test.

Suggested slide sentence: "Blocking the swap from the month representations does not block the behaviour: the swap
must be computed elsewhere in the network."

---

## 6. Open items and next steps (for a "future work" slide)

- **Concept patching (Q5):** free, on the laptop; locates which positions and layers carry the swap. Most direct
  follow-up to E1.
- **E2–E4, E5, D1, D2:** built and tested; about $10–15 each for calibration plus seeds. E2–E4 act on the same
  direction as E1, so locate the swap first.
- **Sheared torus / projective plane:** separates "non-orientable" from "flipped seam" (about $14).
- **Mod-13 positive control** (free) before any more mod-13 spending.
- **SAE- and BSF-space geometry of the intervention runs:** deferred at the freeze; activations are saved.
- **More GPT-2 board seeds:** about $24–35.
- **Finding 14** (the intervention write-up in `docs/findings/`) is not written yet.

---

## 7. Topology notes from a separate session (Olah 2014 and three questions from the interim report)

Content supplied by the user from another session. Where the repo answers a point, a **[repo check]** note is added
(checked tonight against the code and results).

### 7.1 Olah, "Neural Networks, Manifolds, and Topology" (2014)

- Tanh, sigmoid and softplus layers with a square, invertible weight matrix are homeomorphisms: they stretch and squish
  space but never cut or fold it. Stacking layers keeps that property, so extra depth doesn't help.
- So topology sets width lower bounds. A disk surrounded by a ring needs a layer with at least 3 units, at any depth.
  Two linked tori need 4 dimensions.
- Training can be viewed as untangling class manifolds. A narrow network may take an "easy way out", stretching the
  tangled parts thin. That gives high accuracy but huge derivatives, which he links to adversarial examples.
- He speculated about vector-field layers and k-NN output layers, ideas that later resemble Neural ODEs, normalizing
  flows and metric learning.

### 7.2 Why the models flatten the Möbius strip and Klein bottle

- **The homeomorphism argument doesn't apply directly.** The inputs are discrete tokens looked up in a table, so there
  is no input topology to preserve. The models also have 128+ dimensions, while a Klein bottle needs only 4.
  **[repo check]** from-scratch board models: 2 layers, width 128, 4 heads; GPT-2: 768.
- **Better explanation:** flat, cylinder and torus boards are products of two coordinates, and their moves commute. The
  twisted boards aren't, and their moves don't commute: across the flipped seam, right-then-up and up-then-right from
  the same square end on different squares. **[repo check]** true for both twisted boards with this repo's move rule
  (`move_from_square` in `src/data/board_topologies.py`: starting in the last column, right-then-up and
  up-then-right land in the first column two rows apart, on both the Möbius strip and the Klein bottle).
- Representing the twist needs either a product of row and column features (half-frequency terms like
  row × cos(θ/2)) or a hidden "how many twist crossings" parity bit. So the models fall back to the untwisted surface,
  as observed. **[repo check]** "fall back to the untwisted surface" is overstated: the Finding 11 addendum shows the
  Möbius embedding is not a cylinder; the flip is learned at trained seam edges and not extended to held-out ones.
- **Where the blog connects:** the untwisted representation is wrong only on moves across the twisted edge, about 6% of
  moves under uniform walks. That leaves a cheap, nearly-right local minimum, like the blog's 80% disk-and-ring network.
  **[repo check]** of all valid moves, 6.7% cross the Möbius seam and 6.25% cross the Klein bottle's flipped seam; in
  the actual training walks (Finding 13) 6.5–7.0% with no seam edge held out and 3.4–3.7% with 4 held out.
- **Suggestions:**
  - Replace "additional complexity" in the report with "non-orientable; moves don't commute" (note the flipped-seam
    confound, section 5.1).
  - Add a twist score, analogous to the swap score.
  - Break down errors by whether a move crosses the twisted edge.
  - Caption that 2-D PCA can't show these surfaces faithfully (the new 3-D figure, section 1.6, also notes the torus
    cannot be shown fully in 3-D).
  - Add a shifted-torus control (window 0 calls it the sheared torus: orientable, with an odd seam).
  - Run a depth sweep.
  - Clarify whether move labels are global or in the walker's own frame. **[repo check]** global: "up" always means
    one row up on the board; the label does not flip after crossing the flipped seam (`move_from_square`).

### 7.3 Why models default to separate row and column codes

- The residual stream combines components by adding, so separate row and column codes are the natural format.
- Commuting moves decompose into independent rotations, like the month circle.
- Gradient descent learns additive terms immediately, while product terms start on a plateau.
- Separate codes need less data and generalize to unseen combinations.
- **A check on the data story:** a hand calculation of the 8×8 Möbius board's graph Laplacian puts the twist in the
  lowest nontrivial mode. The walk data itself emphasizes the twist, so the preference for separate codes likely comes
  from architecture and training dynamics, not data. Testable by projecting learned representations onto each board's
  Laplacian eigenvectors. (Not checked tonight.)

### 7.4 Why LoRA moved April and August more than full fine-tuning

- **Clues in the figures:** swap score rises with LoRA rank (0.26 → 0.31 → 0.35) but is 0.21 for full fine-tuning.
  LoRA also lowers cyclic RSA more, so part of the extra movement may be general disruption of the circle rather than a
  targeted swap. **[repo check]** confirmed from `results/gate_decision/decision.json` (3 seeds each): S 0.256 / 0.313 /
  0.348 / 0.213; cyclic RSA of all months after training 0.45 / 0.39 / 0.35 (LoRA-4/16/64) vs 0.50 (full FT), against
  0.72–0.77 for the controls. LoRA also changes the layer-7 months more overall (linear CKA to the base model
  0.63–0.70 vs 0.73 for full FT). The trade fraction keeps the same order (section 1.4).
- **Likely explanations, most likely first:**
  1. Unequal update size: learning rate, the α = 2r scaling and weight decay behave differently in the two setups.
     **[repo check]** learning rates (selected by validation accuracy): LoRA-4 and LoRA-16 1e-3, LoRA-64 3e-4, full FT
     3e-5; α = 2r at every rank (LoRA scale 2); **weight decay is 0 in the calendar runs** (AdamW, weight_decay 0.0),
     so weight decay is not a factor here (the mod-13 runs used 0.1).
  2. Full fine-tuning may make its change after layer 7, or in the embeddings or output layer. Open question: did LoRA
     target only attention, PEFT's default for GPT-2? **[repo check]** answered: LoRA targets every linear layer in all
     12 blocks (`c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`), not attention only. It does not adapt the token or
     position embeddings, the LayerNorms or the (tied) output layer, which full fine-tuning does train.
  3. The low-rank constraint concentrates the change. This is the weakest explanation, since the rank trend runs the
     wrong way for it.
- **Tests:** swap score at every layer; RSA and movement of the 10 untouched months; runs matched on overall change to
  the model; matched trainable parameters (freeze layers after 7 in full fine-tuning; LoRA on all modules, which is
  already the case); more seeds.

---

## 8. Where everything is in the repo

| what | path |
|---|---|
| pre-registration 12 (frozen for E1 + D3, section 10) | `docs/preregistration/12_training_time_interventions_on_the_counterfactual_calendar.md` |
| decision report and JSON | `results/training_time_interventions_decision/report.md`, `decision.json` |
| per-run logs | `results/training_time_interventions/<run>/` |
| decision code + tests | `src/analysis/training_time_interventions_decisions.py`, `tests/test_training_time_interventions_decisions.py` |
| intervention figures + script | `figures/training_time_interventions/`, `scripts/plot_training_time_interventions_e1_d3.py` |
| E1 by-layer analysis | `scripts/exploratory/e1_month_swap_geometry_by_layer.py`, `results/exploratory/e1_month_swap_geometry_by_layer.json` |
| exploratory GPT-2 figures + scripts | `figures/exploratory/`, `scripts/exploratory/plot_gpt2_finetuning_pca_before_after_calendar_mod13_boards.py`, `plot_unit_ownership_of_gpt2_concept_manifolds.py`, `plot_featurizer_units_on_gpt2_month_circle.py` |
| unit-ownership numbers | `results/exploratory/unit_ownership_of_gpt2_concept_manifolds.json`, `featurizer_units_on_gpt2_month_circle.json` |
| run weights, training states, activations | Modal Volume `neuro240-results`, `gate_runs/<run>/` |
| compute ledger | `COMPUTE_LEDGER.md` |
