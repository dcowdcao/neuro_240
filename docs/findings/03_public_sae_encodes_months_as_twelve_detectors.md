# Finding 03: The public GPT-2 SAE "captures" months compactly as 12 one-month detectors, and loses the circle

**Status:** exploratory (post hoc). It uses the pre-registered SAE-vs-BSF metrics (pre-registration 03, decision 9:
the pretrained `gpt2-small-res-jb` reference, run at commit 6b5b96b) plus one post-hoc selectivity check
(`scripts/exploratory/public_sae_month_feature_selectivity.py`, output
`results/exploratory/public_sae_month_feature_selectivity.json`). Base GPT-2 small, layer 7, 24 Step-0 templates.
**Date:** 2026-11-29.

## What we see
**1. Compactness and geometry trade off.**

| Month circle (base model) | Units to 90% capture: statistical / geometric | Circle preserved after reconstruction: full / statistical support / geometric support |
|---|---|---|
| Public SAE `gpt2-small-res-jb` (24,576 latents, about 44 active per token) | **12 / 13** | **no / no / no** (rho_cyc 0.69 / 0.68 / 0.54 vs raw 0.73) |
| Our BatchTopK SAE (6,144 latents, 96 active), seed 0 | > 64 / > 64 | no / no / yes |
| Our Vanilla BSF (2,048 x 3 blocks, 32 active), seed 0 | > 64 / 44 | **yes / yes / yes** (rho_cyc 0.72-0.74) |

Across featurizer seeds 0-2 our SAE preserves the circle in 2/3 (statistical support) and 3/3 (geometric) seeds, our
BSF in 2/3 and 2/3; the public SAE in neither variant (one fit). PCA needs 8 dimensions for 90% of the month centroids.

**2. The public SAE's 12 month units are one-per-month detectors.** Each of the 12 units selected by statistical
capture fires for exactly one month (selectivity = share of its mean activation on its top month: median 1.00; 1/12 =
0.08 would be no preference), and the 12 units cover all 12 months. Its 13 geometric-capture units are also
single-month detectors (10 distinct months). For days, its 6 geometric units are mostly single-day detectors
(selectivity 0.54-1.00); its statistical capture of days stays below 0.10, because the day units it selects fire
weakly and unselectively on our day prompts.

## What it means
- The public SAE represents the month concept as **12 labels**, not as a circle: one feature per month explains the
  month centroids almost perfectly (95% by 16 units) but encodes nothing about which months are neighbours, so the
  cyclic geometry does not survive reconstruction. This is the "lookup table" way of capturing a manifold that
  Bhalla et al. (2026) and Engels et al. (2025) describe for SAEs, and it agrees with our Step-0 secondary check
  (months fail C2 inside this SAE's month-feature cluster).
- Our denser featurizers spread the months over many units (no 90% capture within 64), but mostly keep the circle.
  So "how many units capture the concept" and "whether the concept's geometry survives" are different questions, and
  pre-registration 03's compactness-first decision table (outcome E for GPT-2) answers only the first.

## Caveats
- Post hoc; one public SAE; the selectivity check covers only the units its capture support chose.
- The public SAE differs from ours in several ways at once (4x larger dictionary, L1 sparsity, about half the active
  units per token, more training data), so this does not say which factor produces the detector features.
- "Preserved" uses the pre-registered circle test (C1 + C2 + C3) on restricted reconstructions; rho_cyc alone changes
  little for our featurizers.
