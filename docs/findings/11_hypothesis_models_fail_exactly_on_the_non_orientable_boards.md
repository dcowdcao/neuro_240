# Finding 11 (hypothesis): the boards the models fail to map are exactly the non-orientable ones

**Status: hypothesis recorded after seeing the results. Not pre-registered, not yet tested.**
**Observation by David, 2026-12-02** (interim-report session). David marked this as very important; keep it.

## The observation (David)

Of the five boards, the two whose map the models do not learn are the Möbius strip and the Klein bottle. These are
exactly the two **non-orientable** surfaces. The three that are learned (flat grid, cylinder, torus) are the
**orientable** ones.

| board | orientable | map learned (own-board margin > 0) |
|---|---|---|
| flat grid | yes | yes |
| cylinder (S¹ × [0,1]) | yes | yes |
| torus (S¹ × S¹) | yes | yes |
| Möbius strip (ℝP² minus a disk) | **no** | **no** (looks like the cylinder) |
| Klein bottle (ℝP² # ℝP²) | **no** | **no** (looks like the torus) |

This holds in both settings that have been run:
- 2-layer transformers trained from scratch with half the squares hidden (pre-registration 07,
  `results/board_map_forcing_8x8/`, 3 seeds);
- GPT-2 small fine-tuned with LoRA rank 16 and with full fine-tuning (pre-registration 10, Finding 06,
  `results/board_lora_decision/`, 1 seed each).

In both, the Möbius and Klein representations fit their untwisted twins better than their own boards (negative
margin), and the held-out moves across the flipped seam are the ones not inferred.

Background David asked about: by the classification of closed surfaces, every closed non-orientable surface is a
connected sum of real projective planes (the Klein bottle is two; the Möbius strip is a projective plane with a disk
removed), and a surface is non-orientable exactly when it contains a Möbius strip.

## A possible mechanism (Claude's elaboration of David's observation, 2026-12-02; untested)

The direction tokens are fixed labels in the grid's coordinates ("up" is always row − 1;
`src/data/board_topologies.py`, docstring "Direction labels across a flipped seam").
- On the orientable boards each direction can be one fixed displacement in activation space, the same everywhere, and
  the moves commute ("right then up" = "up then right"). Four vectors give the whole map.
- On the non-orientable boards, crossing the flipped seam reverses up and down, so the moves do not commute there: a
  small loop straddling the seam closes with (right, down, left, down), not (right, down, left, up). No single
  displacement per direction is consistent over the whole board.

The model would then learn the nearest map on which the direction tokens act consistently: the cylinder for the
Möbius strip and the torus for the Klein bottle. That is what was measured.

## What does not yet support it

- In these five boards "non-orientable" and "has a flipped seam" are the same thing, so the data cannot separate
  "fails on non-orientable surfaces" from "fails on any unusual seam".
- Competing explanation already written in Finding 06: the walks rarely disambiguate the flip, so the failure may come
  from the data and not from the model.
- GPT-2 boards are one seed each.

## How to test it (not run; each needs a pre-registration and a cost estimate)

- **Sheared torus:** glue left/right with a shift (row r → row r + k) instead of a flip. Unusual seam, still
  orientable, moves still commute. Prediction: the map IS learned.
- **Projective plane (ℝP²):** flip both seams. A third non-orientable board. Prediction: the map is NOT learned.
- Data control: raise the rate of seam-crossing walks on Möbius/Klein, to rule out the data explanation.

If the sheared torus is learned and the projective plane is not, the claim becomes: these models only build maps on
which the direction tokens act consistently (orientable surfaces).

## Prior work (literature check, 2026-12-02)

Six reviewers found no sequence-model study that trains on walks over cylinder / Möbius / torus / Klein boards and
compares the learned geometry, and none reporting a failure tied to orientability. Closest: Park et al. 2025
(in-context grid and ring, no periodic or twisted boundaries); Reddy et al. 2026, arXiv 2611.38644 (memorization
without geometry on symmetric graphs). The search was by targeted queries, so absence is not proof.
