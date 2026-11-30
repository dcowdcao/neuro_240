# Pre-registration 09 (DRAFT): cost of the dense-checkpoint gate rerun (exact from measured gate timings)

`scripts/estimate_gate_dense_timing_cost.py`; no Modal call. Typical = each treatment at its same-seed main-run length; worst case = every treatment to the step cap, x1.10 billing margin.

| option | runs | typical $ | worst case $ |
|---|---|---|---|
| P1 (proposed): cap 1500; month controls x 2 seeds x 1000 steps | 22 | 9.14 | 12.28 |
| P2: as P1 + day controls x 1 seed | 24 | 10.02 | 13.25 |
| P3: as P1 + day controls x 2 seeds (the lead's 8 controls) | 26 | 10.90 | 14.22 |
| P4: as P1 with cap 2000 | 22 | 9.14 | 14.36 |

Per-condition minutes of P1 (the grid's values):

- april_august treatments, T-lora4: lengths [800, 1200, 800], typical 10.3 min, worst case 14.64 min (53 checkpoints at 1500 steps)
- april_august treatments, T-lora16: lengths [700, 1200, 800], typical 10.12 min, worst case 14.64 min (53 checkpoints at 1500 steps)
- april_august treatments, T-lora64: lengths [1000, 900, 700], typical 9.94 min, worst case 14.64 min (53 checkpoints at 1500 steps)
- april_august treatments, T-full: lengths [1200, 900, 1200], typical 15.25 min, worst case 20.03 min (53 checkpoints at 1500 steps)
- tuesday_friday treatments, T-lora16: lengths [1000, 1000, 1000], typical 10.65 min, worst case 14.64 min (53 checkpoints at 1500 steps)
- tuesday_friday treatments, T-full: lengths [900, 900, 1000], typical 14.02 min, worst case 20.03 min (53 checkpoints at 1500 steps)
- months controls, NC-true-full: lengths [1000, 1000], typical 14.51 min, worst case 15.97 min (43 checkpoints at 1000 steps)
- months controls, NC-true-lora64: lengths [1000, 1000], typical 10.65 min, worst case 11.72 min (43 checkpoints at 1000 steps)

In-container metrics: 49.8 s + 0.757 s per checkpoint (least squares over the 54 main seeds-phase runs).
