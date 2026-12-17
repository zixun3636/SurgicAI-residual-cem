# Five-Stage Suturing Error-Cascading Evaluation Report

- Timestamp (UTC): `20261217T072241Z`
- Regime: `natural`
- Insert step-size mode: `native` (official Insert=`1.0 mm / 3.0 deg`; stages 1,2,4,5 unified from `high_level_step_size.txt`)
- Disturbance scaling: `physical`
- Angle-cliff protection: `True` (hysteresis=`5.0 deg`)
- Feedback source (`Insert` estimator): `command`
- Episodes per method: `10` (seeds `1000..1009`)
- Stage step budgets: other=`500`, Insert=`434`

## Cumulative Multi-Stage Success Rates

| Method | Insert Step | Approach | -> Place | -> Insert | -> Regrasp | -> Pullout (Full) |
|---|---|---|---|---|---|---|
| `official` | `native(1mm/3deg)` | 9/10 (90.0%) | 9/10 (90.0%) | 8/10 (80.0%) | 8/10 (80.0%) | 7/10 (70.0%) |
| `base705k` | `native(0.2mm/2.00002deg)` | 9/10 (90.0%) | 9/10 (90.0%) | 7/10 (70.0%) | 7/10 (70.0%) | 6/10 (60.0%) |
| `sarc_residual` | `native(0.2mm/2.00002deg)` | 9/10 (90.0%) | 9/10 (90.0%) | 9/10 (90.0%) | 9/10 (90.0%) | 8/10 (80.0%) |
| `sarc` | `native(0.2mm/2.00002deg)` | 9/10 (90.0%) | 9/10 (90.0%) | 9/10 (90.0%) | 9/10 (90.0%) | 8/10 (80.0%) |

## Conditional Cascading & Fair Cross-Step-Size Insert Metrics

| Method | P(Insert \| Place) | P(Regrasp \| Insert) | P(Pullout \| Insert) | Insert Steps (ok) | Cmd Path (mm) | Meas Path (mm) | Cmd/Meas Gap (mm / geo deg) | Needle->Exit1 (mm) |
|---|---|---|---|---|---|---|---|---|
| `official` | 8/9 (88.9%) | 8/8 (100.0%) | 7/8 (87.5%) | 49.25 | 38.5 | 21.83 | 7.07 / 16.5 | 6.28 |
| `base705k` | 7/9 (77.8%) | 7/7 (100.0%) | 6/7 (85.7%) | 53.29 | 18.04 | 18.55 | 4.07 / 18.84 | 4.97 |
| `sarc_residual` | 9/9 (100.0%) | 9/9 (100.0%) | 8/9 (88.9%) | 56.56 | 19.03 | 19.31 | 5.34 / 19.35 | 5.16 |
| `sarc` | 9/9 (100.0%) | 9/9 (100.0%) | 8/9 (88.9%) | 61.0 | 20.18 | 18.16 | 3.75 / 17.27 | 4.88 |

## Angle-Cliff Protection Events (Across All Stages)

| Method | Init Goal Unwraps | Init Pair Recenters | Mid-Stage Goal Unwraps | Mid-Stage Pair Recenters | Dual-Branch Criteria Hits |
|---|---|---|---|---|---|
| `official` | 0 | 0 | 1 | 1 | 0 |
| `base705k` | 0 | 0 | 0 | 0 | 0 |
| `sarc_residual` | 0 | 0 | 1 | 1 | 0 |
| `sarc` | 0 | 0 | 2 | 2 | 0 |
