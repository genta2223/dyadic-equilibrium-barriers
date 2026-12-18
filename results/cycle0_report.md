# Cycle 0 (PURE DISCOVERY) Report

- Total games: 60 (Zero-boundary-NE: 60/60)
- Total cells: 360 (all int64 exact: True)
- Group B sanity check (b >= 3 => R_b_glob == 0): True
- Elapsed time: 8.575 s

## Kill-Switch Audit
- **KS-1 (Group C structural gap >= 1.5x in >= 3 pairs, b=5,6,7)**: PASS (max gap: 19.0x at q=5, b=2)
- **KS-2 (L_b_lin >= 50% of R_b_glob in >= 80% cells)**: PASS (100.00%, overestimate rate: 63.89%, max overestimate: 8.0)
- **KS-3**: Group E b=7 mean norm_R = 0.138191 vs Group A b=7 mean norm_R = 0.106682 (ratio 1.2954x)
