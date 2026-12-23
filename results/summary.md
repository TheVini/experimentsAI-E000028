# E000028 results

| Arm | n | test loss mean ± std (nats/char) | min | max | train s/run | diverged |
|---|---|---|---|---|---|---|
| fp_adamw | 10 | 1.6312 ± 0.0099 | 1.6151 | 1.6517 | 16 | 0 |
| fp_muon | 10 | 1.5812 ± 0.0142 | 1.5588 | 1.6081 | 42 | 0 |
| tern_adamw | 10 | 1.7132 ± 0.0098 | 1.6956 | 1.7298 | 22 | 0 |
| tern_muon | 10 | 1.6974 ± 0.0084 | 1.6832 | 1.7065 | 47 | 0 |

## Primary: interaction D = (tern_muon − fp_muon) − (tern_adamw − fp_adamw)

D = +0.0342 nats/char (95% CI [+0.0202, +0.0481], Welch-Satterthwaite df 30.4, p = 0.0000); H1 (D < 0, CI upper limit below 0): **not supported**; meaningful (D ≤ −0.02): **no**.

## Secondary family (Holm over 4; negative difference = first arm has lower loss)

| Difference | Δ nats/char (95% CI) | Cohen's d | p (Holm) | p (TOST ±0.02) | Verdict |
|---|---|---|---|---|---|
| ternary penalty under AdamW (tern_adamw − fp_adamw) | +0.0820 [+0.0727, +0.0913] | +8.31 | 0.0000 | 1.0000 | higher loss |
| ternary penalty under Muon (tern_muon − fp_muon) | +0.1161 [+0.1050, +0.1273] | +9.96 | 0.0000 | 1.0000 | higher loss |
| Muon vs AdamW, ternary (tern_muon − tern_adamw) | -0.0158 [-0.0245, -0.0072] | -1.73 | 0.0012 | 0.1619 | inconclusive |
| Muon vs AdamW, full precision (fp_muon − fp_adamw) | -0.0500 [-0.0616, -0.0384] | -4.09 | 0.0000 | 1.0000 | lower loss |

## Tuning (validation loss over 12 trials)

| Arm | best | median | diverged trials |
|---|---|---|---|
| fp_adamw | 1.6304 | 1.9821 | 0 |
| fp_muon | 1.5078 | 1.5316 | 0 |
| tern_adamw | 1.7841 | 2.1788 | 0 |
| tern_muon | 1.6828 | 1.7188 | 0 |
