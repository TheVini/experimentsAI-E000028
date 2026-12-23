# E000028 — Muon vs AdamW with ternary weights in a small transformer (Tiny Shakespeare)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000028 |
| Techniques | Muon optimizer, ternary weights, BitNet b1.58 absmean quantization, small transformer |
| References | [1], [2], [3] |
| Pros / cons | + Muon still beats AdamW with ternary weights (-0.016 nats/char) and is far less sensitive to tuning / − Ternary penalty is larger with Muon (+0.116) than with AdamW (+0.082); Muon's gain with ternary weights is a third of its full-precision gain; One small model, short training |
| Potential benefits | Guidance for low-bit training: expect Muon to help a ternary transformer less than a full-precision one |
| Processing time | 00:34:53 |
| Conclusion | In a 0.84M-parameter character-level transformer trained for 1 500 steps, Muon does not shrink the ternary penalty: the loss added by ternary weights was larger with Muon (+0.116 nats/char) than with AdamW (+0.082), interaction +0.034 (95% CI +0.020 to +0.048), although Muon still beat AdamW with ternary weights by 0.016 |
| Concluded on | 2026-12-22 |
| Fields that may benefit | efficient language models, low-precision training |
| Relevance at conclusion | 2.63 † |
| Relevance at last commit | 2.70 |
| DOI (Zenodo) | [10.5281/zenodo.25573029](https://doi.org/10.5281/zenodo.25573029) (all versions); v1.0.0: [10.5281/zenodo.25573030](https://doi.org/10.5281/zenodo.25573030) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000028](https://huggingface.co/datasets/Vigomba/experimentsAI-E000028) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-22 · ERS at conclusion: 2.63 † · ERS at last commit: 2.70 · Total processing time: 00:34:53 (all runs in `logs/runs.jsonl`, smoke tests included)

Combines E000005 (Muon vs AdamW on this transformer), E000007 and E000011 (ternary weights, with Muon on a CNN). `derived_from`: E000005, E000011.

## 1. Intention and hypothesis

E000007 found that absmean-ternary weights cost 0.7 pp on a CIFAR-10 CNN with AdamW, and E000011 asked the same question with Muon on a CNN. Ternary training keeps full-precision latent weights and rounds them in the forward pass; an optimizer whose update has a flat singular spectrum, such as Muon, may keep the latent weights better conditioned for rounding. Muon is known to improve this small transformer (E000005), and recent work quantizes Muon's optimizer state to 8 bits [1], but we found no study of Muon with ternary weights. We test the transformer case: does the loss that ternary weights add shrink when the optimizer is Muon?

- **H1 (primary, one comparison):** the interaction D = (tern_muon − fp_muon) − (tern_adamw − fp_adamw) in test loss (nats per character) is negative: the ternary penalty is smaller with Muon than with AdamW. Supported if the upper limit of the two-sided 95% CI of D is below 0; called **meaningful** if D ≤ −0.02 nats/char.
- **H0:** D ≥ 0 or the CI includes 0.
- **Secondary family (Holm over 4, Welch, TOST margin 0.02 nats/char):** ternary penalty under AdamW, ternary penalty under Muon, Muon vs AdamW with ternary weights, Muon vs AdamW in full precision.
- **Pre-registered on 2026-12-22**, by the git commit whose message starts with `E000028 pre-registration`, before any tuning or final run (a 100-step smoke run per arm preceded it; logged, counted, losses unused).

## 2. Methodology

### 2.1 Data and model
Tiny Shakespeare, character level, 90% / 5% / 5% contiguous train / validation / test split (as E000005; 1.1 M characters, vocabulary 65). GPT of E000005: 4 layers, d = 128, 4 heads, context 128, dropout 0.1, about 0.84 M parameters, bf16 autocast. Ternary arms: the 16 hidden weight matrices (qkv, proj, fc, out of each block) are absmean-ternary ({−1, 0, +1} × mean|W| per matrix) with a straight-through estimator on fp32 latent weights; embeddings, LayerNorm and the lm_head stay in full precision; activations are not quantized.

### 2.2 Arms
`fp_adamw`, `fp_muon`, `tern_adamw`, `tern_muon`. Muon (Newton-Schulz orthogonalised Nesterov momentum, 5 steps) acts on the 16 hidden matrices (on the latent weights in the ternary case); AdamW with its own `aux_lr` and no decay acts on everything else. AdamW arms use AdamW on all parameters (no decay on embeddings, LayerNorm, lm_head), as E000005.

### 2.3 Training and tuning
Batch 64, context 128, 5% warm-up, cosine to 10% of the peak. **Equal budget:** 12 random-search trials per arm (750 steps, seed 1000, selection by validation loss), trial i drawn from the same quantiles in every arm; ranges in `configs/search_space.yaml` (AdamW: lr 1e-4..1e-2, wd 1e-3..0.3, β2 0.9..0.999; Muon: lr 2e-3..0.2, wd 1e-3..0.3, aux_lr 1e-3..1e-2; the ternary arms use the same ranges as their full-precision twins). Final: 1 500 steps, 10 seeds (0-9) per arm with the best config, evaluated on the test split.

### 2.4 Metrics
**Primary (one):** test cross-entropy in nats per character. **Secondary:** seconds per run, divergences, tuning spread.

### 2.5 Statistics
Interaction: difference of differences of the four arm means, standard error from the four variances, Welch-Satterthwaite degrees of freedom, 95% CI. Secondary: Welch t-tests with a 95% CI on the difference, Cohen's d, Holm over the 4, TOST at ±0.02 nats/char. Rule: Holm p < 0.05 and |Δ| ≥ 0.02 → "lower/higher loss"; TOST p < 0.05 → "equivalent"; otherwise "inconclusive". Diverged runs are scored 10 and counted; nothing is discarded.

### 2.6 Reproduce
```bash
cd experiments/E000028-muon-ternary-transformer
uv sync --frozen && bash scripts/reproduce.sh
```
The text file is downloaded on first use (about 1.1 MB) by `src/data.py`.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan without deviations. 92 runs logged (4 smoke, 48 tuning, 40 final); none diverged.

### 3.1 Test loss (nats per character, 10 seeds per arm)

| Arm | mean ± std | min | max | train s / run |
|---|---|---|---|---|
| `fp_adamw` | 1.6312 ± 0.0099 | 1.6151 | 1.6517 | 16 |
| `fp_muon` | 1.5812 ± 0.0142 | 1.5588 | 1.6081 | 42 |
| `tern_adamw` | 1.7132 ± 0.0098 | 1.6956 | 1.7298 | 22 |
| `tern_muon` | 1.6974 ± 0.0084 | 1.6832 | 1.7065 | 47 |

### 3.2 Primary result
**D = (tern_muon − fp_muon) − (tern_adamw − fp_adamw) = +0.0342 nats/char (95% CI [+0.0202, +0.0481], Welch-Satterthwaite df 30.4, p < 0.0001).** H1 (D < 0) is **not supported**, and the effect is in the opposite direction: the ternary penalty is **larger** with Muon (+0.1161, +7.3%) than with AdamW (+0.0820, +5.0%).

### 3.3 Secondary family (Holm over 4; negative = first arm has lower loss)

| Difference | Δ nats/char (95% CI) | Cohen's d | p (Holm) | p (TOST ±0.02) | Verdict |
|---|---|---|---|---|---|
| ternary penalty under AdamW | +0.0820 [+0.0727, +0.0913] | +8.31 | < 0.0001 | 1.0000 | higher loss |
| ternary penalty under Muon | +0.1161 [+0.1050, +0.1273] | +9.96 | < 0.0001 | 1.0000 | higher loss |
| Muon vs AdamW, ternary | −0.0158 [−0.0245, −0.0072] | −1.73 | 0.0012 | 0.1619 | inconclusive (below the 0.02 margin) |
| Muon vs AdamW, full precision | −0.0500 [−0.0616, −0.0384] | −4.09 | < 0.0001 | 1.0000 | lower loss |

- Muon still helps with ternary weights, but by a third of its full-precision gain (−0.016 against −0.050 nats/char), and by less than the pre-registered 0.02 margin.
- **Tuning (exploratory):** the median validation loss over the 12 trials is 1.53 for `fp_muon` and 1.72 for `tern_muon`, against 1.98 and 2.18 for the AdamW arms: Muon is far less sensitive to the draw, as in E000005, for the ternary network too. The best trials are 1.51 / 1.68 (Muon) and 1.63 / 1.78 (AdamW).
- **Cost:** Muon runs took 2.1-2.7× as long per run (42-47 s against 16-22 s).

### 3.4 Negative and unexpected findings
- The pre-registered mechanism (an orthogonal update keeps the latent weights better conditioned for rounding) is not visible: with Muon the ternary network loses more, relative to its own full-precision twin, than with AdamW.
- One possible reading, **not tested**: Muon makes the full-precision network better by exploiting directions that rounding to three levels cannot represent; the ternary network cannot follow, so the gap opens. Weight-decay interactions with the absmean scale, and the latent-weight distribution under Muon, were not inspected.

### 3.5 Threats to validity
1. One model size (0.84 M parameters), 1 500 steps, one text, character level; the ternary penalty is known to shrink with scale (E000029 tests width).
2. Ternary weights only in the 16 hidden matrices with a per-matrix absmean scale; activations, embeddings and the output layer are in full precision. Other scales or thresholds were not tried.
3. 12 tuning trials per arm at 750 steps, then 1 500 final steps: the best config may not be the best for the longer run, for both optimizers alike.
4. The Muon arms have one more tuned parameter (`aux_lr`), which favours Muon; the result goes against it.
5. Intervals describe this tuning draw and these ten seeds.

### 3.6 Findings registered
- **F-071 (negative):** with ternary hidden weights in a 0.84 M-parameter character GPT, the loss increase over full precision was larger with Muon (+0.116 nats/char) than with AdamW (+0.082); interaction D = +0.034 (95% CI +0.020 to +0.048), 10 seeds, 12 tuning trials per arm.
- **F-072 (positive, qualified):** Muon still lowered the loss of the ternary network (−0.016 nats/char, 95% CI −0.025 to −0.007, below the 0.02 margin) but by about a third of its full-precision gain (−0.050), and was far less sensitive to the tuning draw (median validation loss 1.72 against 2.18).

## 4. Paper draft

**Abstract.** Muon improves small transformers in full precision, and ternary (1.58-bit) weights are trained through latent full-precision weights. We test whether Muon tolerates ternary weights better than AdamW in a 0.84 M-parameter character-level GPT, with four arms (full precision or ternary × AdamW or Muon), 12 tuning trials per arm and 10 seeds. Contrary to our hypothesis, the ternary penalty was larger with Muon (+0.116 nats/char, +7.3%) than with AdamW (+0.082, +5.0%); the interaction was +0.034 (95% CI +0.020 to +0.048). Muon still beat AdamW with ternary weights by 0.016 nats/char, a third of its full-precision gain, and was much less sensitive to hyperparameters.

**Introduction.** Ternary BitNet-style models keep latent weights and round them in the forward pass [2, 3]. Muon work on quantization has addressed its optimizer state [1], not the weight format. E000005 showed a Muon gain for this transformer; E000007 and E000011 measured ternary penalties on CNNs.

**Methods / Results.** See sections 2-3.

**Discussion.** At this scale the optimizer helps both formats but helps the full-precision network more; whether the gap closes with width (E000029) or training length is open.

**Conclusion.** Do not expect Muon to shrink the cost of ternary weights in a small transformer. Choose it for its accuracy and its robustness to tuning, and measure the ternary penalty with it, not with AdamW.

## 5. Relevance score

At conclusion (2026-12-22, corrected 2026-12-22): ERS = **2.63** † (N 2.5, E 3.5, R 2.5, TRL 3 → T 1.25, A 1.5, C 4.0). At last commit: ERS = **2.70**. Each criterion scored from `docs/relevance-rubric.md` for this experiment alone.

† Corrected on 2026-12-22. The value first published at conclusion, **2.83** (N 2.5, E 3.0, R 3.5, TRL 3, A 3.0, C 3.5), was anchored: the same six sub-scores appeared in E000023 and E000026-E000029 although their results differ. It is kept as `ers_original_published` in `experiment.yaml` and in the git history.

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | Muon with quantized optimizer state and BitNet-style ternary training exist [1-3]; Muon training of ternary weights was not found in snippet-level searches. |
| E evidence | 3.5 | 10 seeds, 2x2 design (optimizer x precision), equal tuning budget per arm. The loss added by ternary weights is larger with Muon (+0.116 nats/char) than with AdamW (+0.082): interaction +0.034 (95% CI +0.020 to +0.048), so the hypothesis that Muon tolerates ternary weights better is not confirmed; Muon still lowered the ternary loss by 0.016 (CI -0.025 to -0.007), below the 0.02 margin. One model size (0.84M parameters), one text and 1 500 steps, tuned at 750 steps, keep it at 3.5. |
| R reproducibility | 2.5 | Pinned `uv.lock`, committed code and configs, one reproduce command; not run from a clean clone at the time of conclusion, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept on a small model. |
| A applicability | 1.5 | Negative at toy scale: Muon does not make ternary training easier here, so there is no practical gain to apply; relevant to low-bit training choices only as a caution. |
| C timeliness | 4.0 | Muon and ternary models are both current topics; scored 4.0 consistently with the other Muon experiments. |

Search queries: "Muon optimizer quantization-aware training ternary weights BitNet transformer".

## 6. References

Ordered from most to least relevant. Seen as search results (titles, abstracts or snippets), not read in full.

1. *Effective Quantization of Muon Optimizer States*, arXiv:2509.23106 — Muon with 8-bit optimizer state, not ternary weights.
2. *When are 1.58 bits enough? A Bottom-up Exploration of BitNet Quantization*, arXiv:2411.05882 — small BitNet studies.
3. *Continual Quantization-Aware Pre-Training: When to transition from 16-bit to 1.58-bit pre-training for BitNet language models?*, arXiv:2502.11895 — ternary QAT with latent weights.
4. This project: E000005 (Muon vs AdamW on this transformer), E000007 and E000011 (ternary weights on CNNs), E000015 (equal wall-clock).
