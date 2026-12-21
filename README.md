# vlm-budget-lab

For a small vision-language model trained from scratch on a controlled question-answering task, how much accuracy does choosing the visual token budget, the width and the weight precision jointly buy over choosing them one at a time, under the same cost budget? How does the best split move with the task?

The task is synthetic and the models are tiny, so the numbers say nothing about real images or real devices. The repository holds the whole chain: a scene generator with exact answers, a transformer that keeps the $k$ highest-scoring visual tokens, simulated weight quantization, an analytic cost, training by cross-entropy and by distillation, and the allocation rules compared under the same cost budget. Every number in the Findings and Results sections comes from a file in `results/`, written by a script in `scripts/`; `scripts/report.py` prints the tables of this README from those files. The cost values in the Cost section come from `results/cost_grid.csv`, which `scripts/e4_latency.py` and `vlm-budget grid --write` both write from `src/vlm_budget/cost.py`.

## Findings

Numbers are test accuracies, mean over 3 seeds. R1 has large objects, R2 small ones, and R3 small objects with more noise and clutter. The budgets are the 0.25, 0.5 and 0.75 quantiles of the costs of the 72 configurations.

- The joint search beats the best of the six squeeze orders under the same cost budget in all nine regime and budget rows, by +0.009 to +0.058 (mean +0.023), and every bootstrap interval is above zero. The two picks do not spend the same cost: their costs differ in 24 of the 27 regime, budget and seed pairs (the joint pick costs more in 13 of them and less in 11). It needs all 72 configurations built (12 trained, 36 fine-tuned with the rounding in the loop, 24 rounded after training) and reads all 72 validation accuracies, while the orders read at most six.
- The gain is smaller when the picks cannot use the lucky runs of their own seed. When every rule picks on the other two seeds, the gap is above zero in 6 of 9 rows, includes zero in 2 and is negative in 1 (R3, largest budget, -0.025). With post-training rounding only it is above zero in 8 of 9 rows. The seeds rarely agree on the joint pick: no row has all three seeds on one configuration, and four rows have three different picks.
- The joint picks sit inside the grid more often than the squeeze orders. All 27 best-order picks have a knob at its smallest value (8 tokens, width 32 or 2 bits), against 11 of the 27 joint picks. In the equal-cost trades, width is worth more than tokens, and tokens more than bits: fewer bits for more tokens gains +0.053, +0.024 and +0.018 in R1, R2 and R3, and a narrower model for more tokens loses 0.026, 0.052 and 0.074.
- More tokens help in R1 only (0.705, 0.761, 0.829 and 0.851 for 8, 16, 32 and 64 tokens at width 128). In R2 and R3, 16 tokens beat all 64 (0.828 against 0.807, and 0.750 against 0.720).
- The learned scorer is weaker than the fixed patch saliency it starts from. At 8, 16 and 32 tokens the fixed saliency is ahead in all nine regime and token rows, by 0.016 to 0.083, and random patches are behind both.
- Rounding after training costs 0.002 to 0.005 at 4 bits, 0.018 to 0.023 at 3 bits and 0.102 to 0.147 at 2 bits. QAT scores above the fp32 model in 8 of the 9 settings (3 regimes, 4, 3 and 2 bits); the exception is R2 at 2 bits (0.805 against 0.807). An fp32 model fine-tuned the same way without rounding scores 0.862, 0.817 and 0.729, and no QAT model is more than 0.001 above it, so that gain is extra training.
- Distillation from the largest model gives a mean student gain of +0.002 to +0.029 per regime and precision. Of 144 student rows, 102 have an interval above zero and 12 below, and the gain is clearer in R2 and R3 than in R1.
- The cost model ranks the latency of 12 fp32 models well (Spearman 0.78 to 0.96 for the scalar cost). At batch 1 the latency spans a factor of 1.7, against 19.6 for the cost.

## Setup

| item | value |
|---|---|
| images | 32 x 32 RGB, 2 to 4 objects, each in its own 16 x 16 quadrant so that objects never overlap |
| objects | 3 shapes (solid square, hollow ring, cross), 4 colours, half-size r |
| R1 | large objects, r in 5, 6, 7; pixel noise 0.04; no clutter |
| R2 | small objects, r in 3, 4; pixel noise 0.04; no clutter |
| R3 | small objects, r in 3, 4; pixel noise 0.12; 12 to 20 clutter blocks of 2 to 4 pixels in the object colours at 0.6 to 1 of their brightness, drawn under the objects |
| questions | 8 types: colour of a shape, shape of a colour, count of a shape, count of a colour, existence of a coloured shape, left or right of a colour, top or bottom of a colour, colour of the largest object; 18 answer classes; a question is asked only if the scene fixes its answer |
| splits | 50,000 train, 2,000 validation, 4,000 test scenes per regime and seed |
| model | 4 x 4 patches (64 visual tokens), a class token and 3 question tokens, 2 pre-norm blocks, 4 heads, MLP ratio 2 |
| token budget k | 8, 16, 32 or 64: the top k patches by a score made of a learned weight on a fixed patch saliency plus a question-conditioned dot product. k = 64 keeps all patches and has no scorer |
| width d | 32, 64 or 128 |
| weight bits b | 2, 3, 4, 6, 8 or fp32. Symmetric round-to-nearest per output row on every linear layer; activations stay fp32 |
| training | 100,000 examples requested per model, run as 1,562 batches of 64 (99,968 examples: two passes of 781 batches over the 50,000 training scenes), AdamW, learning rate $3\cdot10^{-3}\sqrt{32/d}$, cosine decay |
| QAT | for b of 4 and below: a copy of the trained model, 25,000 more examples requested (390 batches of 64, 24,960 examples) at 0.3 of the learning rate, straight-through gradient |
| extra-training control | the (64 tokens, width 128) model, fine-tuned like QAT with no rounding |
| selection controls | at width 64 and k below 64: the top k fixed saliencies with no scorer, and random patches |
| distillation | the model with 64 tokens, width 128 and fp32 weights of the same regime and seed teaches students of width 32 and 64; loss $0.5\,\mathrm{CE} + 0.5\,\mathrm{KL}$ at temperature 1, with weight and temperature picked on a pilot seed |
| seeds | 0, 1, 2. Each seed draws its own scenes and initialisation |

## Cost

A configuration is $(k, d, b)$: visual tokens kept, model width, weight bits (32 means fp32). Three terms are computed in closed form for one sample, in `src/vlm_budget/cost.py`. With $P = 64$ patches of 48 values, $T = k + 4$ tokens in the transformer (kept patches, 3 question tokens, 1 class token), 2 blocks, 4 heads, MLP width $2d$, 18 answer classes and a score dimension of 16:

$$F = 2\Big[48Pd + [k<P]\big(16(P+1)d + 16P\big) + 2\big(8Td^2 + 2T^2d\big) + 18d\Big]$$

$$A = 4\Big[(P+3)d + [k<P]\big(16(P+1) + P\big) + 2\big(10Td + 4T^2\big) + d + 18\Big]$$

$$W = \tfrac{b}{8}\sum_\ell o_\ell i_\ell + 4\,[b<32]\sum_\ell o_\ell + 4\sum_\ell o_\ell + 4(E+N) + 4\,[k<P]$$

$F$ is twice the multiply-accumulates of a forward pass, $A$ the bytes of every tensor element it writes, and $W$ the bytes of the weights. In $W$, $\ell$ runs over the linear layers (patch embedding, the two score projections when $k<P$, four matrices per block, the output head) with output size $o_\ell$ and input size $i_\ell$. The second term is one 4-byte scale per output row below fp32, the third the biases, $E = (P+20)d$ the embedding tables, $N = 10d$ the layer-norm parameters, and the last term the learned weight of the saliency prior. A model with $k = P$ has no scorer.

The scalar cost averages the three terms relative to the largest configuration $(64, 128, 32)$, whose terms are $W_0$, $A_0$ and $F_0$:

$$c(k, d, b) = \tfrac13\Big(\tfrac{W}{W_0} + \tfrac{A}{A_0} + \tfrac{F}{F_0}\Big)$$

Worked values for two configurations, printed by `scripts/report.py` from `results/cost_grid.csv`, which holds the three terms and the scalar cost of all 72 configurations:

| configuration | weight bytes | activation bytes | FLOPs | cost |
|---|---|---|---|---|
| $(8, 32, 4)$ | 26,036 | 48,520 | 696,448 | 0.0317 |
| $(64, 128, 32)$ | 1,138,248 | 879,176 | 41,177,600 | 1.0000 |

The 72 configurations of the grid cost between 0.0302 and 1 (the `scalar_cost` column of `results/cost_grid.csv`). E2 uses the 0.25, 0.5 and 0.75 quantiles of these costs as budgets, 0.0775, 0.1631 and 0.3069, which `vlm-budget grid` prints and `results/e2_allocation.csv` records in its `budget` column. Its sensitivity runs replace $c$ by the weights term alone, by the mean of the weights and activation terms, or by the FLOPs term alone. Not charged: the fixed patch saliency, the top-$k$ selection, softmax, layer norm and the nonlinearities.

`tests/test_cost.py` checks the formulas against hand counts, $W$ against four times the parameter count in fp32, and $F$ against the framework's FLOP counter for three models (adding the $2 \cdot 64 \cdot 16$ scorer products that the counter does not see). It also checks that each cost definition does not decrease when a knob grows; for the weights-only definition this covers width and bits only, because a model with fewer than 64 tokens carries the scorer's weights.

## Results

Accuracies are test accuracies in the answer set of the question, mean +/- standard deviation over 3 seeds. A seed fixes the scenes and the initialisation of every model.

### Reference

| regime | chance | question only |
|---|---|---|
| R1 | 0.341 | 0.411 +/- 0.001 |
| R2 | 0.342 | 0.411 +/- 0.006 |
| R3 | 0.344 | 0.419 +/- 0.009 |

Chance is a uniform guess inside the answer set of each question. Question only is the best constant answer for each question string, fitted on the training scenes. Read every accuracy below against 0.41 to 0.42 for a model that ignores the image.

### E1: each knob alone

Each table varies one knob and keeps the other two at their maximum. The bits table rounds the largest model after training (post-training), or fine-tunes it with the rounding in the loop (QAT, for 4 bits and below). Its last row fine-tunes the unrounded model like QAT, which separates the effect of the extra fine-tuning from the effect of rounding.

Visual tokens kept, with width 128 and fp32 weights:

| regime | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| R1 | 0.705 +/- 0.048 | 0.761 +/- 0.068 | 0.829 +/- 0.006 | 0.851 +/- 0.010 |
| R2 | 0.743 +/- 0.028 | 0.828 +/- 0.014 | 0.780 +/- 0.055 | 0.807 +/- 0.016 |
| R3 | 0.711 +/- 0.044 | 0.750 +/- 0.012 | 0.745 +/- 0.041 | 0.720 +/- 0.001 |

Width, with 64 tokens and fp32 weights:

| regime | 32 | 64 | 128 |
|---|---|---|---|
| R1 | 0.718 +/- 0.022 | 0.831 +/- 0.058 | 0.851 +/- 0.010 |
| R2 | 0.715 +/- 0.045 | 0.780 +/- 0.056 | 0.807 +/- 0.016 |
| R3 | 0.641 +/- 0.012 | 0.728 +/- 0.048 | 0.720 +/- 0.001 |

Weight bits, with 64 tokens and width 128:

| regime | recipe | fp32 | 8 bits | 6 bits | 4 bits | 3 bits | 2 bits |
|---|---|---|---|---|---|---|---|
| R1 | post-training | 0.851 +/- 0.010 | 0.851 +/- 0.010 | 0.851 +/- 0.010 | 0.848 +/- 0.013 | 0.828 +/- 0.009 | 0.704 +/- 0.019 |
| R1 | QAT | 0.851 +/- 0.010 | - | - | 0.860 +/- 0.006 | 0.861 +/- 0.007 | 0.855 +/- 0.010 |
| R1 | fp32, fine-tuned like QAT | 0.862 +/- 0.005 | - | - | - | - | - |
| R2 | post-training | 0.807 +/- 0.016 | 0.806 +/- 0.017 | 0.807 +/- 0.016 | 0.804 +/- 0.018 | 0.784 +/- 0.018 | 0.700 +/- 0.010 |
| R2 | QAT | 0.807 +/- 0.016 | - | - | 0.817 +/- 0.018 | 0.813 +/- 0.017 | 0.805 +/- 0.018 |
| R2 | fp32, fine-tuned like QAT | 0.817 +/- 0.021 | - | - | - | - | - |
| R3 | post-training | 0.720 +/- 0.001 | 0.719 +/- 0.001 | 0.721 +/- 0.002 | 0.715 +/- 0.004 | 0.702 +/- 0.003 | 0.618 +/- 0.014 |
| R3 | QAT | 0.720 +/- 0.001 | - | - | 0.728 +/- 0.001 | 0.727 +/- 0.002 | 0.726 +/- 0.004 |
| R3 | fp32, fine-tuned like QAT | 0.729 +/- 0.003 | - | - | - | - | - |

![E1 knobs](results/e1_knobs.png)

In the bits panel, the solid line uses post-training rounding at 6 and 8 bits and QAT at 4 bits and below; the dashed line rounds after training at every bit width. Error bars are one standard deviation over the seeds.

Tokens: accuracy rises with the token budget in R1 and does not in the other regimes, where 16 tokens beat all 64 (R2 0.828 against 0.807, R3 0.750 against 0.720). Width: accuracy rises from 32 to 64 in every regime (R1 0.718 to 0.831, R2 0.715 to 0.780, R3 0.641 to 0.728) and again to 128 in R1 and R2 only. Bits: rounding after training costs at most 0.005 down to 4 bits, 0.018 to 0.023 at 3 bits and 0.102 to 0.147 at 2 bits. QAT keeps the 2-bit models at 0.855, 0.805 and 0.726, against 0.851, 0.807 and 0.720 for the fp32 models: above them in R1 and R3, just below in R2. At 3 and 4 bits it is above the fp32 model in every regime, so 8 of the 9 QAT settings are above it. The control row explains this gain: the unrounded model fine-tuned in the same way scores 0.862, 0.817 and 0.729, and no QAT model is more than 0.001 above it. The spread over seeds is large for narrow models and for 16 to 32 tokens, up to 0.068.

The controls table compares the learned scorer with the fixed saliency and with random patches, at width 64 and fp32 weights. At 64 tokens all patches are kept and nothing is selected.

| regime | tokens | learned scorer | fixed saliency | random |
|---|---|---|---|---|
| R1 | 8 | 0.708 +/- 0.054 | 0.736 +/- 0.007 | 0.627 +/- 0.030 |
| R1 | 16 | 0.786 +/- 0.021 | 0.828 +/- 0.008 | 0.708 +/- 0.042 |
| R1 | 32 | 0.814 +/- 0.017 | 0.859 +/- 0.008 | 0.758 +/- 0.049 |
| R1 | 64 | 0.831 +/- 0.058 | same | same |
| R2 | 8 | 0.739 +/- 0.028 | 0.822 +/- 0.013 | 0.540 +/- 0.009 |
| R2 | 16 | 0.798 +/- 0.007 | 0.832 +/- 0.003 | 0.599 +/- 0.030 |
| R2 | 32 | 0.787 +/- 0.020 | 0.819 +/- 0.015 | 0.695 +/- 0.023 |
| R2 | 64 | 0.780 +/- 0.056 | same | same |
| R3 | 8 | 0.718 +/- 0.031 | 0.752 +/- 0.005 | 0.500 +/- 0.012 |
| R3 | 16 | 0.731 +/- 0.031 | 0.786 +/- 0.008 | 0.536 +/- 0.011 |
| R3 | 32 | 0.746 +/- 0.039 | 0.761 +/- 0.031 | 0.584 +/- 0.023 |
| R3 | 64 | 0.728 +/- 0.048 | same | same |

The fixed saliency scores higher than the learned scorer at 8, 16 and 32 tokens in every regime, by 0.016 to 0.083 (mean 0.041), and random patches score below both (0.500 to 0.758). With 8 or 16 tokens the fixed saliency also beats the 64-token model of the same width in R2 (0.822 and 0.832 against 0.780) and in R3 (0.752 and 0.786 against 0.728). Keeping all the patches is therefore not an upper bound in these runs.

### E2: allocation under a cost budget

Each method picks one configuration per seed from the validation accuracies of the 72 configurations of that seed, within a cost budget. The budgets are the 0.25, 0.5 and 0.75 quantiles of the grid costs (the cost is in brackets). The joint search reads all 72 accuracies. Best order is the squeeze order with the highest validation accuracy among the six, so it reads at most six. Greedy walks down from the largest configuration. Uniform and each squeeze order read no accuracy. The last column lists the joint pick of each seed as tokens/width/bits.

| regime | budget quantile (cost) | joint search | best order | greedy | uniform | tokens first | bits first | joint picks k/d/bits, by seed |
|---|---|---|---|---|---|---|---|---|
| R1 | 0.25 (0.078) | 0.787 +/- 0.040 | 0.776 +/- 0.031 | 0.763 +/- 0.027 | 0.763 +/- 0.038 | 0.749 +/- 0.021 | 0.749 +/- 0.067 | 16/32/3, 32/32/3, 16/32/3 |
| R1 | 0.50 (0.163) | 0.833 +/- 0.013 | 0.775 +/- 0.044 | 0.806 +/- 0.015 | 0.796 +/- 0.029 | 0.708 +/- 0.054 | 0.714 +/- 0.009 | 32/64/3, 16/64/4, 32/64/3 |
| R1 | 0.75 (0.307) | 0.864 +/- 0.016 | 0.833 +/- 0.038 | 0.854 +/- 0.033 | 0.815 +/- 0.017 | 0.708 +/- 0.054 | 0.834 +/- 0.036 | 32/64/3, 64/64/3, 64/64/3 |
| R2 | 0.25 (0.078) | 0.781 +/- 0.018 | 0.772 +/- 0.029 | 0.733 +/- 0.042 | 0.742 +/- 0.049 | 0.736 +/- 0.068 | 0.676 +/- 0.037 | 8/32/3, 8/64/4, 16/32/4 |
| R2 | 0.50 (0.163) | 0.807 +/- 0.011 | 0.752 +/- 0.029 | 0.791 +/- 0.012 | 0.806 +/- 0.006 | 0.739 +/- 0.028 | 0.703 +/- 0.045 | 32/64/4, 32/64/4, 16/64/3 |
| R2 | 0.75 (0.307) | 0.844 +/- 0.005 | 0.833 +/- 0.005 | 0.839 +/- 0.005 | 0.787 +/- 0.021 | 0.739 +/- 0.028 | 0.779 +/- 0.054 | 16/128/4, 64/64/3, 16/128/4 |
| R3 | 0.25 (0.078) | 0.745 +/- 0.025 | 0.736 +/- 0.015 | 0.715 +/- 0.038 | 0.667 +/- 0.041 | 0.696 +/- 0.069 | 0.636 +/- 0.088 | 8/64/2, 32/32/3, 8/32/3 |
| R3 | 0.50 (0.163) | 0.763 +/- 0.010 | 0.751 +/- 0.010 | 0.761 +/- 0.010 | 0.730 +/- 0.043 | 0.718 +/- 0.031 | 0.632 +/- 0.006 | 32/64/4, 32/64/3, 8/128/2 |
| R3 | 0.75 (0.307) | 0.779 +/- 0.012 | 0.766 +/- 0.021 | 0.765 +/- 0.006 | 0.745 +/- 0.038 | 0.718 +/- 0.031 | 0.738 +/- 0.043 | 32/64/4, 64/64/3, 16/128/2 |

The joint search has the highest mean accuracy in all nine rows. Its closest rivals are uniform at the middle budget of R2 (0.806 against 0.807) and greedy at the middle budget of R3 (0.761 against 0.763). The squeeze orders end at an edge of the grid: all 27 best-order picks (9 rows, 3 seeds) have a knob at its smallest value (8 tokens, width 32 or 2 bits), against 11 of the 27 joint picks. At the middle and largest budgets, 16 of the 18 joint picks have no knob at its smallest value, for example 32 tokens, width 64 and 3 or 4 bits. All 27 joint picks use 2 to 4 bits. The seeds disagree: no row has all three seeds on one configuration, 5 rows have two seeds on the same one, and 4 rows (R2 at 0.25, all three budgets of R3) have three different picks.

The gaps are paired differences on the same test examples (the joint search minus the rule), mean over the seeds, with the 95% bootstrap interval over test examples in brackets.

| regime | budget quantile | joint - best_order | joint - greedy | joint - uniform | joint - k>d>bits |
|---|---|---|---|---|---|
| R1 | 0.25 | +0.011 [+0.007, +0.016] | +0.024 [+0.017, +0.031] | +0.025 [+0.020, +0.030] | +0.038 [+0.030, +0.046] |
| R1 | 0.50 | +0.058 [+0.051, +0.066] | +0.027 [+0.021, +0.033] | +0.037 [+0.030, +0.043] | +0.125 [+0.116, +0.133] |
| R1 | 0.75 | +0.031 [+0.025, +0.038] | +0.010 [+0.007, +0.013] | +0.049 [+0.043, +0.055] | +0.156 [+0.148, +0.165] |
| R2 | 0.25 | +0.009 [+0.003, +0.015] | +0.048 [+0.042, +0.054] | +0.039 [+0.031, +0.046] | +0.045 [+0.037, +0.053] |
| R2 | 0.50 | +0.055 [+0.047, +0.064] | +0.017 [+0.011, +0.022] | +0.002 [-0.005, +0.008] | +0.069 [+0.061, +0.077] |
| R2 | 0.75 | +0.011 [+0.007, +0.016] | +0.005 [+0.003, +0.008] | +0.058 [+0.051, +0.065] | +0.106 [+0.098, +0.114] |
| R3 | 0.25 | +0.009 [+0.005, +0.015] | +0.031 [+0.024, +0.037] | +0.078 [+0.069, +0.087] | +0.049 [+0.043, +0.057] |
| R3 | 0.50 | +0.012 [+0.006, +0.017] | +0.002 [-0.001, +0.005] | +0.033 [+0.025, +0.040] | +0.045 [+0.037, +0.053] |
| R3 | 0.75 | +0.013 [+0.008, +0.017] | +0.015 [+0.010, +0.019] | +0.034 [+0.028, +0.041] | +0.061 [+0.054, +0.069] |

![E2 frontier](results/e2_frontier.png)

The figure shows the mean test accuracy of every configuration against its cost (log axis). Dotted lines mark the three budgets, the black line is the Pareto front, and the area of a point grows with the number of tokens kept.

The joint search is ahead of the best order in all nine rows, by +0.009 to +0.058 (mean +0.023). The largest gaps are at the middle budget of R1 and R2 (+0.058 and +0.055), where the best orders reach only 0.775 and 0.752. Against the greedy walk the gap is between +0.002 and +0.048, and it includes zero at the middle budget of R3 (+0.002 [-0.001, +0.005]). Uniform ties the joint search at the middle budget of R2 (+0.002 [-0.005, +0.008]) and trails it by 0.025 to 0.078 in the other eight rows. Tokens first trails it by 0.038 to 0.156. The intervals leave out the variation between seeds.

The sensitivity table repeats the gap against the best order under other choices: other cost definitions (weights only, weights plus activations, FLOPs only), post-training rounding only (no QAT), and picks made on the mean validation accuracy of the other two seeds.

| regime | variant | q=0.25 | q=0.50 | q=0.75 |
|---|---|---|---|---|
| R1 | balanced, qat | +0.011 [+0.007, +0.016] | +0.058 [+0.051, +0.066] | +0.031 [+0.025, +0.038] |
| R1 | balanced, ptq | +0.013 [+0.008, +0.018] | +0.051 [+0.043, +0.058] | +0.074 [+0.066, +0.082] |
| R1 | weights, qat | +0.041 [+0.033, +0.049] | +0.030 [+0.025, +0.036] | +0.009 [+0.003, +0.014] |
| R1 | memory, qat | +0.011 [+0.007, +0.016] | +0.050 [+0.043, +0.057] | +0.000 [+0.000, +0.000] |
| R1 | flops, qat | +0.003 [-0.003, +0.010] | +0.070 [+0.061, +0.078] | +0.027 [+0.021, +0.033] |
| R1 | balanced, qat, picked on the other seeds | +0.010 [+0.004, +0.017] | +0.088 [+0.080, +0.097] | +0.022 [+0.017, +0.027] |
| R2 | balanced, qat | +0.009 [+0.003, +0.015] | +0.055 [+0.047, +0.064] | +0.011 [+0.007, +0.016] |
| R2 | balanced, ptq | +0.002 [-0.003, +0.007] | +0.058 [+0.049, +0.066] | +0.079 [+0.070, +0.087] |
| R2 | weights, qat | +0.016 [+0.009, +0.022] | +0.034 [+0.027, +0.040] | +0.026 [+0.019, +0.032] |
| R2 | memory, qat | +0.009 [+0.003, +0.015] | +0.040 [+0.032, +0.048] | +0.023 [+0.018, +0.028] |
| R2 | flops, qat | +0.051 [+0.044, +0.059] | +0.068 [+0.060, +0.076] | +0.044 [+0.037, +0.050] |
| R2 | balanced, qat, picked on the other seeds | -0.004 [-0.011, +0.004] | +0.032 [+0.024, +0.041] | +0.012 [+0.008, +0.017] |
| R3 | balanced, qat | +0.009 [+0.005, +0.015] | +0.012 [+0.006, +0.017] | +0.013 [+0.008, +0.017] |
| R3 | balanced, ptq | +0.027 [+0.020, +0.034] | +0.020 [+0.011, +0.028] | +0.023 [+0.016, +0.030] |
| R3 | weights, qat | +0.042 [+0.036, +0.049] | +0.015 [+0.009, +0.021] | +0.030 [+0.023, +0.037] |
| R3 | memory, qat | +0.009 [+0.005, +0.015] | +0.009 [+0.004, +0.015] | +0.014 [+0.008, +0.020] |
| R3 | flops, qat | +0.004 [-0.001, +0.008] | +0.033 [+0.026, +0.039] | +0.028 [+0.023, +0.034] |
| R3 | balanced, qat, picked on the other seeds | -0.000 [-0.007, +0.006] | +0.031 [+0.022, +0.041] | -0.025 [-0.030, -0.020] |

With post-training rounding only, the gap is above zero in 8 of 9 rows (R2 at 0.25: +0.002 [-0.003, +0.007]). For the weights, memory and FLOPs definitions it is above zero in 24 of 27 rows. The three exceptions are FLOPs at the smallest budget of R1 and of R3 (+0.003 and +0.004, intervals include zero) and memory at the largest budget of R1, where the gap is exactly zero. Picked on the other seeds, the gap is above zero in 6 of 9 rows, includes zero in 2 (R2 and R3 at 0.25) and is below zero in 1 (R3 at 0.75: -0.025 [-0.030, -0.020]).

The trade table pairs configurations whose costs differ by at most 5%, where the first has more of one knob and less of another. The difference is the mean test accuracy of the first minus the second, and the last column is the share of pairs where the first is ahead.

| regime | trade at equal cost (+-5%) | pairs | mean accuracy difference | share won by the first |
|---|---|---|---|---|
| R1 | more tokens, fewer bits | 5 | +0.053 | 1.00 |
| R1 | more tokens, narrower | 9 | -0.026 | 0.44 |
| R1 | wider, fewer bits | 0 | - | - |
| R2 | more tokens, fewer bits | 5 | +0.024 | 0.60 |
| R2 | more tokens, narrower | 9 | -0.052 | 0.11 |
| R2 | wider, fewer bits | 0 | - | - |
| R3 | more tokens, fewer bits | 5 | +0.018 | 0.80 |
| R3 | more tokens, narrower | 9 | -0.074 | 0.11 |
| R3 | wider, fewer bits | 0 | - | - |

Spending the same cost on more tokens and fewer bits wins on average in all three regimes (+0.053, +0.024 and +0.018), and spending it on more tokens and a narrower model loses (-0.026, -0.052 and -0.074). Within these pairs, width is worth more than tokens, and tokens more than bits. The pairs are few (5 and 9 per regime): the first configuration wins 0.60 to 1.00 of the fewer-bits pairs and 0.11 to 0.44 of the narrower pairs. No pair of configurations within 5% in cost has a wider model with fewer bits, so that trade is not measured.

### E3: distillation

The students have width 32 or 64 and are rounded after training. The gain is the test accuracy of the distilled student minus that of the cross-entropy student of the same configuration, mean over seeds. For each regime and number of bits the cell gives the mean gain over the student configurations, and how many configurations have a bootstrap interval above zero and below zero.

| regime | fp32 | 4 bits | 3 bits | 2 bits |
|---|---|---|---|---|
| R1 | +0.006 (4 above 0, 2 below 0, of 8) | +0.006 (4 above 0, 2 below 0, of 8) | +0.002 (4 above 0, 1 below 0, of 8) | +0.013 (5 above 0, 2 below 0, of 8) |
| R2 | +0.022 (7 above 0, 0 below 0, of 8) | +0.022 (7 above 0, 0 below 0, of 8) | +0.025 (6 above 0, 0 below 0, of 8) | +0.006 (4 above 0, 1 below 0, of 8) |
| R3 | +0.020 (7 above 0, 0 below 0, of 8) | +0.021 (7 above 0, 0 below 0, of 8) | +0.019 (6 above 0, 0 below 0, of 8) | +0.029 (7 above 0, 0 below 0, of 8) |

The mean gain is positive in every cell of the table, from +0.002 (R1, 3 bits) to +0.029 (R3, 2 bits). The table shows 96 of the 144 student rows; over all 144 (the 6-bit and 8-bit columns included), 102 have an interval above zero and 12 below, and the gain of a single row runs from -0.035 to +0.078. R1 is mixed, with 4 rows above zero and 2 below at fp32. R2 and R3 are clearer, with 7 of 8 rows above zero and none below at fp32.

The split table runs the joint search on the 48 student configurations (4 token budgets, 2 widths, 6 precisions), once with the cross-entropy students and once with the distilled ones. The cost is relative to the 64-token, width-64, fp32 student, and the budgets are the 0.25, 0.5 and 0.75 quantiles of these 48 costs. It gives the share of seeds in which both searches pick the same configuration, the picks of each seed as tokens/width/bits, and the mean test accuracy of the picks.

| regime | budget quantile | seeds with the same pick | cross-entropy picks k/d/bits, by seed | distilled picks k/d/bits, by seed | test accuracy (CE) | test accuracy (KD) |
|---|---|---|---|---|---|---|
| R1 | 0.25 | 1.00 | 16/32/6, 16/32/8, 16/32/8 | 16/32/6, 16/32/8, 16/32/8 | 0.759 | 0.741 |
| R1 | 0.50 | 0.00 | 16/32/6, 32/32/32, 16/32/32 | 32/32/32, 32/32/8, 32/32/6 | 0.780 | 0.790 |
| R1 | 0.75 | 0.67 | 32/64/4, 16/64/8, 32/64/4 | 32/64/4, 64/32/6, 32/64/4 | 0.816 | 0.823 |
| R2 | 0.25 | 0.67 | 8/32/8, 16/32/8, 16/32/8 | 8/32/8, 8/32/6, 16/32/8 | 0.772 | 0.777 |
| R2 | 0.50 | 0.67 | 8/32/8, 8/64/8, 16/32/8 | 8/32/8, 8/32/6, 16/32/8 | 0.774 | 0.777 |
| R2 | 0.75 | 0.00 | 32/64/3, 32/64/4, 16/64/6 | 32/64/4, 16/64/8, 32/64/4 | 0.794 | 0.810 |
| R3 | 0.25 | 0.00 | 8/32/4, 16/32/6, 8/32/32 | 8/32/32, 8/32/32, 8/32/8 | 0.699 | 0.724 |
| R3 | 0.50 | 0.00 | 8/64/6, 32/32/4, 8/32/32 | 8/32/32, 8/64/3, 8/64/8 | 0.740 | 0.746 |
| R3 | 0.75 | 0.67 | 32/64/4, 32/64/4, 16/64/8 | 32/64/4, 32/64/4, 16/64/6 | 0.751 | 0.772 |

Distillation changes which configuration the joint search picks. In 4 of 9 rows no seed picks the same configuration for both recipes, in 4 rows two of three do, and in one row (R1 at 0.25) all do. The mean test accuracy of the picks is higher with distilled students in 8 of 9 rows (by +0.003 to +0.025) and lower in R1 at 0.25 (-0.018). A row mixes a better student with a different configuration, so the difference is not the gain of one fixed model.

![E3 gain](results/e3_gain.png)

Each point is one student configuration (blue: fp32 weights, grey: rounded after training to 2 to 8 bits), with its 95% bootstrap interval.

### E4: cost model against latency

The 12 fp32 models (4 token budgets, 3 widths) were timed on random inputs. For each cost term, the table gives the Spearman rank correlation with the median latency and the $R^2$ of a least-squares line. At batch 1 the scalar cost reaches 0.92, and at batch 32 with 4 threads 0.96. At batch 32 with one thread it falls to 0.78, where the activation term alone reaches 0.96. The weights term is a poor predictor in every setting (0.26 to 0.64), and the bits act only through that term. At batch 1 the median latency spans 0.14 to 0.24 ms, a factor of 1.7, while the scalar cost spans a factor of 19.6 and the FLOPs a factor of 59. So the cost orders the models there but does not predict their latency ratios. A fixed cost per call would explain this, and it was not measured. The timings are fp32: no low-bit kernel is run, so nothing here shows that fewer bits make a model faster.

| batch | threads | cost term | Spearman | R^2 of linear fit |
|---|---|---|---|---|
| 1 | 1 | flops | 0.937 | 0.869 |
| 1 | 1 | activation_bytes | 0.895 | 0.756 |
| 1 | 1 | weight_bytes | 0.622 | 0.606 |
| 1 | 1 | scalar_cost | 0.923 | 0.902 |
| 32 | 1 | flops | 0.825 | 0.867 |
| 32 | 1 | activation_bytes | 0.958 | 0.973 |
| 32 | 1 | weight_bytes | 0.264 | 0.276 |
| 32 | 1 | scalar_cost | 0.783 | 0.748 |
| 32 | 4 | flops | 0.972 | 0.943 |
| 32 | 4 | activation_bytes | 0.930 | 0.835 |
| 32 | 4 | weight_bytes | 0.636 | 0.586 |
| 32 | 4 | scalar_cost | 0.958 | 0.941 |

![E4 latency](results/e4_latency.png)

## What is in the repo

- `src/vlm_budget/scene.py`, `data.py`: the scene generator, the questions with their exact answers, the splits, the patches, and the chance and question-only accuracies.
- `model.py`, `quant.py`: the transformer with its token scorer, and the fake quantization of its linear layers.
- `cost.py`, `alloc.py`: the cost formulas and the cost table of the grid, and the allocation rules (joint search, the six squeeze orders, uniform, greedy).
- `train.py`, `grid.py`, `results.py`: training by cross-entropy and by distillation, quantization-aware fine-tuning, the grid of models of one regime and seed, and the saved accuracy and per-example correctness of every model.
- `e1.py` to `e4.py`, `stats.py`, `tables.py`, `plots.py`, `report.py`, `cli.py`: the four experiment drivers, the paired bootstrap, the tables and figures, the markdown report and the command line.
- `scripts/`: one entry point per experiment, and `report.py`.
- `tests/`: 88 tests of the scene answers, the quantizer, the model, the cost formulas and the committed cost table, the allocation rules on toy tables, the statistics, the training batches, the command line and a quick end-to-end run of E1 to E4.
- `results/`: the CSV tables and PNG figures cited here, including `cost_grid.csv` (the cost terms of the 72 configurations), and `results/raw`, one JSON file (every accuracy) and one NPZ file (the correctness of every test example) per regime, seed and recipe.
- `.github/workflows/ci.yml`: ruff, the format check and pytest on Python 3.11 and 3.12.

## Reproduce

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q
```

The experiments write their tables and figures to `results/`, the raw runs to `results/raw`, and the teacher checkpoints to `runs/work`, which git ignores.

```
python scripts/e4_latency.py
python scripts/e1_single_knobs.py
python scripts/e2_allocation.py
python scripts/e3_distillation.py
python scripts/report.py
```

E2 and E3 read the cells that E1 wrote, and E3 also loads the teachers that E1 saved in `runs/work`, which are not in the repository. A rerun skips the models already saved, and `--tabulate-only` rebuilds the tables of E1 and E3 from the saved cells in `results/raw`. Every experiment script takes `--quick` (tiny sizes, output in `runs/quick`), `--regimes R1,R3`, `--seeds 0,1` and `--root`. `scripts/report.py` prints the markdown tables of this README from `results/`, or from another folder with `--root`.

The command line gives the cost of a configuration, samples of the task and the cost table of the grid. With `--write`, the grid command also saves the cost terms of the 72 configurations in a CSV file. The committed `results/cost_grid.csv` was written this way, and `scripts/e4_latency.py` writes the same file next to its tables:

```
vlm-budget cost --k 8 --d 32 --bits 4
vlm-budget sample --regime R3 --n 5
vlm-budget grid
vlm-budget grid --write results/cost_grid.csv
```

## Method notes

Scorer. A patch scores $w\,s_i + \langle \mathrm{key}(x_i), \mathrm{query}(q)\rangle / \sqrt{16}$. Here $s_i$ is the patch saliency divided by the largest saliency of its image, $q$ is the mean of the question token embeddings (padding excluded), and $w$ is a learned scalar that starts at 4. Saliency is the mean absolute colour deviation of the patch from the median colour of the image. The top $k$ patches are kept. Each kept token is multiplied by $1 + g - \mathrm{sg}(g)$, with $g$ the sigmoid of its score, which leaves the forward value at 1 and gives the scorer a gradient. The fixed-saliency control keeps the top $k$ saliencies and has no scorer; the random control draws random scores for each example.

Training. The example counts in the Setup table are requested budgets. `fit` runs `samples // batch` whole batches of 64: 1,562 batches and 99,968 examples for a model, 390 batches and 24,960 examples for a QAT or control fine-tune. A pass over the 50,000 training scenes is one random permutation cut into 781 batches, which leaves out the last 16 scenes of that permutation; a model trains for two such passes.

Quantization. Every linear layer (patch embedding, the two score projections, attention, MLP, head) rounds its weight matrix per output row. The levels are $\{-q, \dots, q\}$ with $q = 2^{b-1} - 1$, and the scale is the largest absolute weight of the row divided by $q$. Post-training quantization rounds the trained weights; QAT keeps the full-precision weights and passes the gradient through the rounding. The main allocation variant uses QAT for $b \le 4$ and post-training rounding for $b \ge 6$.

Allocation rules. Every rule returns a configuration whose cost is at most the budget; the budgets are the 0.25, 0.5 and 0.75 quantiles of the 72 grid costs.

- Joint search: the configuration with the highest validation accuracy within budget (ties go to the cheaper one). It needs every configuration built. In the main variant a regime and seed holds 72: the 12 trained models (4 token budgets times 3 widths), which are the fp32 configurations. Rounding them after training gives 24 more (6 and 8 bits), and fine-tuning them with the rounding in the loop gives 36 (2, 3 and 4 bits).
- Squeeze order: start from the largest configuration and lower the first knob of the order one step at a time until the cost fits or the knob reaches its smallest value, then the second knob, then the third. It reads no accuracy. There are six orders; "best order" is the one whose result has the highest validation accuracy.
- Uniform: the same relative position $u$ on the value ladder of every knob, rounded to a grid value, with the largest $u$ (21 steps from 0 to 1) whose configuration fits.
- Greedy: from the largest configuration, repeatedly take the single-knob step down whose result has the highest validation accuracy.

Statistics. Configurations are chosen on the 2,000 validation examples and reported on the 4,000 test examples. A gap is the mean over seeds of the paired accuracy difference on the same test examples. Its interval is the 2.5 and 97.5 percentiles of 2,000 bootstrap resamples of the test examples, drawn within each seed. The interval leaves out the variation between seeds; the per-seed gaps are in `results/e2_gaps.csv`. In the variant picked on the other seeds, the rules of one seed read the mean validation accuracy of the other two seeds, so a pick cannot use the lucky or unlucky runs of its own seed.

Distillation. The teacher is the model with 64 tokens, width 128 and fp32 weights of the same regime and seed. A student of that seed trains on the same scenes with the loss $(1-w)\,\mathrm{CE} + w\,T^2\,\mathrm{KL}$ against the teacher's logits, where $w = 0.5$ and $T = 1$. The pilot seed (100) compared $w \in \{0.2, 0.5\}$ and $T \in \{1, 2\}$ on the validation accuracy of three students (8 tokens at width 32, 32 at width 64, 64 at width 32). The mean was 0.738 for plain cross-entropy, 0.703 for $(0.5, 2)$, 0.752 for $(0.5, 1)$, 0.718 for $(0.2, 2)$ and 0.726 for $(0.2, 1)$. These five means are copied from the pilot log: the pilot runs are not in `results/` and no script of the repository reruns them. A configuration's gain is the test accuracy of its distilled student minus that of its cross-entropy student at the same precision (rounded after training), averaged over the seeds, with a paired bootstrap of 500 resamples of the test examples drawn within each seed. Allocation on the 48 student configurations of each recipe gives the split table.

Latency. The 12 fp32 models (4 token budgets, 3 widths) run on random inputs after 20 warm-up calls. The table uses the median of 100 timed calls at batch 1 with 1 thread, and at batch 32 with 1 and with 4 threads. For each cost term it gives the Spearman rank correlation with the median latency and the $R^2$ of a least-squares line of latency on the term. `e4_latency.csv` records the load average at the time of each setting.

Pilot choices. A few settings were fixed on a separate pilot seed (100) from validation accuracy only, and the pilot runs are not part of the results. They are the ring in place of a disc, the brightness of the clutter, and the saliency term in the score (a scorer that saw only the question stayed far below the fixed saliency). They also include no exploration noise on the scores, sine-cosine position features as the initial position embedding, the learning rate rule, and the distillation weight and temperature.

## Limits

- The task is synthetic (32 x 32 scenes of three shapes in four colours) and the models are tiny: two blocks, widths 32 to 128, and a requested budget of 100,000 training examples each (99,968 processed, whole batches only). None is trained to convergence and training is noisy: in R2 with seed 0 and width 32, the fp32 model with 8 tokens scores 0.804 and the one with 16 tokens 0.682 (`results/raw/R2_s0_ce.json`). The learning rate rule and the distillation settings were fixed on a pilot seed.
- Precision is simulated: weights are rounded and activations stay fp32. No low-bit kernel is run, so the bits enter the cost by the formula only. E4 times fp32 models only, and its timings carry the noise of other jobs running at the same time (the load average of each setting is in `e4_latency.csv`).
- Three seeds per regime. The bootstrap intervals cover the 4,000 test examples of each seed and leave out the variation between seeds, which is large for the narrow models (see the spreads in the tables); the per-seed gaps are in `results/e2_gaps.csv`. A search over trained models also profits from lucky runs, which the variant picked on the other seeds in the sensitivity table checks.
- The joint search is an oracle: it needs all 72 configurations of a regime and seed built, and it picks on 2,000 validation examples, so a near tie can go to a configuration that is worse on the test split. Every rule picks within the budget and the picks do not spend the same cost (the joint pick and the best-order pick differ in cost in 24 of the 27 regime, budget and seed pairs), so the comparison is under a shared budget and not at matched cost.
- The recipes are not equally trained. A QAT model is fine-tuned on 24,960 more examples (25,000 requested) than the fp32 and post-training models saw; the control row of the bits table measures this at one configuration, and the post-training variant of E2 removes it. E3 covers widths 32 and 64 only and rounds after training without fine-tuning.
- The learned scorer scores below the fixed patch saliency at every token budget (controls table), and the saliency is not charged in the cost. The configurations with fewer than 64 tokens are therefore built on a selector that is weaker than a free one, and a better selector could change the trade between tokens and the other knobs.

## License

Apache 2.0, see `LICENSE`.
