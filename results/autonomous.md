# Autonomous agent results

Codex ran the Python stages independently of the guided workflow's estimates. This summary uses its saved validation, balance, ITT, regression, and heterogeneity outputs.

The analysis kept all 13,979,592 users. It compared users by assigned treatment without conditioning on exposure. Visit was the primary outcome and conversion was secondary. The balance check passed the absolute standardized mean difference threshold of 0.1. Seven features exceeded the 0.02 review threshold.

## Headline estimates

| Outcome | Treated events / users | Control events / users | ITT effect, pp [95% CI] | Relative lift, % [95% CI] | Adjusted effect, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visit | 576,824 / 11,882,655 | 80,105 / 2,096,937 | 1.034 [1.006, 1.063] | 27.1 [26.2, 28.0] | 0.698 [0.673, 0.723] |
| Conversion | 36,711 / 11,882,655 | 4,063 / 2,096,937 | 0.115 [0.108, 0.122] | 59.4 [54.4, 64.7] | 0.092 [0.085, 0.098] |

Effects are in percentage points (pp). Adjusted estimates use an OLS linear probability model with all 12 anonymized features and HC1 standard errors. Adjustment reduced both headline estimates. All displayed headline intervals exclude zero.

## Subgroup results

The exact median rule placed ties in the lower group. Features f3, f5, f8, and f11 had empty upper groups. The post-inspection amendment left eight tests per outcome and retained all users. All eight passed their outcome-specific Holm correction.

| Feature | Visit interaction, pp [95% CI] | Conversion interaction, pp [95% CI] |
| --- | ---: | ---: |
| f0 | -1.708 [-1.765, -1.651] | -0.198 [-0.211, -0.184] |
| f1 | 8.514 [7.951, 9.077] | 0.788 [0.539, 1.036] |
| f2 | 2.003 [1.944, 2.062] | 0.231 [0.217, 0.245] |
| f4 | 3.663 [3.339, 3.988] | 1.511 [1.373, 1.648] |
| f6 | -1.566 [-1.623, -1.508] | -0.147 [-0.160, -0.134] |
| f7 | 5.176 [4.964, 5.388] | 0.610 [0.535, 0.686] |
| f9 | 3.480 [3.355, 3.606] | 0.463 [0.431, 0.495] |
| f10 | 3.663 [3.339, 3.988] | 1.511 [1.373, 1.648] |

The interaction is the high-group ITT effect minus the low-group ITT effect. The displayed intervals are pointwise. Five extreme visit p-values underflowed in floating point and were reported as adjusted bounds below 1e-300.

## Interpretation

The headline effects agreed with the guided workflow and the RStudio count-based check. The released privacy-subsampled data cannot recover campaign effects for the original population. The subgroup results depend on the post-inspection split rule.

Producers are the [autonomous Python script](../code/autonomous.py).
