# Guided workflow results

I approved the Python workflow one stage at a time. This summary uses its saved balance, ITT, and adjusted-regression tables.

The analysis kept all 13,979,592 users. It compared users by assigned treatment without conditioning on exposure. Visit was the primary outcome and conversion was secondary. The balance check passed the absolute standardized mean difference threshold of 0.1. Seven features exceeded the 0.02 review threshold.

## Headline estimates

| Outcome | Treated events / users | Control events / users | ITT effect, pp [95% CI] | Relative lift, % [95% CI] | Adjusted effect, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visit | 576,824 / 11,882,655 | 80,105 / 2,096,937 | 1.034 [1.006, 1.063] | 27.1 [26.2, 28.0] | 0.698 [0.673, 0.723] |
| Conversion | 36,711 / 11,882,655 | 4,063 / 2,096,937 | 0.115 [0.108, 0.122] | 59.4 [54.4, 64.7] | 0.092 [0.085, 0.098] |

Effects are in percentage points (pp). Adjusted estimates use an OLS linear probability model with all 12 anonymized features and HC1 standard errors. Adjustment reduced both headline estimates. All displayed headline intervals exclude zero.

The largest absolute standardized mean difference was 0.04884 for `f3`.

## Subgroup results

The guided report recorded eight usable median splits per outcome under the rule adopted after inspecting the features. It reported that all eight survived their outcome-specific Holm correction. Features f3, f5, f8, and f11 had empty upper groups and were excluded from subgroup testing. The earlier saved f8 stop diagnostic documented an incomplete run. The final guided subgroup CSV was unavailable, so the final guided subgroup claims are reported here as historical findings.

## Interpretation

The estimates describe the released privacy-subsampled data. A causal interpretation depends on the random-assignment premise. The features are anonymized, and the subgroup results do not identify actionable customer segments.

Producers are the [guided Python script](../code/workflow.py). The [RStudio review](../code/review.R) checked the unadjusted headline results separately.
