# Criteo Uplift replication

Individual AI Project for 20595 Business Analytics. I compared two ways of using Codex to analyze the Criteo Uplift v2.1 dataset. I approved the guided workflow stage by stage, then ran a separate autonomous analysis. Both estimated how assignment to advertising treatment affected visits and conversions in the released sample.

## Repository structure

| File | What's inside |
| --- | --- |
| [code/workflow.py](code/workflow.py) | The complete guided Python workflow, from the balance check to the ITT estimates, adjusted regression, subgroup analysis, and report. |
| [code/autonomous.py](code/autonomous.py) | The complete autonomous Python workflow, from input validation through the subgroup analysis and report. |
| [code/review.R](code/review.R) | The RStudio review code recovered from the project chat. It checks balance and recomputes the unadjusted headline estimates from the imported CSV. |
| [results/guided.md](results/guided.md) and [results/autonomous.md](results/autonomous.md) | Separate summaries of the guided and autonomous results. |
| [AGENTS.md](AGENTS.md) | The instructions and guardrails given to the analysis agent, including how to handle data, validate results, and report findings. |
| [mistakes.md](mistakes.md) | The error analysis, including what went wrong, how I detected it, and what I changed. |
| [REFLECTION.md](REFLECTION.md) | My reflection on what I did, what I learned, and how I would use an agent next time. |
| [data/data_README.md](data/data_README.md) | The dataset guide, including the source and column definitions. |

## Results at a glance

Both Python workflows and my RStudio review agreed on the unadjusted headline estimates.

| Outcome | Effect in percentage points | 95% confidence interval | Relative lift |
| --- | ---: | ---: | ---: |
| Visits | +1.034 | +1.006 to +1.063 | +27.1% |
| Conversions | +0.115 | +0.108 to +0.122 | +59.4% |

The consolidated Python scripts were rerun on all 13,979,592 users. The balance, headline, and adjusted estimates matched the saved outputs, and the two reruns agreed on the 16 tested subgroup interactions and their Holm decisions. The original guided subgroup CSV was unavailable. The guided summary identifies which subgroup claims come from the historical report. The RStudio check covered the unadjusted headline estimates.

## Reproduce the analysis

The local project includes the original CSV at `data/raw/criteo-uplift-v2.1.csv`. If your checkout does not include it, download the dataset using the [data guide](data/data_README.md) and place the unmodified CSV there.

Use Python 3.12. From the repository root, run:

```sh
python -m pip install numpy==2.3.5 pandas==3.0.1
python code/workflow.py
python code/autonomous.py
```

The scripts write fresh outputs to `results/workflow/` and `results/autonomous/`. Use an empty output directory for each full run. To review the guided workflow stage by stage, run `python code/workflow.py --stage STAGE` in this order: `balance`, `itt`, `regression`, `heterogeneity`, `report`.

For the R review, import the CSV into RStudio as `criteo.uplift.v2.1` and run `source("code/review.R")` from the repository root.
