# Mistakes, limitations, and lessons

This is what went wrong, how I noticed it, and what I’d do differently. I’ve also included one gap in what I could verify from the files I recovered.

#### 1. Relying on an outdated reading of the plan

**What went wrong:** At one point in the guided run, Codex told me it was blocked because it was working from an earlier reading of the analysis plan.

**How detected:** I asked it to reread the plan. The information it needed was already there.

**Consequence:** I had to step in to get the work moving again. The analysis hadn’t started, so the delay didn’t affect the estimates.

**Correction and lesson:** Rereading the plan resolved the issue. Next time, I’d make that check part of each stage.

**Rule added:** Reread the current plan and any amendments before starting each analysis stage.

#### 2. Sign-dependent stopping rule

**What went wrong:** The original guided (workflow) Python script could stop after saving a valid negative estimate.

**How detected:** The choice log mentioned the R rule, and I found both stops in the code. The included R code is the chat reconstruction of the RStudio check and retains the historical sign-dependent stop.

**Consequence:** A valid negative estimate could make a successful calculation look like a failure. I found no evidence that either stop was triggered or changed the reported results.

**Correction and lesson:** The code/workflow.py now completes when it gets a valid negative estimate. If an effect surprises me, I’ll check it the same way whether it’s positive or negative.

**Rule added:** Base stopping decisions on data validity and computational checks. Give estimates in either direction the same scrutiny.

#### 3. P-value underflow required a reporting correction

**What went wrong:** In the autonomous run, some p-values were too small for floating-point arithmetic to represent and appeared as zero.

**How detected:** The autonomous choice log records the underflow and how the final step was rerun with flags and bounds such as `<1e-300`.

**Consequence:** A reader could take zero literally. The estimates, confidence intervals, and Holm decisions stayed the same. The guided workflow had already accounted for underflow in its reporting.

**Correction and lesson:** The autonomous output now flags underflow and gives a bound. I’d check the way extreme values are displayed as well as how they’re calculated.

**Rule added:** Check extreme p-values for underflow and report an appropriate bound when it occurs.

#### 4. Excessive verbosity and weak prioritization

**What went wrong:** The agent often gave me long updates when I needed a short explanation of what it had found or what decision came next.

**How detected:** I kept having to dig through the output to find the point that needed my attention. The repeated median-split restarts also took time.

**Consequence:** It took me longer to review the work, and it was easier to miss an important decision in the middle of routine detail.

**Correction and lesson:** I asked for shorter updates focused on the finding, the evidence, and any decision I needed to make. The logs can hold the detail I might need later.

**Rule added:** Keep updates concise, stick to the planned analyses, and explain why any proposed extra check is needed.

