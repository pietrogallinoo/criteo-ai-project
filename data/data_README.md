# Dataset: criteo/criteo-uplift

Source: Hugging Face dataset card for criteo/criteo-uplift (Criteo AI Lab). Licence: CC BY-NC-SA 4.0. Format: CSV, comma-separated, about 297 MB compressed.

## What the data is

Data assembled from several incrementality tests. An incrementality test is a randomised trial in which a random part of the population is prevented from being targeted by advertising. One row is one user. Per the card, the data was sub-sampled non-uniformly for privacy, so the original incrementality level cannot be deduced from it. Feature names are anonymised and their values were randomly projected, so the original features cannot be recovered.

## Columns

|Column|Type|Meaning (source wording in quotes)|Units|
|-|-|-|-|
|f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11|float|"feature values (dense, float)". Anonymised and randomly projected. Meaning unknown and not recoverable. Do not interpret.|none known|
|treatment|binary 0/1|"treatment group (1 = treated, 0 = control)". Assigned by randomisation.|none|
|conversion|binary 0/1|"whether a conversion occured for this user (binary, label)". Outcome.|none|
|visit|binary 0/1|"whether a visit occured for this user (binary, label)". Outcome.|none|
|exposure|binary 0/1|"treatment effect, whether the user has been effectively exposed (binary)". Measured after treatment assignment.|none|

The card does not define "conversion" or "visit" beyond the lines above (for example, which site or what time window). Do not add a definition.

## Figures stated by the source (claims to verify, not inputs)

* Rows: 13,979,592
* Average visit rate: 0.046992
* Average conversion rate: 0.00292
* Treatment ratio: 0.85

## Known inconsistencies in the source card (open until the computed statistics settle them)

* The card's description says "25M rows", but its key figures say 13,979,592 rows.
* The card's description says "11 features", but it lists f0 to f11, which is 12.
Report what the file contains. Do not choose between the card's statements.

## Known traps

* exposure is measured after treatment. It must never be used as a control, filter or comparison group. Only intention-to-treat comparisons (treatment 1 versus 0, as assigned) are valid.
* conversion is rare (about 0.3% per the card). Always report absolute differences in percentage points, not only relative lift or significance.
* f0 to f11 have no known meaning. Never describe them as age, income, region or anything else.
* No personal data is in this dataset.

## Computed statistics

Not yet computed. A later step will add a table here, produced by a script in src/ and written to results/, with the script name and model name.

