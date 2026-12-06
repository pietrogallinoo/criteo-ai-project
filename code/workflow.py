"""Guided Criteo analysis, from balance checks through the results report."""

from argparse import ArgumentParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/raw/criteo-uplift-v2.1.csv"



def balance_stage(source_csv, output_dir):
    """Step 1 only: streaming feature balance by assigned treatment group."""

    from pathlib import Path
    import csv
    import platform
    import sys

    import numpy as np
    import pandas as pd


    SOURCE = source_csv
    OUTPUT = output_dir / "01_balance.csv"
    FEATURES = [f"f{i}" for i in range(12)]
    COLUMNS = ["treatment", *FEATURES]
    CHUNK_ROWS = 100_000
    MODEL_NAME = "Codex (GPT-6)"
    MODEL_VERSION = "Exact model release/version unavailable in session metadata"


    def main():
        if OUTPUT.exists():
            raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
        # Deterministic aggregation; no random draws or sampling are performed.
        np.random.seed(0)
        n = np.zeros(2, dtype=np.int64)
        means = np.zeros((2, len(FEATURES)), dtype=np.float64)
        m2 = np.zeros_like(means)
        missing = np.zeros(len(FEATURES), dtype=np.int64)
        nonfinite = np.zeros(len(FEATURES), dtype=np.int64)
        total = 0
        invalid_treatment = 0
        print(f"Producer: {Path(__file__).name}; model: {MODEL_NAME}; {MODEL_VERSION}", flush=True)
        print("Only treatment and feature columns are loaded. No exclusions, filters, merges, or drops.", flush=True)

        for frame in pd.read_csv(
            SOURCE, usecols=COLUMNS, dtype={c: "float64" for c in COLUMNS},
            chunksize=CHUNK_ROWS, on_bad_lines="error",
        ):
            total += len(frame)
            treatment = frame["treatment"].to_numpy(copy=False)
            values = frame[FEATURES].to_numpy(dtype=np.float64)
            absent = np.isnan(values)
            infinite = np.isinf(values)
            missing += absent.sum(axis=0)
            nonfinite += infinite.sum(axis=0)
            valid_treatment = (treatment == 0) | (treatment == 1)
            invalid_treatment += int((~valid_treatment).sum())

            # Group masks partition assignment groups for their requested summaries;
            # they do not exclude observations from the analysis sample.
            # If validation fails anywhere, no partial-data estimates are reported.
            if invalid_treatment or missing.any() or nonfinite.any():
                continue
            for group in (0, 1):
                group_values = values[treatment == group]
                chunk_n = len(group_values)
                if not chunk_n:
                    continue
                chunk_mean = group_values.mean(axis=0)
                deviations = group_values - chunk_mean
                chunk_m2 = np.einsum("ij,ij->j", deviations, deviations)
                combined_n = int(n[group]) + chunk_n
                delta = chunk_mean - means[group]
                m2[group] += chunk_m2 + delta**2 * (int(n[group]) * chunk_n / combined_n)
                means[group] += delta * (chunk_n / combined_n)
                n[group] = combined_n

        print(f"Total row count at load (stream completed): {total}", flush=True)
        print(f"Invalid or missing treatment values: {invalid_treatment}", flush=True)
        for feature, count, bad in zip(FEATURES, missing, nonfinite):
            print(f"{feature}: missing={int(count)}, infinite={int(bad)}", flush=True)
        if invalid_treatment or missing.any() or nonfinite.any():
            raise ValueError("Validation failed. No imputation, exclusion, or partial-sample results; stop.")
        if total != int(n.sum()) or (n < 2).any():
            raise ValueError("Group counts do not reconcile or sample variances are undefined; stop.")

        print(f"Control users: {n[0]}; treated users: {n[1]}; share treated: {n[1] / total:.17g}", flush=True)
        variance = m2 / (n[:, None] - 1)
        sd = np.sqrt(variance)
        denominator = np.sqrt(variance.mean(axis=0))
        if not np.isfinite(denominator).all() or (denominator == 0).any():
            raise ValueError("Undefined SMD denominator; stop without inventing an SMD.")
        smd = (means[1] - means[0]) / denominator
        if not np.isfinite(smd).all():
            raise ValueError("Nonfinite SMD; stop.")

        fields = [
            "feature", "treated_mean", "control_mean", "treated_sd", "control_sd",
            "treated_n", "control_n", "smd", "absolute_smd", "flag",
            "missing_n", "infinite_n", "total_n", "treated_share",
            "flag_above_002", "balance_fail_above_01", "review_threshold", "failure_threshold",
            "producer_script", "model_name", "model_version", "python_version",
            "numpy_version", "pandas_version", "chunk_rows", "random_seed",
        ]
        with OUTPUT.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for i, feature in enumerate(FEATURES):
                absolute = abs(float(smd[i]))
                fail = absolute > 0.1
                review = absolute > 0.02
                writer.writerow(dict(
                    feature=feature, treated_mean=means[1, i], control_mean=means[0, i],
                    treated_sd=sd[1, i], control_sd=sd[0, i], treated_n=int(n[1]),
                    control_n=int(n[0]), smd=smd[i], absolute_smd=absolute,
                    flag="fail" if fail else "review" if review else "ok",
                    missing_n=int(missing[i]), infinite_n=int(nonfinite[i]),
                    total_n=total, treated_share=n[1] / total,
                    flag_above_002=review, balance_fail_above_01=fail,
                    review_threshold=0.02, failure_threshold=0.1,
                    producer_script="code/workflow.py", model_name=MODEL_NAME,
                    model_version=MODEL_VERSION, python_version=platform.python_version(),
                    numpy_version=np.__version__, pandas_version=pd.__version__,
                    chunk_rows=CHUNK_ROWS, random_seed=0,
                ))
        print(f"Saved {OUTPUT}", flush=True)
        print("BALANCE FAIL: stop before further analyses." if (np.abs(smd) > 0.1).any()
              else "BALANCE PASS.", flush=True)
        return 2 if (np.abs(smd) > 0.1).any() else 0

    return main()


def itt_stage(source_csv, output_dir):
    """Step 2: assigned-treatment ITT from complete streaming binary counts."""

    from pathlib import Path
    import csv
    import math
    import platform
    import sys

    import numpy as np
    import pandas as pd


    SOURCE = source_csv
    BALANCE = output_dir / "01_balance.csv"
    OUTPUT = output_dir / "02_itt.csv"
    OUTCOMES = ["visit", "conversion"]
    COLUMNS = ["treatment", *OUTCOMES]
    CHUNK_ROWS = 100_000
    Z = 1.96
    MODEL = "Codex (GPT-6)"
    VERSION = "Exact model release/version unavailable in session metadata"


    def check_balance():
        with BALANCE.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 12 or {r["feature"] for r in rows} != {f"f{i}" for i in range(12)}:
            raise ValueError("Missing or incomplete prerequisite balance table; stop.")
        absolute = [float(r["absolute_smd"]) for r in rows]
        if any(not math.isfinite(v) or v > 0.1 or v < 0 for v in absolute):
            raise ValueError("Balance prerequisite failed or is invalid; stop.")
        counts = {(int(r["control_n"]), int(r["treated_n"])) for r in rows}
        if len(counts) != 1:
            raise ValueError("Inconsistent prerequisite group counts; stop.")
        return next(iter(counts))


    def main():
        if OUTPUT.exists():
            raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
        expected_counts = check_balance()
        np.random.seed(0)  # No random draws are used.
        n = np.zeros(2, dtype=np.int64)
        events = np.zeros((2, len(OUTCOMES)), dtype=np.int64)
        missing = np.zeros(len(COLUMNS), dtype=np.int64)
        invalid = np.zeros(len(COLUMNS), dtype=np.int64)
        total = 0
        print(f"Producer: code/workflow.py; model: {MODEL}; {VERSION}", flush=True)
        print("Balance prerequisite: PASS. Loading only treatment, visit, conversion.", flush=True)
        print("All rows retained; no filters, merges, drops, weighting, or sampling.", flush=True)
        for frame in pd.read_csv(
            SOURCE, usecols=COLUMNS, dtype={c: "float64" for c in COLUMNS},
            chunksize=CHUNK_ROWS, on_bad_lines="error",
        ):
            total += len(frame)
            values = frame[COLUMNS].to_numpy(dtype=np.float64)
            absent = np.isnan(values)
            valid = (values == 0) | (values == 1)
            missing += absent.sum(axis=0)
            invalid += ((~valid) & (~absent)).sum(axis=0)
            if missing.any() or invalid.any():
                continue  # Finish validation counts; never report partial-sample estimates.
            for group in (0, 1):
                mask = values[:, 0] == group
                n[group] += int(mask.sum())
                events[group] += values[mask, 1:].sum(axis=0, dtype=np.int64)

        print(f"Total row count at load (stream completed): {total}", flush=True)
        for i, column in enumerate(COLUMNS):
            print(f"{column}: missing={int(missing[i])}, nonbinary/nonfinite={int(invalid[i])}", flush=True)
        if missing.any() or invalid.any():
            raise ValueError("Binary/nonmissing validation failed; no exclusions or estimates; stop.")
        print("Binary/nonmissing checks: PASS", flush=True)
        if tuple(map(int, n)) != expected_counts or int(n.sum()) != total or (n <= 0).any():
            raise ValueError("Group counts do not reconcile with total and step 1; stop.")

        for i, outcome in enumerate(OUTCOMES):
            print(f"{outcome}: treated users={n[1]}, treated events={events[1, i]}, "
                  f"control users={n[0]}, control events={events[0, i]}", flush=True)
        if (events == 0).any():
            raise ValueError("Zero event count: prescribed log-rate-ratio interval undefined; stop.")

        rows = []
        for i, outcome in enumerate(OUTCOMES):
            nt, nc = int(n[1]), int(n[0])
            et, ec = int(events[1, i]), int(events[0, i])
            pt, pc = et / nt, ec / nc
            effect = 100 * (pt - pc)
            se = 100 * math.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)
            lo, hi = effect - Z * se, effect + Z * se
            log_ratio = math.log(pt / pc)
            log_se = math.sqrt((1 - pt) / et + (1 - pc) / ec)
            lift = 100 * (pt / pc - 1)
            lift_lo = 100 * math.expm1(log_ratio - Z * log_se)
            lift_hi = 100 * math.expm1(log_ratio + Z * log_se)
            if not all(map(math.isfinite, [effect, se, lo, hi, lift, lift_lo, lift_hi])):
                raise ValueError("Nonfinite estimate or interval; stop.")
            rows.append(dict(
                outcome=outcome, treated_n=nt, control_n=nc, treated_events=et,
                control_events=ec, treated_rate_pct=100 * pt, control_rate_pct=100 * pc,
                effect_pp=effect, ci_low_pp=lo, ci_high_pp=hi, relative_lift_pct=lift,
                lift_ci_low_pct=lift_lo, lift_ci_high_pct=lift_hi,
                treated_rate=pt, control_rate=pc, se_pp=se,
                log_rate_ratio=log_ratio, log_rate_ratio_se=log_se,
                effect_ci_includes_zero=lo <= 0 <= hi,
                lift_ci_includes_zero=lift_lo <= 0 <= lift_hi,
                total_n=total,
                treatment_missing_n=int(missing[0]), treatment_invalid_n=int(invalid[0]),
                outcome_missing_n=int(missing[i + 1]), outcome_invalid_n=int(invalid[i + 1]),
                balance_precondition_pass=True, critical_value=Z,
                effect_ci_method="unpooled binomial normal", lift_ci_method="log rate ratio",
                producer_script="code/workflow.py", model_name=MODEL, model_version=VERSION,
                python_version=platform.python_version(), numpy_version=np.__version__,
                pandas_version=pd.__version__, chunk_rows=CHUNK_ROWS, random_seed=0,
            ))
        with OUTPUT.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(f"{row['outcome']}: treated rate={row['treated_rate_pct']:.4f}%; "
                  f"control rate={row['control_rate_pct']:.4f}%; "
                  f"ITT={row['effect_pp']:.3f} pp "
                  f"(95% CI {row['ci_low_pp']:.3f}, {row['ci_high_pp']:.3f}); "
                  f"lift={row['relative_lift_pct']:.1f}% "
                  f"(95% CI {row['lift_ci_low_pct']:.1f}%, {row['lift_ci_high_pct']:.1f}%). "
                  f"Effect CI includes zero: {row['effect_ci_includes_zero']}; "
                  f"lift CI includes zero: {row['lift_ci_includes_zero']}", flush=True)
        print(f"Saved {OUTPUT}. Stage complete.", flush=True)
        return 0

    return main()


def regression_stage(source_csv, output_dir):
    """Step 3 only: streaming OLS/HC1 and joint-influence relative lifts."""

    from pathlib import Path
    import csv
    import math
    import os
    import platform
    import sys

    # Small cross-products do not benefit from many BLAS worker threads.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    import numpy as np
    import pandas as pd

    SOURCE = source_csv
    OUTPUT = output_dir / "03_regression_itt.csv"
    FEATURES = [f"f{i}" for i in range(12)]
    OUTCOMES = ["visit", "conversion"]
    COLUMNS = ["treatment", *OUTCOMES, *FEATURES]
    CHUNK_ROWS = 100_000
    Z = 1.96
    MODEL = "Codex (GPT-6)"
    VERSION = "Exact model release/version unavailable in session metadata"


    def read_table(path):
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))


    def prerequisites():
        balance = read_table(output_dir / "01_balance.csv")
        if len(balance) != 12 or {r["feature"] for r in balance} != set(FEATURES):
            raise ValueError("Incomplete balance prerequisite.")
        if any(not math.isfinite(float(r["absolute_smd"])) or
               not 0 <= float(r["absolute_smd"]) <= 0.1 for r in balance):
            raise ValueError("Balance prerequisite failed.")
        prior = read_table(output_dir / "02_itt.csv")
        if len(prior) != 2 or {r["outcome"] for r in prior} != set(OUTCOMES):
            raise ValueError("Incomplete step 2 prerequisite.")
        prior = {r["outcome"]: r for r in prior}
        counts = {(int(r["control_n"]), int(r["treated_n"])) for r in [*balance, *prior.values()]}
        if len(counts) != 1:
            raise ValueError("Prerequisite counts disagree.")
        nc, nt = next(iter(counts))
        centers, scales = [], []
        for feature in FEATURES:
            r = next(r for r in balance if r["feature"] == feature)
            mc, mt = float(r["control_mean"]), float(r["treated_mean"])
            center = (nc * mc + nt * mt) / (nc + nt)
            ss = ((nc - 1) * float(r["control_sd"])**2 +
                  (nt - 1) * float(r["treated_sd"])**2 +
                  nc * (mc - center)**2 + nt * (mt - center)**2)
            centers.append(center)
            scales.append(math.sqrt(ss / (nc + nt - 1)))
        centers, scales = np.array(centers), np.array(scales)
        if not np.isfinite(centers).all() or not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Cannot form a full-rank numerically scaled design.")
        return prior, np.array([nc, nt], dtype=np.int64), centers, scales


    def chunks(centers, scales):
        for frame in pd.read_csv(SOURCE, usecols=COLUMNS, dtype="float64",
                                 chunksize=CHUNK_ROWS, on_bad_lines="error"):
            values = frame[COLUMNS].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError("Missing/nonfinite required values: stop; no rows excluded.")
            if not np.isin(values[:, :3], [0.0, 1.0]).all():
                raise ValueError("Nonbinary assignment/outcome: stop; no rows excluded.")
            x = np.empty((len(values), 14), dtype=np.float64)
            x[:, 0] = 1
            x[:, 1] = values[:, 0]
            x[:, 2:] = (values[:, 3:] - centers) / scales
            yield x, values[:, 1:3]


    def count_chunk(x, y, counts, events):
        for group in (0, 1):
            mask = x[:, 1] == group
            counts[group] += int(mask.sum())
            events[group] += y[mask].sum(axis=0, dtype=np.int64)


    def require_counts(counts, events, expected, prior):
        if not np.array_equal(counts, expected):
            raise ValueError("Group counts differ from prior steps.")
        for i, outcome in enumerate(OUTCOMES):
            r = prior[outcome]
            if events[0, i] != int(r["control_events"]) or events[1, i] != int(r["treated_events"]):
                raise ValueError("Outcome event counts differ from step 2.")
        if (events[0] == 0).any():
            raise ValueError("Control mean zero: relative lift undefined; stop.")


    def solve_model(xtx, xty):
        condition = float(np.linalg.cond(xtx))
        if not math.isfinite(condition) or condition > 1 / math.sqrt(np.finfo(float).eps):
            raise ValueError("Numerically unstable or singular model: stop, do not remove controls.")
        np.linalg.cholesky(xtx)
        beta = np.linalg.solve(xtx, xty)
        inverse = np.linalg.solve(xtx, np.eye(len(xtx)))
        if not np.allclose(xtx @ beta, xty, rtol=1e-10, atol=1e-8):
            raise ValueError("Normal-equation residual check failed.")
        return beta, inverse, condition


    def main():
        if OUTPUT.exists():
            raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
        prior, expected, centers, scales = prerequisites()
        signature = (SOURCE.stat().st_size, SOURCE.stat().st_mtime_ns)
        np.random.seed(0)  # No random draws.
        print(f"Producer: code/workflow.py; model: {MODEL}; {VERSION}", flush=True)
        print("Prior results verified. Only assignment, outcomes, and specified controls loaded.", flush=True)
        print("All rows retained; no filters, merges, drops, weighting, or sampling.", flush=True)
        xtx, xty = np.zeros((14, 14)), np.zeros((14, 2))
        counts, events = np.zeros(2, dtype=np.int64), np.zeros((2, 2), dtype=np.int64)
        for x, y in chunks(centers, scales):
            xtx += x.T @ x
            xty += x.T @ y
            count_chunk(x, y, counts, events)
        n = int(counts.sum())
        print(f"Total row count at load (first stream completed): {n}", flush=True)
        print("Required-value checks: PASS (finite features; binary nonmissing assignment/outcomes).", flush=True)
        require_counts(counts, events, expected, prior)
        pc = events[0] / counts[0]
        models = {}
        for name, k in [("treatment_only", 2), ("adjusted", 14)]:
            beta, inverse, condition = solve_model(xtx[:k, :k], xty[:k])
            models[name] = dict(k=k, beta=beta, inverse=inverse, condition=condition,
                                aa=np.zeros(2), ad=np.zeros(2), dd=np.zeros(2),
                                ratio_ss=np.zeros(2), score=np.zeros((k, 2)))
        # Alternative algebra for the adjusted slope (Frisch-Waugh-Lovell).
        nuisance = [0, *range(2, 14)]
        gamma = np.linalg.solve(xtx[np.ix_(nuisance, nuisance)], xtx[nuisance, 1])
        residual_t_ss = xtx[1, 1] - xtx[1, nuisance] @ gamma
        fwl = (xty[1] - gamma @ xty[nuisance]) / residual_t_ss
        if not np.allclose(fwl, models["adjusted"]["beta"][1], rtol=1e-10, atol=1e-12):
            raise ValueError("FWL coefficient check failed.")
        for i, outcome in enumerate(OUTCOMES):
            if not math.isclose(100 * models["treatment_only"]["beta"][1, i],
                                float(prior[outcome]["effect_pp"]), rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("Unadjusted coefficient differs from step 2.")
        print("OLS solutions ready; beginning second pass for HC1 and lift covariance.", flush=True)
        counts2, events2 = np.zeros_like(counts), np.zeros_like(events)
        for x, y in chunks(centers, scales):
            count_chunk(x, y, counts2, events2)
            d = (x[:, 1] == 0)[:, None] * (y - pc) / counts[0]
            for model in models.values():
                design = x[:, :model["k"]]
                residual = y - design @ model["beta"]
                a = (design @ model["inverse"][:, 1])[:, None] * residual
                ratio = a / pc - d * model["beta"][1] / pc**2
                model["aa"] += np.einsum("ij,ij->j", a, a)
                model["ad"] += np.einsum("ij,ij->j", a, d)
                model["dd"] += np.einsum("ij,ij->j", d, d)
                model["ratio_ss"] += np.einsum("ij,ij->j", ratio, ratio)
                model["score"] += design.T @ residual
        require_counts(counts2, events2, expected, prior)
        if signature != (SOURCE.stat().st_size, SOURCE.stat().st_mtime_ns):
            raise ValueError("Raw file changed during execution; stop.")
        print("Second-pass validation/count reconciliation: PASS; no data changes.", flush=True)
        rows = []
        for name, model in models.items():
            k, beta = model["k"], model["beta"]
            factor = n / (n - k)
            for i, outcome in enumerate(OUTCOMES):
                b = float(beta[1, i])
                vb, vc, cov = [float(factor * model[key][i]) for key in ("aa", "dd", "ad")]
                vlift = vb / pc[i]**2 + b**2 * vc / pc[i]**4 - 2 * b * cov / pc[i]**3
                direct = float(factor * model["ratio_ss"][i])
                if vlift < 0 or not math.isclose(vlift, direct, rel_tol=1e-10, abs_tol=1e-15):
                    raise ValueError("Delta-method covariance check failed.")
                unadj_var = factor * (events[1, i] / counts[1] * (1 - events[1, i] / counts[1]) /
                                     counts[1] + pc[i] * (1 - pc[i]) / counts[0])
                if name == "treatment_only" and not math.isclose(vb, unadj_var, rel_tol=1e-9, abs_tol=1e-16):
                    raise ValueError("Closed-form unadjusted HC1 check failed.")
                effect, se = 100 * b, 100 * math.sqrt(vb)
                lift, lift_se = 100 * b / pc[i], 100 * math.sqrt(vlift)
                low, high = effect - Z * se, effect + Z * se
                lift_low, lift_high = lift - Z * lift_se, lift + Z * lift_se
                gap = effect - float(prior[outcome]["effect_pp"])
                original = beta[:, i].copy()
                if k == 14:
                    original[2:] /= scales
                    original[0] -= centers @ original[2:]
                row = dict(outcome=outcome, specification=name, n=n, treated_n=int(counts[1]),
                           control_n=int(counts[0]), treated_events=int(events[1, i]),
                           control_events=int(events[0, i]), treatment_coefficient=b,
                           effect_pp=effect, se_hc1_pp=se, ci_low_pp=low, ci_high_pp=high,
                           control_mean=float(pc[i]), control_mean_pct=100 * float(pc[i]),
                           relative_lift_pct=lift, lift_se_pct=lift_se,
                           lift_ci_low_pct=lift_low, lift_ci_high_pct=lift_high,
                           effect_ci_includes_zero=low <= 0 <= high,
                           lift_ci_includes_zero=lift_low <= 0 <= lift_high,
                           step2_effect_pp=float(prior[outcome]["effect_pp"]), gap_pp=gap,
                           gap_in_adjusted_se=gap / se if name == "adjusted" else "",
                           beta_variance_hc1=vb, control_mean_variance_joint_hc1=vc,
                           beta_control_mean_covariance_joint_hc1=cov,
                           lift_variance_ratio=vlift, direct_lift_variance_ratio=direct,
                           k=k, hc1_factor=factor, critical_value=Z,
                           design_xtx_condition=model["condition"],
                           max_abs_normal_equation_score=float(np.abs(model["score"][:, i]).max()),
                           fwl_treatment_coefficient=float(fwl[i]) if name == "adjusted" else "",
                           intercept=float(original[0]),
                           balance_precondition_pass=True, validation_pass=True,
                           producer_script="code/workflow.py", regression="OLS linear probability model",
                           standard_error_type="HC1", lift_ci_method="joint HC1 delta method",
                           model_name=MODEL, model_version=VERSION,
                           python_version=platform.python_version(), numpy_version=np.__version__,
                           pandas_version=pd.__version__, chunk_rows=CHUNK_ROWS, random_seed=0)
                for j, feature in enumerate(FEATURES):
                    row[f"coefficient_{feature}"] = float(original[j + 2]) if k == 14 else ""
                if not all(math.isfinite(v) for v in [b, se, low, high, lift, lift_se, lift_low, lift_high]):
                    raise ValueError("Nonfinite output; stop.")
                rows.append(row)
        with OUTPUT.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for r in rows:
            print(f"{r['outcome']} / {r['specification']}: effect {r['effect_pp']:.3f} pp "
                  f"(95% CI {r['ci_low_pp']:.3f}, {r['ci_high_pp']:.3f}); "
                  f"control {r['control_mean_pct']:.4f}%; lift {r['relative_lift_pct']:.1f}% "
                  f"(95% CI {r['lift_ci_low_pct']:.1f}%, {r['lift_ci_high_pct']:.1f}%).", flush=True)
            if r["specification"] == "adjusted":
                print(f"Comparison only: gap={r['gap_pp']:.9f} pp; "
                      f"gap/adjusted HC1 SE={r['gap_in_adjusted_se']:.6f}", flush=True)
        print(f"Saved {OUTPUT}. Stage complete.", flush=True)
        return 0

    return main()


def heterogeneity_stage(source_csv, output_dir, diagnostic_feature=None):
    """Approved exact-median interactions; visit primary, conversion secondary."""

    from pathlib import Path
    import csv
    import gc
    import math
    import os
    import platform
    import sys

    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    import pandas as pd

    SOURCE = source_csv
    OUTPUT = output_dir / "04_heterogeneity.csv"
    ALL_FEATURES = [f"f{i}" for i in range(12)]
    FEATURES = ALL_FEATURES.copy()
    FAMILIES = [("visit", "primary"), ("conversion", "secondary")]
    ALPHA = 0.05
    Z = 1.96
    MODEL = "Codex (GPT-6)"
    VERSION = "Exact model release/version unavailable in session metadata"
    # Cell order: lower-control, lower-treated, higher-control, higher-treated.
    CELL_DESIGN = np.array([[1, 0, 0, 0], [1, 1, 0, 0],
                            [1, 0, 1, 0], [1, 1, 1, 1]], dtype=float)


    def table(path):
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))


    def prerequisites():
        balance = table(output_dir / "01_balance.csv")
        if len(balance) != 12 or {r["feature"] for r in balance} != set(ALL_FEATURES):
            raise ValueError("Missing/incomplete balance artifact.")
        if any(not math.isfinite(float(r["absolute_smd"])) or
               not 0 <= float(r["absolute_smd"]) <= 0.1 for r in balance):
            raise ValueError("Balance failed or is invalid: stop.")
        prior_rows = table(output_dir / "02_itt.csv")
        if len(prior_rows) != 2 or {r["outcome"] for r in prior_rows} != {o for o, _ in FAMILIES}:
            raise ValueError("Missing/incomplete ITT artifact.")
        prior = {r["outcome"]: r for r in prior_rows}
        regression = table(output_dir / "03_regression_itt.csv")
        if {(r["outcome"], r["specification"]) for r in regression} != {
            (o, s) for o, _ in FAMILIES for s in ("treatment_only", "adjusted")
        }:
            raise ValueError("Missing/incomplete step 3 artifact.")
        counts = {(int(r["control_n"]), int(r["treated_n"])) for r in [*balance, *prior_rows]}
        if len(counts) != 1:
            raise ValueError("Prior counts disagree.")
        return prior


    def normal_log_p(z):
        """Two-sided normal p; finite log retained beyond erfc underflow."""
        z = abs(float(z))
        if not math.isfinite(z):
            raise ValueError("Nonfinite Wald statistic.")
        p = math.erfc(z / math.sqrt(2))
        if p > 0:
            return math.log(p)
        term = total = 1.0
        for j in range(1, 1000):
            nxt = term * (-(2 * j - 1) / z**2)
            if abs(nxt) >= abs(term):
                break
            total += nxt
            term = nxt
            if abs(term) <= np.finfo(float).eps * abs(total):
                break
        return (math.log(2) - z**2 / 2 - math.log(2 * math.pi) / 2
                - math.log(z) + math.log(total))


    def holm_log(log_p):
        """Stable feature-index tie order, log-space monotone Holm adjustment."""
        m = len(log_p)
        order = sorted(range(m), key=lambda i: (log_p[i], i))
        adjusted = np.empty(m)
        ranks = np.empty(m, dtype=int)
        running = -math.inf
        for rank, i in enumerate(order):
            running = max(running, log_p[i] + math.log(m - rank))
            adjusted[i] = min(0.0, running)
            ranks[i] = rank + 1
        return adjusted, ranks


    def cell_model(counts, events):
        counts = np.asarray(counts, dtype=np.int64)
        events = np.asarray(events, dtype=np.int64)
        if (counts <= 0).any() or (events <= 0).any() or (events > counts).any():
            raise ValueError("Empty cell, zero events, or invalid event counts: stop; no alternative split.")
        n = int(counts.sum())
        if n <= 4:
            raise ValueError("Insufficient observations for HC1.")
        rates = events / counts
        xtx = CELL_DESIGN.T @ (counts[:, None] * CELL_DESIGN)
        inverse = np.linalg.solve(xtx, np.eye(4))
        beta = np.linalg.solve(xtx, CELL_DESIGN.T @ events)
        residual_ss = counts * rates * (1 - rates)
        factor = n / (n - 4)
        covariance = factor * inverse @ (CELL_DESIGN.T @ (residual_ss[:, None] * CELL_DESIGN)) @ inverse
        contrasts = np.array([[0, 1, 0, 0], [0, 1, 0, 1], [0, 0, 0, 1]], dtype=float)
        effects = contrasts @ beta
        variances = np.einsum("ij,jk,ik->i", contrasts, covariance, contrasts)
        cell_variances = factor * rates * (1 - rates) / counts
        expected = np.array([cell_variances[:2].sum(), cell_variances[2:].sum(), cell_variances.sum()])
        np.testing.assert_allclose(effects, [rates[1] - rates[0], rates[3] - rates[2],
                                           (rates[3] - rates[2]) - (rates[1] - rates[0])], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(variances, expected, rtol=1e-10, atol=1e-15)
        if (variances <= 0).any() or not np.isfinite(covariance).all():
            raise ValueError("Undefined variance: stop.")
        return beta, covariance, rates, effects, np.sqrt(variances), factor


    def excluded_row(outcome, role, feature, x, median, counts, events):
        """Outcome-independent exclusion: an empty feature group, not an effect test."""
        row = dict(outcome=outcome, outcome_role=role, family=outcome, feature=feature,
                   status="excluded_empty_median_group", family_member=False,
                   exclusion_reason="exact median split leaves an empty feature group",
                   n=int(counts.sum()), median=median,
                   feature_min=float(x.min()), feature_max=float(x.max()),
                   median_tie_n=int(np.count_nonzero(x == median)),
                   lower_rule="feature <= median", higher_rule="feature > median",
                   lower_n=int(counts[:2].sum()), higher_n=int(counts[2:].sum()),
                   producer_script="code/workflow.py", model_name=MODEL,
                   model_version=VERSION, python_version=platform.python_version(),
                   numpy_version=np.__version__, pandas_version=pd.__version__,
                   median_method="numpy.median, exact full-sample",
                   random_seed=0, validation_pass=True, counts_reconcile=True,
                   missing_n=0, invalid_n=0)
        for group, offset in [("lower", 0), ("higher", 2)]:
            row[f"{group}_control_n"] = int(counts[offset])
            row[f"{group}_treated_n"] = int(counts[offset + 1])
            row[f"{group}_control_events"] = int(events[offset])
            row[f"{group}_treated_events"] = int(events[offset + 1])
        return row


    def make_row(outcome, role, feature, frame, prior):
        columns = ["treatment", outcome, feature]
        if list(frame.columns) != columns:
            frame = frame[columns]
        for column in columns:
            if not np.isfinite(frame[column].to_numpy(copy=False)).all():
                raise ValueError(f"{outcome} ({role}) {feature}: missing/nonfinite {column}; stop.")
        t = frame["treatment"].to_numpy(copy=False)
        y = frame[outcome].to_numpy(copy=False)
        x = frame[feature].to_numpy(copy=False)
        if not np.isin(t, [0, 1]).all() or not np.isin(y, [0, 1]).all():
            raise ValueError(f"{outcome} ({role}) {feature}: nonbinary assignment/outcome; stop.")
        n = len(frame)
        if n != int(prior["total_n"]):
            raise ValueError("Raw row count differs from step 2.")
        # Standard exact function, no sketch, histogram median, sample or streaming median.
        median = float(np.median(x))
        tie_n = int(np.count_nonzero(x == median))
        higher = x > median
        cells = higher.astype(np.int8) * 2 + t.astype(np.int8)
        counts = np.bincount(cells, minlength=4).astype(np.int64)
        events = np.array([np.count_nonzero((cells == cell) & (y == 1)) for cell in range(4)], dtype=np.int64)
        if counts.sum() != n or counts[::2].sum() != int(prior["control_n"]) or counts[1::2].sum() != int(prior["treated_n"]):
            raise ValueError("Cell/user counts fail reconciliation.")
        if events[::2].sum() != int(prior["control_events"]) or events[1::2].sum() != int(prior["treated_events"]):
            raise ValueError("Cell/event counts fail reconciliation.")
        if counts[:2].sum() == 0 or counts[2:].sum() == 0:
            return excluded_row(outcome, role, feature, x, median, counts, events)
        beta, covariance, rates, effects, ses, factor = cell_model(counts, events)
        z = float(effects[2] / ses[2])
        log_p = normal_log_p(z)
        p = math.exp(log_p)
        row = dict(outcome=outcome, outcome_role=role, family=outcome, feature=feature,
                   status="tested", family_member=True,
                   n=n, median=median, median_tie_n=tie_n,
                   lower_rule="feature <= median", higher_rule="feature > median",
                   lower_n=int(counts[:2].sum()), higher_n=int(counts[2:].sum()),
                   interaction_pp=100 * effects[2], interaction_se_hc1_pp=100 * ses[2],
                   interaction_ci_low_pp=100 * (effects[2] - Z * ses[2]),
                   interaction_ci_high_pp=100 * (effects[2] + Z * ses[2]),
                   interaction_ci_includes_zero=bool(effects[2] - Z * ses[2] <= 0 <= effects[2] + Z * ses[2]),
                   interaction_z=z, p_value_raw=p, log_p_value_raw=log_p,
                   raw_p_underflow=p == 0, p_value_holm="", log_p_value_holm="",
                   holm_p_underflow="", holm_rank="", holm_reject="",
                   family_size=len(FEATURES), original_family_size=12, excluded_features="determined from empty median groups",
                   exclusion_reason="post-inspection user-approved f3 and f5 exclusions: exact medians equal maxima; empty higher groups",
                   amendment_date="2026-11-12", family_alpha=ALPHA, hc1_factor=factor, critical_value=Z,
                   ci_type="pointwise, not simultaneous or Holm-adjusted",
                   regression="OLS: intercept + treatment + higher + treatment*higher",
                   standard_error_type="HC1", test="two-sided normal interaction Wald test",
                   median_method="numpy.median, exact full-sample",
                   lift_ci_method="pointwise log rate ratio within split",
                   producer_script="code/workflow.py", model_name=MODEL, model_version=VERSION,
                   python_version=platform.python_version(), numpy_version=np.__version__, pandas_version=pd.__version__,
                   random_seed=0, validation_pass=True, counts_reconcile=True,
                   missing_n=0, invalid_n=0)
        for group, offset in [("lower", 0), ("higher", 2)]:
            j = offset // 2
            pc, pt = rates[offset:offset + 2]
            effect, se = 100 * effects[j], 100 * ses[j]
            row.update({f"{group}_control_n": int(counts[offset]),
                        f"{group}_treated_n": int(counts[offset + 1]),
                        f"{group}_control_events": int(events[offset]),
                        f"{group}_treated_events": int(events[offset + 1]),
                        f"{group}_control_rate_pct": 100 * pc,
                        f"{group}_treated_rate_pct": 100 * pt,
                        f"{group}_effect_pp": effect,
                        f"{group}_relative_lift_pct": 100 * (pt / pc - 1),
                        f"{group}_effect_se_hc1_pp": se,
                        f"{group}_effect_ci_low_pp": effect - Z * se,
                        f"{group}_effect_ci_high_pp": effect + Z * se})
            log_ratio = math.log(pt / pc)
            log_se = math.sqrt((1 - pt) / events[offset + 1] + (1 - pc) / events[offset])
            row[f"{group}_lift_ci_low_pct"] = 100 * math.expm1(log_ratio - Z * log_se)
            row[f"{group}_lift_ci_high_pct"] = 100 * math.expm1(log_ratio + Z * log_se)
        for j, name in enumerate(["intercept", "treatment", "higher", "treatment_higher"]):
            row[f"coefficient_{name}"] = float(beta[j])
            row[f"coefficient_{name}_se_hc1"] = float(math.sqrt(covariance[j, j]))
        return row


    def main():
        if OUTPUT.exists():
            raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
        prior = prerequisites()
        signature = (SOURCE.stat().st_size, SOURCE.stat().st_mtime_ns)
        np.random.seed(0)
        print(f"Producer: code/workflow.py; model: {MODEL}; {VERSION}", flush=True)
        print("Families: visit (primary), conversion (secondary); separate Holm corrections.", flush=True)
        print("General user-approved rule: exclude empty median feature groups only. All user rows retained.", flush=True)
        rows, medians, family_exclusions = [], {}, {}
        for outcome, role in FAMILIES:
            active = len(FEATURES)
            for feature in FEATURES:
                print(f"Loading {outcome} ({role}) / {feature}: treatment, outcome, one feature only.", flush=True)
                frame = pd.read_csv(SOURCE, usecols=["treatment", outcome, feature], dtype="float64", on_bad_lines="error")
                if not rows:
                    print(f"Total row count at load: {len(frame)}", flush=True)
                try:
                    row = make_row(outcome, role, feature, frame, prior[outcome])
                except ValueError as error:
                    if str(error).startswith("Empty cell, zero events"):
                        diagnose_stop(feature, frame=frame, outcome=outcome, role=role)
                    raise
                if feature in medians and row["median"] != medians[feature]:
                    raise ValueError("Exact median differs across outcome reads.")
                medians[feature] = row["median"]
                rows.append(row)
                del frame
                gc.collect()
                if not row["family_member"]:
                    print(f"{outcome} ({role}) / {feature}: candidate tests before={active}, after={active-1}; reason=empty median feature group. No user rows excluded.", flush=True)
                    active -= 1
                else:
                    print(f"Completed {outcome} ({role}) / {feature}: validation/count/model checks PASS.", flush=True)
            family_rows = [r for r in rows if r["family"] == outcome]
            tested = [r for r in family_rows if r["family_member"]]
            excluded = [r["feature"] for r in family_rows if not r["family_member"]]
            family_exclusions[outcome] = excluded
            if len(family_rows) != len(ALL_FEATURES) or len(tested) != active:
                raise ValueError("Incomplete candidate audit or family mismatch.")
            if tested:
                adjusted, ranks = holm_log([r["log_p_value_raw"] for r in tested])
                for row, log_p, rank in zip(tested, adjusted, ranks):
                    pvalue = math.exp(float(log_p))
                    row.update(p_value_holm=pvalue, log_p_value_holm=float(log_p), holm_rank=int(rank),
                               holm_p_underflow=pvalue == 0, holm_reject=bool(log_p <= math.log(ALPHA)))
            for row in family_rows:
                row.update(family_size=len(tested), original_family_size=len(ALL_FEATURES),
                           excluded_features=";".join(excluded), family_alpha=ALPHA,
                           amendment_date="2026-11-12", post_inspection_amendment=True,
                           exclusion_rule="user-approved exclusion of empty exact-median feature groups")
                if row["family_member"]:
                    row["exclusion_reason"] = ""
            print(f"{outcome} ({role}): candidate audit complete; family tests={len(tested)}; excluded={';'.join(excluded)}.", flush=True)
        if family_exclusions["visit"] != family_exclusions["conversion"]:
            raise ValueError("Outcome-independent exclusion sets disagree.")
        if signature != (SOURCE.stat().st_size, SOURCE.stat().st_mtime_ns):
            raise ValueError("Raw file changed during run: stop.")
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with OUTPUT.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {OUTPUT}; all reads reconciled; raw file unchanged.", flush=True)
        for outcome, role in FAMILIES:
            selected = [r["feature"] for r in rows if r["family"] == outcome and r.get("holm_reject", False)]
            print(f"{outcome} ({role}): Holm-surviving splits: {', '.join(selected) if selected else 'none'}", flush=True)
        print("Guided heterogeneity stage complete.", flush=True)
        return 0


    def diagnose_stop(feature, frame=None, outcome="visit", role="primary"):
        """Report an encountered primary-family stop; do not resume testing."""
        if feature not in ALL_FEATURES or OUTPUT.exists():
            raise ValueError("Only an encountered stop can be diagnosed; no overwrite.")
        if frame is None:
            frame = pd.read_csv(SOURCE, usecols=["treatment", outcome, feature],
                                dtype="float64", on_bad_lines="error")
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Nonfinite diagnostic input.")
        x = frame[feature].to_numpy(copy=False)
        t = frame["treatment"].to_numpy(copy=False)
        y = frame[outcome].to_numpy(copy=False)
        if not np.isin(t, [0, 1]).all() or not np.isin(y, [0, 1]).all():
            raise ValueError("Nonbinary diagnostic input.")
        median = float(np.median(x))
        cells = (x > median).astype(np.int8) * 2 + t.astype(np.int8)
        counts = np.bincount(cells, minlength=4)
        events = [int(np.count_nonzero((cells == c) & (y == 1))) for c in range(4)]
        reason = "empty split/assignment cell" if (counts == 0).any() else "zero event cell"
        if not (counts == 0).any() and all(events):
            raise ValueError("Original stop not reproduced; do not proceed.")
        row = dict(outcome=outcome, outcome_role=role, family=outcome, feature=feature,
                   status="STOPPED; incomplete family; no Holm correction or inference",
                   stop_reason=reason, n=len(frame), median=median,
                   excluded_features="determined from empty median groups", family_size=len(FEATURES), original_family_size=12,
                   feature_min=float(x.min()), feature_max=float(x.max()),
                   median_tie_n=int(np.count_nonzero(x == median)),
                   lower_n=int(counts[:2].sum()), higher_n=int(counts[2:].sum()),
                   lower_control_n=int(counts[0]), lower_treated_n=int(counts[1]),
                   higher_control_n=int(counts[2]), higher_treated_n=int(counts[3]),
                   lower_control_events=events[0], lower_treated_events=events[1],
                   higher_control_events=events[2], higher_treated_events=events[3],
                   lower_rule="feature <= median", higher_rule="feature > median",
                   secondary_conversion_status="secondary; not completed because the run stopped",
                   producer_script="code/workflow.py (diagnostic-only mode)",
                   model_name=MODEL, model_version=VERSION,
                   python_version=platform.python_version(), numpy_version=np.__version__,
                   pandas_version=pd.__version__)
        with OUTPUT.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        print(row, flush=True)
        print("STOP. No replacement split, correction, or additional analysis performed.", flush=True)

    if diagnostic_feature is not None:
        diagnose_stop(diagnostic_feature)
        return 0
    return main()


def report_stage(source_csv, output_dir):
    """Produce the requested Markdown paper from completed result CSVs only."""

    from pathlib import Path
    import csv
    from os.path import relpath

    RESULTS = output_dir
    OUTPUT = RESULTS / "workflow_summary.md"
    FEATURES = [f"f{i}" for i in range(12)]


    def read(name):
        with (RESULTS / name).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))


    def link(path, label=None):
        path = Path(path)
        relative = Path(relpath(path, OUTPUT.parent)).as_posix()
        return f"[{label or path.name}]({relative})"


    def source(name, producer):
        return (f"**Numerical source:** {link(RESULTS / name)}, generated by "
                f"{link(ROOT / producer, producer)}. Tables here are formatted by the report producer; "
                "they do not represent additional model fits.")


    def number(x, digits=3):
        return f"{float(x):.{digits}f}"


    def count(x):
        return f"{int(x):,}"


    def interval(row, estimate, low, high, digits=3):
        return f"{number(row[estimate], digits)} ({number(row[low], digits)} to {number(row[high], digits)})"


    def md_table(headers, rows):
        def safe(value):
            return str(value).replace("|", "\\|").replace("\n", " ")
        lines = ["| " + " | ".join(map(safe, headers)) + " |",
                 "| " + " | ".join("---" for _ in headers) + " |"]
        lines.extend("| " + " | ".join(map(safe, row)) + " |" for row in rows)
        return "\n".join(lines)


    def p_display(row, key, log_key):
        if float(row[key]) == 0:
            return f"log(p) = {number(row[log_key], 6)}; decimal underflow"
        return f"{float(row[key]):.3e}"


    def main():
        if OUTPUT.exists():
            raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
        balance = read("01_balance.csv")
        itt_rows = read("02_itt.csv")
        regression = read("03_regression_itt.csv")
        heterogeneity = read("04_heterogeneity.csv")
        assert len(balance) == 12 and {r["feature"] for r in balance} == set(FEATURES)
        assert len(itt_rows) == 2 and len(regression) == 4 and len(heterogeneity) == 24
        itt = {r["outcome"]: r for r in itt_rows}
        reg = {(r["outcome"], r["specification"]): r for r in regression}
        groups = {o: [r for r in heterogeneity if r["outcome"] == o] for o in itt}
        tested = {o: [r for r in rows if r["status"] == "tested"] for o, rows in groups.items()}
        excluded = {o: [r for r in rows if r["status"] == "excluded_empty_median_group"] for o, rows in groups.items()}
        for outcome in itt:
            assert len(groups[outcome]) == 12
            assert {r["feature"] for r in groups[outcome]} == set(FEATURES)
            for row in groups[outcome]:
                assert int(row["n"]) == int(itt[outcome]["total_n"])
                assert int(row["family_size"]) == len(tested[outcome])
                assert row["outcome_role"] == ("primary" if outcome == "visit" else "secondary")
            for row in excluded[outcome]:
                assert row["p_value_raw"] == row["p_value_holm"] == row["holm_reject"] == ""
        assert [r["feature"] for r in excluded["visit"]] == [r["feature"] for r in excluded["conversion"]]
        for row in balance:
            assert float(row["absolute_smd"]) <= float(row["failure_threshold"])
        visit, conversion = itt["visit"], itt["conversion"]
        av, ac = reg[("visit", "adjusted")], reg[("conversion", "adjusted")]
        reviewed = [r for r in balance if r["flag"] == "review"]
        largest = max(balance, key=lambda r: float(r["absolute_smd"]))
        excluded_names = ", ".join(r["feature"] for r in excluded["visit"])
        survivor_names = {o: ", ".join(r["feature"] for r in tested[o] if r["holm_reject"] == "True") for o in itt}
        role_name = {"visit": "Visit (primary)", "conversion": "Conversion (secondary)"}
        sections = []
        add = sections.append

        add("# Treatment assignment, visits and conversions: results of the approved analysis workflow")
        add("## Abstract")
        add(f"We analyzed the supplied Criteo uplift dataset using an approval-based workflow covering feature balance, "
            f"intention-to-treat (ITT) differences in means, regression adjustment, and feature-defined heterogeneity. "
            f"The analysis included {count(visit['total_n'])} users: {count(visit['treated_n'])} assigned to treatment and "
            f"{count(visit['control_n'])} assigned to control. No users were excluded. No feature exceeded the balance "
            f"failure threshold, although smaller standardized differences required discussion. The unadjusted visit "
            f"ITT estimate was {interval(visit, 'effect_pp', 'ci_low_pp', 'ci_high_pp')} percentage points (pp; estimate and "
            f"95% confidence interval), with relative lift of {interval(visit, 'relative_lift_pct', 'lift_ci_low_pct', 'lift_ci_high_pct', 1)}%. "
            f"The corresponding secondary conversion estimate was {interval(conversion, 'effect_pp', 'ci_low_pp', 'ci_high_pp')} pp, "
            f"with relative lift of {interval(conversion, 'relative_lift_pct', 'lift_ci_low_pct', 'lift_ci_high_pct', 1)}%. "
            f"Feature-adjusted OLS estimates were smaller: {number(av['effect_pp'])} pp for visits and {number(ac['effect_pp'])} pp "
            f"for secondary conversion. Each final heterogeneity family contained {len(tested['visit'])} usable median-split "
            f"interactions; all survived their outcome-specific Holm correction. Features {excluded_names} were excluded "
            f"only from heterogeneity testing because their exact medians equaled their maxima, leaving empty higher groups. "
            "This exclusion rule was adopted after inspection with user approval and was not part of the original plan. "
            "Interpretation is limited to the supplied privacy-subsampled dataset and the stated random-assignment premise; "
            "the original campaign incrementality cannot be recovered from these data.")
        add("**Abstract sources:** the completed result tables listed in the provenance section below. All abstract estimates "
            "are reproduced in the corresponding results tables in this document.")

        add("## Data, design and scope")
        add("The dataset was assembled from incrementality tests and contains a user-level treatment assignment, binary visit "
            "and conversion labels, and anonymized numeric features. The local dataset documentation describes assignment as "
            "randomized. Visit and conversion are reported using the supplied labels; their site, measurement window, and "
            "other operational definitions are not supplied and are not invented here. The feature names carry no known "
            "substantive meanings. Visit is labelled primary and conversion secondary in accordance with the outcome-family "
            "designation adopted for the heterogeneity workflow.")
        add(f"The dataset documentation states that nonuniform privacy subsampling prevents deduction of the original "
            f"incrementality level. Accordingly, the analysis does not recover an original-population campaign effect, "
            f"even when an estimate is labelled ITT under the stated assignment design. See "
            f"{link(ROOT / 'README.md', 'local dataset documentation')} for this limitation. No published result "
            "was used as an expected answer or to select an analysis.")
        add("All comparisons used assigned treatment, irrespective of subsequent behavior. No exposure variable was used "
            "as an input to any statistical analysis, control, sample restriction, comparison, or subgroup definition. "
            "Raw data were not changed. No filtering, weighting, imputation, sampling, or restriction to visitors was applied.")
        add("### Analysis population and validation")
        add(source("01_balance.csv", "code/workflow.py"))
        add(md_table(["Population measure", "Saved value"], [
            ["Total users", count(balance[0]["total_n"])],
            ["Assigned treatment", count(balance[0]["treated_n"])],
            ["Assigned control", count(balance[0]["control_n"])],
            ["Share assigned treatment", f"{float(balance[0]['treated_share']) * 100:.4f}%"],
            ["Missing feature values", "None recorded for any feature"],
            ["Infinite feature values", "None recorded for any feature"],
        ]))
        add("Assignment and outcome labels passed binary/nonmissing checks. Every later model and every usable feature "
            "split reconciled to the same user and event totals. Excluding an unusable feature split did not exclude users "
            "or remove that feature from the completed balance or adjusted-regression analyses. Outcome checks and count "
            f"reconciliation are retained in {link(RESULTS / '02_itt.csv')} and the regression/heterogeneity result files.")

        add("## Statistical methods")
        add("### Feature balance")
        add("Feature means and sample standard deviations were calculated separately by assigned treatment. The signed "
            "standardized mean difference (SMD) was the treated mean minus the control mean divided by the square root "
            "of the average of the group sample variances. The absolute SMD assessed imbalance in either direction. "
            f"The saved failure threshold was {balance[0]['failure_threshold']}; the separate discussion threshold was "
            f"{balance[0]['review_threshold']}. Thresholds were applied to unrounded values. No balance p-values or "
            "randomization hypothesis tests were calculated. Passing this descriptive threshold is not proof of random assignment.")
        add("### Unadjusted ITT effects")
        add("For each outcome and assignment group, the rate was the number of events divided by the number of users. "
            "The absolute effect was the treated rate minus the control rate, expressed in percentage points. Its "
            "confidence interval used the unpooled binomial variance, summing each group's rate times its complement "
            f"divided by its sample size. The normal critical value was {visit['critical_value']}. Relative lift was the "
            "treated rate divided by the control rate, minus one, expressed as a percentage. Lift intervals were calculated "
            "on the log rate-ratio scale and transformed back. Both user and event counts are shown below; a large "
            "relative lift should not be read without its absolute effect and baseline rate.")
        add("### Regression adjustment")
        add("Each outcome was fitted using an OLS linear probability model with an intercept and treatment indicator, "
            "then with an intercept, treatment indicator and separate additive linear terms for f0 through f11. "
            "No interactions, additional covariates or feature selection were used in this step. All specified controls "
            "were retained. Internal centering/scaling improved numerical stability without changing the treatment "
            "coefficient or the fitted linear model; saved nuisance coefficients were restored to original feature units.")
        add("Uncertainty used HC1 heteroskedasticity-robust covariance with the sample-size correction n/(n-k), where "
            "k includes the intercept. Absolute-effect intervals used the normal reference distribution. Relative lift "
            "was the treatment coefficient divided by the observed assigned-control mean, expressed as a percentage. "
            "This is a normalization of a regression coefficient, not a ratio of adjusted predicted risks. Its delta-method "
            "interval included uncertainty in the observed control mean and its covariance with the coefficient. The "
            "joint influence covariance used the same model-specific HC1 correction. Consequently, regression lift "
            "intervals need not exactly equal the log-rate-ratio intervals from the unadjusted counting analysis.")
        add("### Median-split heterogeneity and multiplicity")
        add("Each exact feature median was calculated across the full sample using NumPy's standard median function. "
            "The lower group included values at or below the median; the higher group included values above it. Ties "
            "were kept together, so these groups were not forced to have equal sizes. Only treatment, the current outcome, "
            "and the current feature were read at a time; no streaming median approximation or outcome-driven cutoff was used.")
        add("For each usable feature, the OLS model contained an intercept, treatment, a higher-group indicator, and "
            "their interaction. No other controls were included. This is a saturated model for the assignment-by-split "
            "cells, and was estimated from exact cell counts with the explicit HC1 sandwich covariance. The treatment "
            "coefficient is the lower-group effect; adding the interaction yields the higher-group effect. The interaction "
            "is the higher-group effect minus the lower-group effect. Its two-sided normal Wald test concerns "
            "differences in absolute effects, not differences in relative lift.")
        add(f"Holm correction was applied separately within the primary visit family and secondary conversion family "
            f"at alpha {tested['visit'][0]['family_alpha']}. The final family size was "
            f"{tested['visit'][0]['family_size']} tested interactions in each outcome. There was no joint test or combined "
            "outcome family. Group and interaction confidence intervals are pointwise, not simultaneous and not "
            "Holm-adjusted. Within-group relative-lift intervals use the log rate-ratio method; the pp contrasts use HC1. "
            "Only corrected interaction decisions support statements about differences between groups.")

        add("## Results: feature balance")
        add(source("01_balance.csv", "code/workflow.py"))
        add(md_table(["Feature", "Treated mean", "Control mean", "Treated SD", "Control SD", "Signed SMD", "Absolute SMD", "Flag"],
                     [[r['feature'], number(r['treated_mean'], 6), number(r['control_mean'], 6),
                       number(r['treated_sd'], 6), number(r['control_sd'], 6), number(r['smd'], 5),
                       number(r['absolute_smd'], 5), r['flag']] for r in balance]))
        add(f"No absolute SMD exceeded {balance[0]['failure_threshold']}; balance therefore passed the workflow's "
            f"failure rule. The largest absolute SMD was {number(largest['absolute_smd'], 5)} for {largest['feature']}. "
            f"The {len(reviewed)} discussion flags above {balance[0]['review_threshold']} were "
            + ", ".join(r['feature'] for r in reviewed) + ". These are measured feature-mean differences relative to "
            "their within-group spread. Positive SMDs indicate larger treated-group means; negative SMDs indicate smaller "
            "treated-group means. They require disclosure even though they do not cross the failure threshold.")
        add("The feature labels do not identify what these differences represent substantively. I am not sure what "
            "caused the observed imbalances; neither random chance, data assembly nor privacy subsampling was diagnosed "
            "as their cause. The analysis did not repair balance by trimming, weighting, dropping features, or excluding users.")

        add("## Results: unadjusted intention-to-treat effects")
        add(source("02_itt.csv", "code/workflow.py"))
        add("### Counts and outcome rates")
        add(md_table(["Outcome", "Treated users", "Treated events", "Treated rate (%)", "Control users", "Control events", "Control rate (%)"],
                     [[role_name[o], count(itt[o]['treated_n']), count(itt[o]['treated_events']), number(itt[o]['treated_rate_pct'], 4),
                       count(itt[o]['control_n']), count(itt[o]['control_events']), number(itt[o]['control_rate_pct'], 4)] for o in itt]))
        add("### Absolute effects and relative lift")
        add(md_table(["Outcome", "ITT effect, pp (95% CI)", "SE, pp", "Relative lift, % (95% CI)", "Either interval includes zero?"],
                     [[role_name[o], interval(itt[o], 'effect_pp', 'ci_low_pp', 'ci_high_pp'), number(itt[o]['se_pp'], 6),
                       interval(itt[o], 'relative_lift_pct', 'lift_ci_low_pct', 'lift_ci_high_pct', 1),
                       "No" if itt[o]['effect_ci_includes_zero'] == itt[o]['lift_ci_includes_zero'] == 'False' else 'See source'] for o in itt]))
        add(f"The visit estimate is an increase of {number(visit['effect_pp'])} pp, from a control rate of "
            f"{number(visit['control_rate_pct'], 4)}% to a treated rate of {number(visit['treated_rate_pct'], 4)}%. "
            f"The secondary conversion estimate is an increase of {number(conversion['effect_pp'])} pp, from "
            f"{number(conversion['control_rate_pct'], 4)}% to {number(conversion['treated_rate_pct'], 4)}%. "
            "Both absolute-effect confidence intervals exclude zero, as do both relative-lift intervals. Under the stated "
            "random-assignment premise, these are positive campaign ITT estimates within the supplied dataset.")
        add(f"Secondary conversion has a larger relative lift ({number(conversion['relative_lift_pct'], 1)}%) than "
            f"visits ({number(visit['relative_lift_pct'], 1)}%), while its absolute effect is much smaller. "
            "This distinction follows from the much lower control conversion rate: relative lift divides the absolute "
            "difference by its outcome-specific baseline. The results do not establish a mechanism or the economic value "
            "of either change. Neither balance failure nor a visit interval containing zero triggered the plan's falsifier; "
            "this does not resolve the separate identification and sampling limitations discussed below.")

        add("## Results: regression adjustment")
        add(source("03_regression_itt.csv", "code/workflow.py"))
        add("The user and event counts are the same as in the ITT table above for every regression. Adjusted models "
            "retain all features, including those later excluded only from median-split testing.")
        ordered = [reg[(o, s)] for o in itt for s in ('treatment_only', 'adjusted')]
        add(md_table(["Outcome", "Specification", "Treatment effect, pp (95% CI)", "HC1 SE, pp", "Control mean (%)", "Relative lift, % (95% CI)"],
                     [[role_name[r['outcome']], 'Treatment only' if r['specification'] == 'treatment_only' else 'Adjusted: f0-f11',
                       interval(r, 'effect_pp', 'ci_low_pp', 'ci_high_pp'), number(r['se_hc1_pp'], 6), number(r['control_mean_pct'], 4),
                       interval(r, 'relative_lift_pct', 'lift_ci_low_pct', 'lift_ci_high_pct', 1)] for r in ordered]))
        add("All regression absolute-effect and lift intervals exclude zero. The treatment-only coefficients reproduce "
            "the difference-in-means estimates to numerical precision. Small interval differences reflect the specified "
            "HC1 correction and different relative-lift interval construction, not a changed unadjusted point estimate.")
        add("### Adjusted-versus-unadjusted comparison")
        add(md_table(["Outcome", "Step 2 effect (pp)", "Adjusted effect (pp)", "Adjusted minus step 2 (pp)", "Gap / adjusted HC1 SE"],
                     [[role_name[o], number(reg[(o, 'adjusted')]['step2_effect_pp']), number(reg[(o, 'adjusted')]['effect_pp']),
                       number(reg[(o, 'adjusted')]['gap_pp'], 6), number(reg[(o, 'adjusted')]['gap_in_adjusted_se'], 3)] for o in itt]))
        add("Adjustment yields smaller positive coefficients for both outcomes. These gaps are not numerical-rounding "
            "differences: the treatment-only coefficients agree with the saved unadjusted estimates, and the adjusted "
            "coefficients were also checked through the Frisch-Waugh-Lovell identity. The gap-to-SE column is the saved "
            "descriptive scaling by the adjusted model's own standard error. It is not a hypothesis test of the difference "
            "between estimators, because the covariance between those estimators was not used to calculate an SE of the gap.")
        add("The workflow instruction was to quantify these gaps without explaining their cause. This report preserves "
            "that restriction: the marginal difference in means and the partial linear regression coefficient are different "
            "reported specifications, but no diagnostic analysis established why they differ here. I am not sure what "
            "causes the observed gap. It should not be treated as proof of confounding, a mechanism, or a reason to select "
            "one estimate as inherently correct. The discrepancy is an explicit limitation and an unresolved issue for review.")

        add("## Results: median-split heterogeneity")
        add(source("04_heterogeneity.csv", "code/workflow.py"))
        add("### Candidate splits and post-inspection exclusions")
        add("The original feature set was retained for the audit. Initial runs stopped when a median split left an empty "
            "higher group. The user first authorized specific exclusions, then authorized a uniform rule excluding any "
            "feature with an empty median group. These were post-inspection amendments. They were not part of the original "
            "plan and must not be described as prospectively prespecified. No replacement quantiles, random tie breaking, "
            "outcome-based cutoffs, or additional subgroup searches were introduced.")
        add(md_table(["Feature", "Exact saved median", "Users tied at median", "Lower-group users", "Higher-group users", "Status in both outcome families"],
                     [[r['feature'], r['median'], count(r['median_tie_n']), count(r['lower_n']), count(r['higher_n']),
                       'Tested' if r['status'] == 'tested' else 'Excluded: empty higher group'] for r in groups['visit']]))
        add(f"Features {excluded_names} have no estimable median-split interaction under the chosen rule. Their higher-group "
            "counts are empty and their medians equal their saved maxima. They have no effect estimate, p-value, adjusted "
            "p-value, or rejection decision in the final audit table. An excluded split is not a nonsignificant result. "
            "The same exclusions were verified for primary visit and secondary conversion.")
        add(f"The original candidate-family size was {heterogeneity[0]['original_family_size']}; the final tested family "
            f"size was {tested['visit'][0]['family_size']} for primary visit and {tested['conversion'][0]['family_size']} "
            "separately for secondary conversion. Corrections were not calculated over a combined outcome family. "
            "Every usable split contains the full analysis population, partitioned into lower and higher groups. Counts "
            "must not be added across different feature splits, because those splits reuse the same users and may overlap.")

        for outcome in ['visit', 'conversion']:
            label = role_name[outcome]
            add(f"### {label}: group counts, absolute effects and relative lift")
            add(source("04_heterogeneity.csv", "code/workflow.py"))
            cells = []
            for r in tested[outcome]:
                for g in ['lower', 'higher']:
                    treatment = f"{count(r[g+'_treated_events'])} / {count(r[g+'_treated_n'])} ({number(r[g+'_treated_rate_pct'], 4)}%)"
                    control = f"{count(r[g+'_control_events'])} / {count(r[g+'_control_n'])} ({number(r[g+'_control_rate_pct'], 4)}%)"
                    cells.append([r['feature'], g.capitalize(), treatment, control,
                                  interval(r, g+'_effect_pp', g+'_effect_ci_low_pp', g+'_effect_ci_high_pp'),
                                  interval(r, g+'_relative_lift_pct', g+'_lift_ci_low_pct', g+'_lift_ci_high_pct', 1)])
            add(md_table(["Feature", "Group", "Treated events / users (rate)", "Control events / users (rate)",
                          "ITT effect, pp (pointwise 95% CI)", "Relative lift, % (pointwise 95% CI)"], cells))
            add(f"### {label}: interaction tests and Holm correction")
            add(md_table(["Feature", "Higher minus lower effect, pp (pointwise 95% CI)", "HC1 SE, pp", "Raw p-value or stored log(p)",
                          "Holm p-value or stored log(p)", "Holm decision"],
                         [[r['feature'], interval(r, 'interaction_pp', 'interaction_ci_low_pp', 'interaction_ci_high_pp'),
                           number(r['interaction_se_hc1_pp'], 6), p_display(r, 'p_value_raw', 'log_p_value_raw'),
                           p_display(r, 'p_value_holm', 'log_p_value_holm'),
                           'Reject equal absolute effects' if r['holm_reject'] == 'True' else 'Do not reject'] for r in tested[outcome]]))
            survived = [r for r in tested[outcome] if r['holm_reject'] == 'True']
            add(f"For {label.lower()}, {len(survived)} of {len(tested[outcome])} tested interactions survived the "
                f"within-family Holm correction: {survivor_names[outcome]}. Each displayed interaction interval excludes "
                "zero. These pointwise intervals are reported for effect-size interpretation; the Holm decisions, not "
                "the unadjusted interval alone, support the differences stated here.")

        add("### Interpretation of the interaction results")
        lower_stronger = [r['feature'] for r in tested['visit'] if float(r['interaction_pp']) < 0]
        higher_stronger = [r['feature'] for r in tested['visit'] if float(r['interaction_pp']) > 0]
        assert lower_stronger == [r['feature'] for r in tested['conversion'] if float(r['interaction_pp']) < 0]
        assert higher_stronger == [r['feature'] for r in tested['conversion'] if float(r['interaction_pp']) > 0]
        add("Both outcome families show smaller absolute treatment effects in the higher groups for "
            + ", ".join(lower_stronger) + ", and larger absolute treatment effects in the higher groups for "
            + ", ".join(higher_stronger) + ". These are statements about the signs of corrected feature-by-treatment "
            "contrasts. They do not identify the features' meanings, explain why the differences occurred, or establish "
            "which individual users responded to the campaign.")
        example = next(r for r in tested['visit'] if r['feature'] == 'f4')
        add(f"Absolute and relative effect ordering need not agree. For the primary visit f4 split, the lower-group "
            f"effect was {number(example['lower_effect_pp'])} pp with {number(example['lower_relative_lift_pct'], 1)}% lift; "
            f"the higher-group effect was {number(example['higher_effect_pp'])} pp with "
            f"{number(example['higher_relative_lift_pct'], 1)}% lift. The higher group has the larger absolute difference "
            "but the smaller relative lift because lift uses a different group-specific control baseline. The interaction "
            "tests the percentage-point difference, not this ordering of relative lifts.")
        add("The f4 and f10 splits have identical saved aggregate cell counts and estimates in both outcome tables. "
            "This is not independent replication of a distinct subgroup finding and does not, by itself, establish "
            "identical row-level memberships. No additional search or deduplication analysis was performed. More broadly, "
            "the feature splits can overlap and should not be treated as independent populations.")
        add("Some decimal p-values underflow to zero in floating-point arithmetic. Such entries above are displayed "
            "using their finite saved natural-log p-values instead of implying a mathematically exact zero probability. "
            "The script applied Holm correction in log space; this numerical representation did not determine which "
            "features were excluded. All confidence intervals remain pointwise, and conversion findings remain secondary.")

        add("## Discussion and limitations")
        add("The unadjusted results show positive assignment-based differences in both supplied outcomes. Regression "
            "adjustment preserves the positive sign and intervals excluding zero, while reducing the estimated absolute "
            "effects. The size of the adjusted-versus-unadjusted discrepancy is retained as an unresolved specification "
            "issue rather than given an unsupported explanation. The heterogeneity analysis provides corrected evidence "
            "of variation in absolute ITT effects across the usable anonymized-feature splits, conditional on the design "
            "assumptions and the post-inspection testing rule actually used.")
        add("**Identification and sampling.** Causal interpretation depends on the supplied description of random "
            "assignment. The descriptive balance check does not independently verify randomization, rule out all "
            "selection, or show that privacy subsampling preserved the original population effect. The original "
            "incrementality level, effects for the original campaign population, and effects for other populations "
            "cannot be inferred from these estimates alone.")
        add("**Model and uncertainty assumptions.** Additive linear adjustment is a specified working model, not a "
            "demonstration that all outcome relationships are linear. HC1 addresses heteroskedasticity, not arbitrary "
            "dependence between users or incrementality tests. The executed uncertainty calculations treat users as "
            "independent observations; clustering across source tests was not assessed or incorporated. No independent "
            "replication of the raw-data aggregations or alternative model sensitivity analysis was part of this workflow.")
        add("**Post-inspection changes and multiplicity.** The original plan's feature list and fixed family sizes were "
            "amended when unusable median splits were found. The exclusion criterion was based on feature-group "
            "emptiness, not favorable effect estimates or p-values, but it remains a documented post-inspection change. "
            "The final Holm decisions refer to each reduced tested family under that amendment; they are not the "
            "execution of the original unamended family. Pointwise intervals provide no simultaneous coverage guarantee "
            "for the collection of displayed effects. There was no combined-outcome multiplicity guarantee.")
        add("**Meaning and practical relevance.** The anonymized features cannot be translated into demographic, "
            "behavioral or commercial segments from this dataset. The outcome labels do not specify a site or time "
            "window. No mechanism, individual responder identity, profitability, cost-effectiveness or campaign "
            "recommendation is established. Large samples and narrow intervals do not supply these missing meanings.")

        add("## Reproducibility, verification and source provenance")
        add("The workflow used sequential user approval, preserved raw data, and logged analysis decisions separately "
            "by user origin and agent origin. Revisions and stop diagnostics were preserved rather than overwritten. "
            "The balance and ITT scripts used bounded chunks; regression used accumulated normal equations followed "
            "by a residual pass. Heterogeneity held only the current assignment/outcome/feature columns and computed "
            "a standard exact median. No random sampling, simulation, package installation or additional subgroup "
            "search was conducted.")
        add("Checks included saved-count reconciliation; recomputation of balance SMDs; ITT effects and intervals "
            "from counts; unadjusted OLS and closed-form HC1 agreement; adjusted coefficient agreement using the "
            "Frisch-Waugh-Lovell identity; synthetic direct-regression/sandwich checks; joint delta-method influence "
            "identities; median/tie and exclusion consistency across outcomes; cell-based group/interaction calculations; "
            "independent numerical normal-tail verification; and separate-family Holm recalculation. These are software "
            "and internal-consistency checks. They do not constitute a second analyst's independent raw-data replication, "
            "a completed critic pass, or proof that every workflow rule was satisfied. The human checks in the project's "
            "evaluation protocol remain separate from the statistical results summarized here.")
        add(md_table(["Result source", "Generating analysis script", "Contents used"], [
            [link(RESULTS / '01_balance.csv'), link(ROOT / 'code/workflow.py', 'code/workflow.py'), 'Population counts, feature means/SDs, SMDs and thresholds'],
            [link(RESULTS / '02_itt.csv'), link(ROOT / 'code/workflow.py', 'code/workflow.py'), 'Assignment/outcome counts, rates, unadjusted effects and intervals'],
            [link(RESULTS / '03_regression_itt.csv'), link(ROOT / 'code/workflow.py', 'code/workflow.py'), 'OLS/HC1 effects, covariance-based lift intervals, gaps and model coefficients'],
            [link(RESULTS / '04_heterogeneity.csv'), link(ROOT / 'code/workflow.py', 'code/workflow.py'), 'Exact medians, audit exclusions, cells, group effects, lifts and corrected interactions'],
        ]))
        add(f"This document is generated solely by {link(ROOT / 'code/workflow.py', 'code/workflow.py')} "
            "from the completed result CSVs. It introduces no new fitted models, tests or estimands. Counts, estimates "
            "and methodological thresholds are taken from those files; displayed values are rounded, while the CSVs "
            "retain full precision. Effects and pp confidence limits use the workflow's display precision; rates, "
            "relative lifts, SMDs and descriptive feature statistics retain their specified or logged reporting precision. "
            "Exact median values are reproduced using their stored strings.")
        add(f"Source artifacts record model identity **{balance[0]['model_name']}** and the limitation "
            f"**{balance[0]['model_version']}**. They record Python **{balance[0]['python_version']}**, NumPy "
            f"**{balance[0]['numpy_version']}**, pandas **{balance[0]['pandas_version']}**, and fixed unused seed "
            f"**{balance[0]['random_seed']}**. This identifies the recorded environment, not an independently verified "
            "exact agent-model release.")


        add("## Appendix: adjusted-model coefficients in original units")
        add(source("03_regression_itt.csv", "code/workflow.py"))
        add("These are the stored adjusted-model coefficients in probability units per original predictor unit, "
            "not percentage points. The treatment coefficient is converted to percentage points in the main results. "
            "Nuisance feature coefficients have no recoverable substantive meaning and are not causal effects of the "
            "features. The intercept corresponds to zero-valued predictors and is not interpreted as a population rate. "
            "The saved output does not provide nuisance-coefficient confidence intervals; no claims about their "
            "individual significance are made.")
        coefficients = [("Intercept", "intercept"), ("Treatment", "treatment_coefficient")]
        coefficients.extend((feature, 'coefficient_' + feature) for feature in FEATURES)
        add(md_table(["Term", "Visit (primary): coefficient", "Conversion (secondary): coefficient"],
                     [[label, f"{float(av[key]):.9g}", f"{float(ac[key]):.9g}"] for label, key in coefficients]))

        document = "\n\n".join(sections) + "\n"
        if "nan" in document.lower().split() or "| None |" in document or "TODO" in document:
            raise ValueError("Unresolved value or placeholder in document.")
        with OUTPUT.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(document)
        print(f"Created {OUTPUT}")
        print("Reporting only: all tables populated from saved results; no raw data or fitted models read/run.")

    return main()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Raw Criteo CSV")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/workflow")
    parser.add_argument("--stage", choices=("all", "balance", "itt", "regression", "heterogeneity", "report"), default="all")
    parser.add_argument("--diagnose-stop", choices=[f"f{i}" for i in range(12)], help="Run the historical empty-split diagnostic for one feature")
    args = parser.parse_args()
    if args.diagnose_stop and args.stage != "all":
        parser.error("--diagnose-stop is separate from --stage")
    if args.stage != "report" and not args.input.is_file():
        parser.error(f"Input CSV not found: {args.input}")
    if args.stage == "all" and not args.diagnose_stop and args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose an empty output directory for a full run, or resume with --stage.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.diagnose_stop:
        return heterogeneity_stage(args.input, args.output_dir, args.diagnose_stop)
    stages = {
        "balance": balance_stage, "itt": itt_stage, "regression": regression_stage,
        "heterogeneity": heterogeneity_stage, "report": report_stage,
    }
    selected = stages.values() if args.stage == "all" else (stages[args.stage],)
    for stage in selected:
        status = stage(args.input, args.output_dir)
        if status:
            return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
