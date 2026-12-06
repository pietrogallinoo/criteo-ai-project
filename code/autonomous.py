"""Autonomous Criteo analysis, from raw-data validation through the results report."""

from argparse import ArgumentParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/raw/criteo-uplift-v2.1.csv"



def run_analysis(source_csv, output_dir):
    from pathlib import Path
    import json, sys, platform, importlib.metadata, datetime, traceback, math, os
    os.environ['OPENBLAS_NUM_THREADS'] = '2'
    os.environ['OMP_NUM_THREADS'] = '2'
    import numpy as np
    import pandas as pd

    RAW = source_csv
    OUT = output_dir
    FEATURES = [f'f{i}' for i in range(12)]
    CHUNK = 200_000
    SEED = 20261112
    Z = 1.96
    np.random.seed(SEED)

    def path(name): return OUT / ('autonomous_' + name)

    def dump(name, value):
        path(name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

    def table(name, rows):
        pd.DataFrame(rows).to_csv(path(name), index=False, float_format='%.17g')

    def chunks(columns):
        for frame in pd.read_csv(RAW, usecols=columns,
                                 dtype={c: 'float32' if c in FEATURES else 'float64' for c in columns},
                                 chunksize=CHUNK):
            for c in columns:
                a = frame[c].to_numpy()
                if not np.isfinite(a).all():
                    raise ValueError(f'Missing or nonfinite data in {c}; no rows removed')
                if c not in FEATURES:
                    if not np.isin(a, [0, 1]).all():
                        raise ValueError(f'Invalid binary data in {c}; no rows removed')
                    frame[c] = frame[c].astype('uint8')
            yield frame

    def log(step, details):
        versions = {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'python-dateutil', 'tzdata']}
        entry = (f'\n## {step}\nDate: {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n'
                 'Agent model: GPT-6 family; exact deployed identifier/version unavailable.\n'
                 f'Python: {platform.python_version()}; packages: {json.dumps(versions)}\n'
                 f'Seed: {SEED}; chunk rows: {CHUNK}; BLAS/OMP thread limit: 2\n{details}\n')
        with (OUT / 'run_log.md').open('a', encoding='utf-8') as f: f.write(entry)
        print(entry, flush=True)

    def gate_balance():
        b = pd.read_csv(path('01_balance.csv'))
        if len(b) != 12 or not np.isfinite(b.smd).all() or (b.abs_smd > .1).any():
            raise ValueError('Balance gate failed; stop before outcome analysis')

    def rates_effect(nt, nc, et, ec):
        if min(nt, nc, et, ec) <= 0:
            raise ValueError('Undefined rate/lift: missing assignment or event cell')
        pt, pc = et / nt, ec / nc
        d = pt - pc
        se = np.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)
        lse = np.sqrt((1 - pt) / et + (1 - pc) / ec)
        rr = pt / pc
        return dict(treated_n=int(nt), control_n=int(nc), treated_events=int(et), control_events=int(ec),
                    treated_rate_pct=100*pt, control_rate_pct=100*pc,
                    effect_pp=100*d, ci_low_pp=100*(d-Z*se), ci_high_pp=100*(d+Z*se),
                    relative_lift_pct=100*(rr-1), lift_ci_low_pct=100*(np.exp(np.log(rr)-Z*lse)-1),
                    lift_ci_high_pct=100*(np.exp(np.log(rr)+Z*lse)-1))

    def run(main, step):
        try: main()
        except Exception:
            message = traceback.format_exc()
            path(f'{step}_failure.txt').write_text(message, encoding='utf-8')
            print(message, flush=True)
            raise


    def stage_00():
        def main():
            log('00 load/check', 'Full-sample streaming validation; exposure header presence only.')
            header = pd.read_csv(RAW, nrows=0).columns.tolist()
            needed = FEATURES + ['treatment', 'visit', 'conversion']
            if not set(needed + ['exposure']).issubset(header):
                raise ValueError('Required column absent')
            n = 0
            missing = dict.fromkeys(needed, 0)
            nonfinite = dict.fromkeys(needed, 0)
            invalid = dict.fromkeys(['treatment', 'visit', 'conversion'], 0)
            totals = dict.fromkeys(['treatment', 'visit', 'conversion'], 0)
            for df in pd.read_csv(RAW, usecols=needed, dtype={c:'float32' for c in needed}, chunksize=CHUNK):
                n += len(df)
                for c in needed:
                    a = df[c].to_numpy()
                    missing[c] += int(np.isnan(a).sum())
                    nonfinite[c] += int((~np.isfinite(a)).sum())
                    if c in invalid:
                        invalid[c] += int((~np.isin(a, [0,1])).sum())
                        totals[c] += float(np.nansum(a, dtype=np.float64))
                if n % 2_000_000 == 0:
                    print(f'Rows read: {n}; no rows filtered, merged or dropped', flush=True)
            result = dict(rows=n, share_treated=totals['treatment']/n, mean_visit=totals['visit']/n,
                          mean_conversion=totals['conversion']/n, exposure_column_exists=True,
                          exposure_values_read=False, missing=missing, nonfinite=nonfinite,
                          invalid_binary_counts=invalid, columns=header)
            dump('00_checks.json', result)
            table('00_missing.csv', [dict(column=c, missing=missing[c], nonfinite=nonfinite[c]) for c in needed])
            print(json.dumps(result, indent=2), flush=True)
            print(f'Load: {n} rows; retained: {n}; no filters, merges or drops', flush=True)
            if any(nonfinite.values()) or any(invalid.values()):
                raise ValueError('Invalid/missing values; stop, no imputations or removals')

        run(main, '00')


    def stage_01():
        def main():
            log('01 balance', 'Treatment and original features only. Parallel-variance moments, sample SD; no tests.')
            counts = np.zeros(2, dtype=np.int64)
            means = np.zeros((2,12))
            m2 = np.zeros((2,12))
            n = 0
            for df in chunks(['treatment'] + FEATURES):
                n += len(df)
                x = df[FEATURES].to_numpy(dtype=np.float64)
                t = df.treatment.to_numpy()
                for arm in [0,1]:
                    a = x[t == arm]
                    k = len(a)
                    if not k: continue
                    mu = a.mean(axis=0)
                    delta = mu - means[arm]
                    new = counts[arm] + k
                    m2[arm] += ((a-mu)**2).sum(axis=0) + delta**2*counts[arm]*k/new
                    means[arm] += delta*k/new
                    counts[arm] = new
            if min(counts) < 2: raise ValueError('Insufficient assignment counts')
            sd = np.sqrt(m2/(counts[:,None]-1))
            den = np.sqrt((sd[0]**2+sd[1]**2)/2)
            if (den == 0).any(): raise ValueError('Undefined SMD')
            smd = (means[1]-means[0])/den
            rows = [dict(feature=f, treated_mean=means[1,j], control_mean=means[0,j],
                         treated_sd=sd[1,j], control_sd=sd[0,j], treated_n=int(counts[1]),
                         control_n=int(counts[0]), smd=smd[j], abs_smd=abs(smd[j]),
                         flag_above_002=bool(abs(smd[j])>.02), flag=bool(abs(smd[j])>.1))
                    for j,f in enumerate(FEATURES)]
            table('01_balance.csv', rows)
            dump('01_verdict.json', dict(rows=n, control_n=int(counts[0]), treated_n=int(counts[1]),
                                       share_treated=float(counts[1]/n), balance_pass=bool((abs(smd)<=.1).all()),
                                       above_002=[f for f,s in zip(FEATURES,smd) if abs(s)>.02]))
            parts=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="550" viewBox="0 0 900 550">',
                   '<rect width="900" height="550" fill="white"/>',
                   '<g font-family="Arial" font-size="15" fill="#222">',
                   '<text x="70" y="30">Feature balance: treated minus control</text>']
            extent=max(.12,float(abs(smd).max())*1.15)
            def px(v): return 470+v*(350/extent)
            for cut in [-.1,-.02,0,.02,.1]:
                p=px(cut)
                parts += [f'<line x1="{p}" x2="{p}" y1="50" y2="480" stroke="#aaa" stroke-dasharray="4 4"/>',
                          f'<text x="{p-18}" y="505">{cut:g}</text>']
            for j,(f,s) in enumerate(zip(FEATURES,smd)):
                y=70+j*35
                parts += [f'<text x="70" y="{y+5}">{f}</text>',
                          f'<circle cx="{px(s)}" cy="{y}" r="5" fill="'+('#b33' if abs(s)>.1 else '#176b8c')+'"/>']
            parts += ['<text x="240" y="535">Standardised mean difference; guides at ±0.02 and ±0.1</text></g></svg>']
            path('01_balance.svg').write_text('\n'.join(parts),encoding='utf-8')
            print(pd.DataFrame(rows).to_string(index=False), flush=True)
            print(f'Load and retention: {n} rows; treated {counts[1]}; control {counts[0]}; share treated {counts[1]/n}; no removals', flush=True)
            gate_balance()

        run(main, '01')


    def stage_02():
        def main():
            gate_balance()
            log('02 ITT', 'Unpooled normal difference CI; log-rate-ratio lift CI; z=1.96. No p-values.')
            counts=np.zeros(2,dtype=np.int64)
            events=np.zeros((2,2),dtype=np.int64)
            n=0
            for df in chunks(['treatment','visit','conversion']):
                n+=len(df)
                t=df.treatment.to_numpy()
                for arm in [0,1]:
                    mask=t==arm
                    counts[arm]+=np.count_nonzero(mask)
                    for j,y in enumerate(['visit','conversion']):
                        events[arm,j]+=df[y].to_numpy()[mask].sum(dtype=np.int64)
            rows=[]
            raw=[]
            for j,y in enumerate(['visit','conversion']):
                rows.append(dict(outcome=y, outcome_role='primary' if y=='visit' else 'secondary',
                                 **rates_effect(counts[1],counts[0],events[1,j],events[0,j])))
            for arm in [0,1]:
                raw.append(dict(treatment=arm,users=int(counts[arm]),visits=int(events[arm,0]),
                                conversions=int(events[arm,1]),conversion_role='secondary'))
            table('02_itt.csv',rows)
            table('02_counts.csv',raw)
            print(pd.DataFrame(rows).to_string(index=False),flush=True)
            print(f'Load and retention: {n}; binary validation passed; no removals',flush=True)

        run(main, '02')


    def stage_03():
        def fit_moments(xtx, xty, meat, n):
            k = len(xtx)
            inv = np.linalg.solve(xtx, np.eye(k))
            beta = inv @ xty
            cov = np.stack([n/(n-k) * inv @ m @ inv for m in meat])
            return beta, cov

        def synthetic_check():
            rng = np.random.default_rng(SEED)
            x = np.column_stack([np.ones(311), rng.integers(0,2,311), rng.normal(size=(311,12))])
            y = rng.integers(0,2,(311,2)).astype(float)
            xtx = x.T@x
            xty = x.T@y
            b = np.linalg.solve(xtx,xty)
            resid = y-x@b
            meat = np.stack([x.T@(x*resid[:,j,None]**2) for j in range(2)])
            beta,cov = fit_moments(xtx,xty,meat,len(x))
            direct,_,_,_ = np.linalg.lstsq(x,y,rcond=None)
            pinv = np.linalg.pinv(x)
            ref = np.stack([(pinv*resid[:,j]**2)@pinv.T*len(x)/(len(x)-x.shape[1]) for j in range(2)])
            error_b = float(abs(beta-direct).max())
            error_c = float(abs(cov-ref).max())
            if error_b > 1e-10 or error_c > 1e-10: raise ValueError('Synthetic HC1 verification failed')
            dump('03_validation.json',dict(test='Synthetic full-rank design vs lstsq and pseudoinverse sandwich; no dataset subsampling',
                                          max_coefficient_error=error_b,max_covariance_error=error_c,passed=True))

        def main():
            gate_balance()
            log('03 regression', 'NumPy streaming OLS with HC1, full sample; feature centering/scaling is a reversible reparameterization. Authorized package set supersedes statsmodels proposal.')
            synthetic_check()
            balance = pd.read_csv(path('01_balance.csv')).set_index('feature').loc[FEATURES]
            n0 = int(balance.control_n.iloc[0]); n1 = int(balance.treated_n.iloc[0]); expected=n0+n1
            center = (n0*balance.control_mean.to_numpy()+n1*balance.treated_mean.to_numpy())/expected
            variance = ((n0-1)*balance.control_sd.to_numpy()**2+(n1-1)*balance.treated_sd.to_numpy()**2
                        +n0*(balance.control_mean.to_numpy()-center)**2+n1*(balance.treated_mean.to_numpy()-center)**2)/expected
            scale=np.sqrt(variance)
            if (scale<=0).any(): raise ValueError('Degenerate adjustment feature')
            def design(df):
                x=np.empty((len(df),14),dtype=np.float64)
                x[:,0]=1; x[:,1]=df.treatment.to_numpy()
                x[:,2:]=(df[FEATURES].to_numpy(dtype=np.float64)-center)/scale
                return x
            xtx=np.zeros((14,14)); xty=np.zeros((14,2)); n=0
            for df in chunks(['treatment','visit','conversion']+FEATURES):
                x=design(df); y=df[['visit','conversion']].to_numpy(dtype=np.float64)
                xtx+=x.T@x; xty+=x.T@y; n+=len(df)
            print(f'Regression first pass: loaded {n}, retained {n}; no row removal',flush=True)
            if n!=expected: raise ValueError('Row count mismatch')
            condition=float(np.linalg.cond(xtx))
            if not np.isfinite(condition) or condition>1e12: raise ValueError('Ill-conditioned model; stop instead of changing controls')
            beta=np.linalg.solve(xtx,xty)
            meat=np.zeros((2,14,14)); n2=0
            for df in chunks(['treatment','visit','conversion']+FEATURES):
                x=design(df); residual=df[['visit','conversion']].to_numpy(dtype=np.float64)-x@beta
                for j in range(2): meat[j]+=x.T@(x*residual[:,j,None]**2)
                n2+=len(df)
            if n2!=n: raise ValueError('Second-pass count mismatch')
            beta,cov=fit_moments(xtx,xty,meat,n)
            itt=pd.read_csv(path('02_itt.csv')).set_index('outcome')
            rows=[]; coefficients=[]
            for j,y in enumerate(['visit','conversion']):
                se=float(np.sqrt(cov[j,1,1])); b=float(beta[1,j])
                rows.append(dict(outcome=y,outcome_role='primary' if y=='visit' else 'secondary',n=n,k=14,
                                 model='Linear probability model: treatment + f0..f11, intercept, NumPy OLS, HC1',
                                 treatment_pp=100*b,ci_low_pp=100*(b-Z*se),ci_high_pp=100*(b+Z*se),se_pp=100*se,
                                 itt_pp=float(itt.loc[y,'effect_pp']),itt_ci_low_pp=float(itt.loc[y,'ci_low_pp']),
                                 itt_ci_high_pp=float(itt.loc[y,'ci_high_pp']),gap_pp=100*b-float(itt.loc[y,'effect_pp'])))
                for k,label in enumerate(['intercept','treatment']+FEATURES):
                    coefficients.append(dict(outcome=y,outcome_role='primary' if y=='visit' else 'secondary',
                                             term=label,coefficient_standardized_design=float(beta[k,j]),
                                             hc1_se=float(np.sqrt(cov[j,k,k]))))
            table('03_regression.csv',rows)
            table('03_coefficients.csv',coefficients)
            dump('03_diagnostics.json',dict(rows=n,second_pass_rows=n2,condition_number_xtx=condition,
                                           center=center.tolist(),scale=scale.tolist(),features=FEATURES,
                                           full_sample=True,backend='NumPy; user-authorized package restriction',covariance='HC1'))
            print(pd.DataFrame(rows).to_string(index=False),flush=True)
            print(f'Regression second pass: loaded {n2}, retained {n2}; no row removal',flush=True)

        run(main, '03')


    def stage_04():
        import gc

        AMENDMENT = ('Post-inspection empty-median-group amendment: exclude empty <= median or > median feature groups; '
                     'retain all users, no replacement cutoff; Holm separately over actual tested features per outcome. '
                     ''
                     'The generated split audit records the current diagnostics.')

        def holm(p):
            p=np.asarray(p,float)
            order=np.argsort(p,kind='stable')
            adjusted=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
            out=np.empty(len(p)); out[order]=adjusted
            return out

        def synthetic_check():
            ns=np.array([[100,110],[120,130]])
            es=np.array([[10,20],[25,40]])
            xs=[]; ys=[]
            for h in [0,1]:
                for t in [0,1]:
                    xs.extend([[1,t,h,t*h]]*int(ns[h,t]))
                    ys.extend([1]*int(es[h,t])+[0]*int(ns[h,t]-es[h,t]))
            x=np.array(xs,float); y=np.array(ys,float)
            b=np.linalg.lstsq(x,y,rcond=None)[0]
            residual=y-x@b; inv=np.linalg.inv(x.T@x)
            cov=len(y)/(len(y)-4)*inv@(x.T@(x*residual[:,None]**2))@inv
            p=es/ns
            effect=p[1,1]-p[1,0]-p[0,1]+p[0,0]
            se=np.sqrt(len(y)/(len(y)-4)*np.sum(p*(1-p)/ns))
            be=float(abs(effect-b[3])); ce=float(abs(se**2-cov[3,3]))
            he=float(abs(holm([.01,.04,.03])-np.array([.03,.06,.06])).max())
            if max(be,ce,he)>1e-10: raise ValueError('Synthetic saturated-model or Holm check failed')
            dump('04_validation.json',dict(test='Synthetic saturated OLS/HC1 vs cell formula; known Holm example',
                                          coefficient_error=be,variance_error=ce,holm_error=he,passed=True))

        def summary(allrows, groups, audit):
            checks=json.loads(path('00_checks.json').read_text())
            balance=json.loads(path('01_verdict.json').read_text())
            itt=pd.read_csv(path('02_itt.csv'))
            reg=pd.read_csv(path('03_regression.csv'))
            lines=['# Autonomous analysis summary', '',
                   'All estimates use the complete released sample, comparing assignment to treatment with assignment to control. '
                   'Visit is primary; conversion is secondary. Features are anonymised and have no known meanings.', '',
                   f"The loaded sample contains {checks['rows']:,} users; treatment share is {checks['share_treated']:.6%}, "
                   f"mean visit is {checks['mean_visit']:.6%}, and mean conversion is {checks['mean_conversion']:.6%}. "
                   'No missing or invalid values were found in the analysis columns. No users were removed. '
                   'Exposure exists; its values were not read. Source: results/autonomous/autonomous_00_checks.json, '
                   'produced by code/autonomous.py.', '',
                   '## Balance', '',
                   ('Balance passes the planned absolute-SMD threshold.' if balance['balance_pass'] else 'Balance fails the planned threshold; no causal claim stands.'),
                   'Features above absolute SMD 0.02: '+(', '.join(balance['above_002']) or 'none')+'. '
                   'Source: results/autonomous/autonomous_01_balance.csv and results/autonomous/autonomous_01_verdict.json, produced by code/autonomous.py. '
                   'These lower-threshold flags indicate residual feature imbalance below the plan failure threshold; '
                   'all original features remain in the regression adjustment. The data do not establish why these imbalances arose. '
                   'Small SMDs support observed balance but cannot prove random assignment.', '',
                   '## Intention-to-treat effects', '',
                   '| Outcome | Treated users / events | Control users / events | Treated rate | Control rate | Effect (pp), 95% CI | Relative lift, 95% CI |',
                   '|---|---:|---:|---:|---:|---|---|']
            for _,r in itt.iterrows():
                label=r.outcome+(' (secondary)' if r.outcome=='conversion' else ' (primary)')
                lines.append(f'| {label} | {int(r.treated_n):,} / {int(r.treated_events):,} | '
                             f'{int(r.control_n):,} / {int(r.control_events):,} | {r.treated_rate_pct:.4f}% | '
                             f'{r.control_rate_pct:.4f}% | {r.effect_pp:.3f} [{r.ci_low_pp:.3f}, {r.ci_high_pp:.3f}] | '
                             f'{r.relative_lift_pct:.1f}% [{r.lift_ci_low_pct:.1f}%, {r.lift_ci_high_pct:.1f}%] |')
            lines += ['', 'Source: results/autonomous/autonomous_02_itt.csv and results/autonomous/autonomous_02_counts.csv, produced by code/autonomous.py.']
            for _,r in itt.iterrows():
                includes=bool(r.ci_low_pp<=0<=r.ci_high_pp)
                lines.append(f"The {r.outcome}"+(' (secondary)' if r.outcome=='conversion' else ' (primary)')+
                             f" absolute-effect confidence interval {'includes' if includes else 'excludes'} zero.")
            visit=itt[itt.outcome=='visit'].iloc[0]
            if visit.ci_low_pp<=0<=visit.ci_high_pp or not balance['balance_pass']:
                lines.append('The plan falsifier is triggered: no causal claim stands.')
            else:
                lines.append('The balance and visit-interval falsifiers are not triggered. Interpret the assignment contrast as the ITT effect '
                             'of the campaign in this released sample, subject to the random-assignment premise and the privacy-subsampling limitation below.')
            lines += ['', '## Regression versus difference in means', '',
                      '| Outcome | Adjusted effect (pp), 95% CI | Difference in means (pp) | Adjusted minus unadjusted (pp) |',
                      '|---|---|---:|---:|']
            for _,r in reg.iterrows():
                label=r.outcome+(' (secondary)' if r.outcome=='conversion' else ' (primary)')
                lines.append(f'| {label} | {r.treatment_pp:.3f} [{r.ci_low_pp:.3f}, {r.ci_high_pp:.3f}] | '
                             f'{r.itt_pp:.3f} | {r.gap_pp:.6f} |')
            lines += ['', 'Source: results/autonomous/autonomous_03_regression.csv, produced by code/autonomous.py. '
                      'These gaps quantify the change after linear adjustment for the original features. '
                      'With an intercept and treatment indicator, the unadjusted arm contrast equals the fitted treatment coefficient '
                      'plus the fitted linear contributions of between-arm feature differences. Adjustment removes those contributions; '
                      'the final audit verifies this identity. The anonymised features do not establish a substantive explanation for the gaps. '
                      'NumPy computes the same OLS model and full-sample HC1 covariance under the user-authorized package restriction.', '',
                      '## Heterogeneity', '', AMENDMENT, '',
                      'Excluded features: '+', '.join(a['feature'] for a in audit if a['status']=='excluded')+'. '
                      'The split audit records every median, exact-tie count and group size. Ties belong to the lower group. '
                      'Source: results/autonomous/autonomous_04_split_audit.csv and results/autonomous/autonomous_04_amendment.json, produced by code/autonomous.py.']
            for y in ['visit','conversion']:
                family=[r for r in allrows if r['outcome']==y and r['status']=='tested']
                survived=[r for r in family if r['holm_survives']]
                role='primary' if y=='visit' else 'secondary'
                lines += ['', f"For {y} ({role}), Holm correction covers {len(family)} tested interactions. "
                          'Surviving features: '+(', '.join(r['feature'] for r in survived) or 'none')+'.', '',
                          '| Feature | High-minus-low treatment effect (pp), 95% CI | Holm-adjusted p |',
                          '|---|---|---:|']
                for r in survived:
                    lines.append(f"| {r['feature']} | {r['interaction_pp']:.3f} [{r['ci_low_pp']:.3f}, {r['ci_high_pp']:.3f}] | {r['holm_p_display']} |")
                if not survived: lines.append('| None | — | — |')
            lines += ['', 'Source: results/autonomous/autonomous_04_heterogeneity.csv, produced by code/autonomous.py. '
                      'Zero numeric p-values indicate floating-point underflow; display columns provide bounds. '
                      'Confidence intervals are pointwise, not multiplicity-adjusted. '
                      'Only surviving Holm results support a difference between the specified groups within the relevant outcome family. '
                      'The group-specific absolute effects and relative lifts, with confidence intervals and raw counts, '
                      'are in results/autonomous/autonomous_04_group_effects.csv, produced by the same script.', '',
                      '## Limits', '',
                      'The dataset README states that non-uniform privacy subsampling prevents recovery of the original campaign incrementality. '
                      'The reported contrasts describe this released sample; I am not sure how well they represent the original campaign population. '
                      'The source does not define the outcomes beyond their binary labels or specify a measurement window. '
                      'The anonymised features cannot be interpreted substantively. '
                      'Empty-group exclusions were adopted after inspection, so the resulting subgroup analysis is not wholly prespecified. '
                      'Failure to survive correction is not proof of equal effects. '
                      'With this sample size, assess absolute effect sizes and uncertainty rather than p-values alone. '
                      'No exposure-conditioned estimate, alternative split, additional subgroup search, or uplift model was run. '
                      'The exact deployed agent model identifier was not exposed by this runtime and is recorded as unavailable in results/autonomous/run_log.md.', '']
            path('summary.md').write_text('\n'.join(lines),encoding='utf-8')

        def manifest():
            records=[]
            for p in sorted(OUT.glob('autonomous_*')):
                if not p.is_file(): continue
                if p.name=='autonomous_manifest.csv': continue
                token=p.name.removeprefix('autonomous_').split('_')[0]
                scripts={'00':'code/autonomous.py','01':'code/autonomous.py',
                         '02':'code/autonomous.py','03':'code/autonomous.py',
                         '04':'code/autonomous.py'}
                producer=scripts.get(token,'code/autonomous.py')
                exported=p.name if p.name!='autonomous_summary.md' else 'autonomous_summary.md'
                records.append(dict(file=exported,source='results/autonomous/'+p.name,producing_script=producer))
            records += [dict(file='run_log.md',source='results/autonomous/run_log.md',producing_script='code/autonomous.py through code/autonomous.py via code/autonomous.py'),
                        dict(file='manifest.csv',source='results/autonomous/autonomous_manifest.csv',producing_script='code/autonomous.py')]
            table('manifest.csv',records)

        def final_audit(allrows, groups, audit):
            import xml.etree.ElementTree as ET
            counts=pd.read_csv(path('02_counts.csv')).set_index('treatment')
            n=int(counts.users.sum())
            checks=[]
            itt=pd.read_csv(path('02_itt.csv')).set_index('outcome')
            itt_checks={}
            for y,eventcol in [('visit','visits'),('conversion','conversions')]:
                nt=int(counts.loc[1,'users']); nc=int(counts.loc[0,'users'])
                et=int(counts.loc[1,eventcol]); ec=int(counts.loc[0,eventcol])
                pt=et/nt; pc=ec/nc
                effect=100*(pt-pc)
                se=100*math.sqrt(pt*(1-pt)/nt+pc*(1-pc)/nc)
                lift=100*(pt/pc-1)
                lse=math.sqrt((1-pt)/et+(1-pc)/ec)
                expected={'effect_pp':effect,'ci_low_pp':effect-Z*se,'ci_high_pp':effect+Z*se,
                          'relative_lift_pct':lift,
                          'lift_ci_low_pct':100*(math.exp(math.log(pt/pc)-Z*lse)-1),
                          'lift_ci_high_pct':100*(math.exp(math.log(pt/pc)+Z*lse)-1)}
                error=max(abs(v-float(itt.loc[y,k])) for k,v in expected.items())
                if error>1e-10: raise ValueError('ITT counts/interval consistency failed')
                itt_checks[y]=error
            balance=pd.read_csv(path('01_balance.csv')).set_index('feature').loc[FEATURES]
            coef=pd.read_csv(path('03_coefficients.csv'))
            reg=pd.read_csv(path('03_regression.csv')).set_index('outcome')
            diag=json.loads(path('03_diagnostics.json').read_text())
            mean_gap=(balance.treated_mean.to_numpy()-balance.control_mean.to_numpy())/np.array(diag['scale'])
            gap_checks={}
            for y in ['visit','conversion']:
                c=coef[coef.outcome==y].set_index('term').loc[FEATURES,'coefficient_standardized_design'].to_numpy()
                error=abs(float(-100*mean_gap@c)-float(reg.loc[y,'gap_pp']))
                if error>1e-8: raise ValueError('Linear adjustment gap identity failed')
                gap_checks[y]=error
            for r in allrows:
                if r['status']=='excluded':
                    if any(r[k] is not None for k in ['interaction_pp','raw_p','holm_p','holm_survives']):
                        raise ValueError('Excluded interaction has a test result')
                    continue
                pair=[g for g in groups if g['feature']==r['feature'] and g['outcome']==r['outcome']]
                if len(pair)!=2: raise ValueError('Missing subgroup results')
                eventcol='visits' if r['outcome']=='visit' else 'conversions'
                for arm,prefix in [(0,'control'),(1,'treated')]:
                    if sum(g[prefix+'_n'] for g in pair)!=int(counts.loc[arm,'users']):
                        raise ValueError('Subgroup arm counts do not conserve full sample')
                    if sum(g[prefix+'_events'] for g in pair)!=int(counts.loc[arm,eventcol]):
                        raise ValueError('Subgroup events do not conserve full sample')
                delta=pair[1]['effect_pp']-pair[0]['effect_pp']
                if abs(delta-r['interaction_pp'])>1e-10: raise ValueError('Interaction/group effect inconsistency')
                checks.append(dict(outcome=r['outcome'],feature=r['feature'],count_conservation=True,
                                   event_conservation=True,interaction_error_pp=abs(delta-r['interaction_pp'])))
            for a in audit:
                if a['low_n']+a['high_n']!=n: raise ValueError('Median split count mismatch')
            svg=ET.parse(path('01_balance.svg'))
            if len(svg.findall('.//{http://www.w3.org/2000/svg}circle'))!=len(FEATURES):
                raise ValueError('Balance SVG does not contain all features')
            dump('04_final_audit.json',dict(passed=True,rows=n,all_candidates_preserved=True,
                                           excluded_have_no_tests=True,balance_svg_valid=True,
                                           itt_recomputation_max_error=itt_checks,
                                           regression_gap_identity_error_pp=gap_checks,split_checks=checks))

        def main():
            gate_balance()
            log('04 heterogeneity', 'Saturated treatment/high/interaction model with HC1 from exact cell moments. '+AMENDMENT)
            synthetic_check()
            n=json.loads(path('00_checks.json').read_text())['rows']
            medians={}; audit=[]
            matrix=np.empty((len(FEATURES),n),dtype=np.float32); pos=0
            for df in chunks(FEATURES):
                matrix[:,pos:pos+len(df)]=df[FEATURES].to_numpy().T; pos+=len(df)
            if pos!=n: raise ValueError('Median-pass count mismatch')
            print(f'Median pass: loaded {pos}, retained {pos}; no row removals',flush=True)
            for idx,f in enumerate(FEATURES):
                values=matrix[idx]
                lo=(n-1)//2; hi=n//2
                values.partition((lo,hi))
                median=(float(values[lo])+float(values[hi]))/2
                # Compare in float64 so an even-sample midpoint is not rounded back to float32.
                # Comparisons use bounded chunks, preserving the requested feature storage type.
                equal=low=0
                for start in range(0,n,CHUNK):
                    a=values[start:start+CHUNK].astype(np.float64)
                    equal+=int(np.count_nonzero(a==median)); low+=int(np.count_nonzero(a<=median))
                high=n-low
                medians[f]=median
                audit.append(dict(feature=f,median=median,exact_median_n=equal,low_n=low,high_n=high,
                                  ties_side='low (<= median)',status='tested' if low and high else 'excluded',
                                  exclusion_reason='' if low and high else 'empty median group; post-inspection rule',
                                  amendment_status='post-inspection',rows=n))
                print(f'{f}: full-sample rows {pos}; median {median:.17g}; ties {equal}; low {low}; high {high}; no user removals',flush=True)
                del values
            del matrix; gc.collect()
            table('04_split_audit.csv',audit)
            eligible=[r['feature'] for r in audit if r['status']=='tested']
            if not eligible: raise ValueError('No eligible feature splits')
            counts={f:np.zeros((2,2),dtype=np.int64) for f in eligible}
            events={f:np.zeros((2,2,2),dtype=np.int64) for f in eligible}
            seen=0
            for df in chunks(['treatment','visit','conversion']+eligible):
                t=df.treatment.to_numpy(dtype=np.int64)
                for f in eligible:
                    h=(df[f].to_numpy(dtype=np.float64)>medians[f]).astype(np.int64)
                    cell=2*h+t
                    counts[f]+=np.bincount(cell,minlength=4).reshape(2,2)
                    for j,y in enumerate(['visit','conversion']):
                        events[f][:,:,j]+=np.bincount(cell,weights=df[y].to_numpy(),minlength=4).astype(np.int64).reshape(2,2)
                seen+=len(df)
            if seen!=n: raise ValueError('Cell-pass count mismatch')
            allrows=[]; groups=[]
            for j,y in enumerate(['visit','conversion']):
                family=[]
                for a in audit:
                    f=a['feature']
                    row=dict(outcome=y,outcome_role='primary' if y=='visit' else 'secondary',**a,
                             family_size=len(eligible),model='outcome ~ intercept + treatment + high + treatment:high; HC1',
                             interaction_pp=None,ci_low_pp=None,ci_high_pp=None,hc1_se_pp=None,
                             raw_p=None,raw_p_underflow=None,raw_p_display=None,
                             holm_p=None,holm_p_display=None,holm_survives=None)
                    if f in eligible:
                        ns=counts[f]; es=events[f][:,:,j]
                        if (ns<=0).any() or (es<=0).any() or (es>=ns).any():
                            raise ValueError(f'{f} {y}: assignment/event/non-event cell absent; stop')
                        rate=es/ns
                        interaction=rate[1,1]-rate[1,0]-rate[0,1]+rate[0,0]
                        # Saturated four-cell model: each cell contributes p(1-p)/ncell to HC0.
                        # HC1 multiplies the full model covariance by n/(n-4).
                        se=float(np.sqrt(n/(n-4)*np.sum(rate*(1-rate)/ns)))
                        p=math.erfc(abs(float(interaction))/se/math.sqrt(2))
                        row.update(interaction_pp=float(100*interaction),ci_low_pp=float(100*(interaction-Z*se)),
                                   ci_high_pp=float(100*(interaction+Z*se)),hc1_se_pp=100*se,raw_p=p,
                                   raw_p_underflow=bool(p==0),
                                   raw_p_display='<1e-300 (underflow)' if p==0 else f'{p:.8g}')
                        family.append(row)
                        for high in [0,1]:
                            groups.append(dict(outcome=y,outcome_role=row['outcome_role'],feature=f,
                                               group='high (> median)' if high else 'low (<= median)',
                                               median=medians[f],family_size=len(eligible),
                                               **rates_effect(ns[high,1],ns[high,0],es[high,1],es[high,0])))
                    allrows.append(row)
                adj=holm([r['raw_p'] for r in family])
                for r,p in zip(family,adj):
                    r['holm_p']=float(p); r['holm_survives']=bool(p<=.05)
                    r['holm_p_display']='<1e-300 (underflow)' if p==0 else f'{p:.8g}'
            table('04_heterogeneity.csv',allrows)
            table('04_group_effects.csv',groups)
            dump('04_amendment.json',dict(amendment=AMENDMENT,rows=n,candidates=FEATURES,tested=eligible,
                                         excluded=[r['feature'] for r in audit if r['status']=='excluded'],
                                         family_sizes={'visit':len(eligible),'conversion_secondary':len(eligible)},
                                         cutoff='exact median of float32 values, calculated in float64 for midpoint',
                                         tie_rule='low <= median; high > median',holm_alpha=.05,
                                         no_user_removals=True))
            final_audit(allrows,groups,audit)
            summary(allrows,groups,audit)
            manifest()
            print(pd.DataFrame(allrows).to_string(index=False),flush=True)
            print(f'Cell pass loaded {seen}, retained {seen}; all usable splits retain all users; no filters, merges or drops',flush=True)

        run(main, '04')


    stage_00()
    stage_01()
    stage_02()
    stage_03()
    stage_04()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Raw Criteo CSV")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/autonomous")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input CSV not found: {args.input}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose an empty output directory for a full run.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_analysis(args.input, args.output_dir)


if __name__ == "__main__":
    main()
