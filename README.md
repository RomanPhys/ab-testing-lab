# A/B Testing Lab

[Русская версия](README.ru.md) (includes formulas, derivations, and repo layout)

A small sandbox for marketplace A/B experiments: users and events are simulated into SQLite, SQL builds the user-level metric mart, and Python runs the statistical tests. The point was to check how standard tests actually behave on Monte Carlo runs where the ground-truth lift is known.

## Monte Carlo check

1,000 A/A and 1,000 A/B simulations, 40,000 users each, with a +8% conversion lift in A/B (`results/validation.md`):

| Method | A/A FPR, % (nominal 5 +/- 1.4) | A/B power, % |
|---|---|---|
| GMV per user, Welch's t-test | 6.0 | 66.6 |
| GMV, CUPED (pre-period GMV) | 6.4 | 76.9 |
| GMV, CUPED (3 pre-period covariates) | 5.9 | 78.5 |
| GMV, Poisson bootstrap (150 runs) | 6.7 | 68.0 |
| GMV, Mann-Whitney | 6.3 | 79.6* |
| Orders/session, naive session-level z-test | 13.9 | 98.5 |
| Orders/session, user-level delta method | 5.9 | 95.5 |

A few takeaways from the runs:

- 3-covariate CUPED cuts revenue variance by 27%, which corresponds to the same power on a 27% smaller sample (or shorter test), pushing power from 66.6% to 78.5%.
- The session-level z-test fires false positives almost 2.8x too often (13.9% vs 5%). Sessions from the same user share an underlying purchase propensity and are correlated, so treating them as independent underestimates variance. Aggregating numerator and denominator per user and applying the delta method fixes calibration.
- *Mann-Whitney has higher power, but it tests stochastic dominance rather than a difference in means, so I would not use it to make revenue decisions.

In a standalone 60,000-user [case study](results/case_study.md) (true lift +8%), a plain t-test missed the effect (p = 0.20) because higher-spending users happened to land in control. Adjusting for pre-period covariates with CUPED recovered +6.2% [+1.8%, +10.7%], p = 0.006.

![Experiment dashboard](figures/dashboard.png)

The full walkthrough (SQL, SRM, MDE, segments, marts, dashboard) is in [notebooks/ab_experiment_analysis.ipynb](notebooks/ab_experiment_analysis.ipynb), and notes on wiring the exported CSVs into Yandex DataLens are in [docs/datalens.md](docs/datalens.md).

## Running locally

```bash
pip install -r requirements.txt
jupyter notebook notebooks/ab_experiment_analysis.ipynb
python scripts/run_case_study.py
python scripts/run_validation.py --runs 200   # drop --runs 200 for the full 1,000-run check (~2.5 min)
pytest -q
