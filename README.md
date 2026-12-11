# A/B Testing Lab for marketplace experiments

[Русская версия](README.ru.md)

I built a pipeline from simulated marketplace events to an experiment report. Events are stored in SQLite, SQL builds user-level metrics, and Python estimates effects and uncertainty. The main question was how the statistical tests behave when the true effect is known.

## Monte Carlo validation

The validation uses 1,000 A/A simulations and 1,000 A/B simulations with 40,000 users each. In the A/B simulations, the treatment increases conversion by 8%. The table reports false positives on A/A runs and the percentage of A/B runs that detected an effect.

| Method | A/A false-positive rate | A/B power |
| --- | ---: | ---: |
| GMV per user, Welch’s t-test | 6.0% | 66.6% |
| GMV per user, CUPED with three pre-period covariates | 5.9% | 78.5% |
| Orders per session, session-level z-test | 13.9% | 98.5% |
| Orders per session, user-level delta method | 5.9% | 95.5% |

CUPED reduced revenue variance by 27% in this simulation. The session-level test assumes independent sessions even though activity is correlated within users. Aggregating the numerator and denominator by user before applying the delta method brought the false-positive rate closer to the nominal 5%.

In a separate [60,000-user case study](results/case_study.md), CUPED adjusted for a chance imbalance in pre-experiment spending. The estimated effect was +6.2% with a 95% interval of [+1.8%, +10.7%].

[Full validation results](results/validation.md) · [Analysis notebook](notebooks/ab_experiment_analysis.ipynb) · [DataLens setup](docs/datalens.md)

![Dashboard with experiment metrics and confidence intervals](figures/dashboard.png)

## Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/ab_experiment_analysis.ipynb
python scripts/run_case_study.py
python scripts/run_validation.py --runs 200
pytest -q
```

The validation command above runs the quick version. Run it without `--runs 200` for the full simulation. The [Russian write-up](README.ru.md) explains the formulas and the assumptions behind the tests.
