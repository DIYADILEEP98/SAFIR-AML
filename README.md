# SAFIR-AML

**Fraud detection with federated learning, transaction graphs and behavioural history**

[Research poster](docs/poster.pdf) · [Model comparison](results/models.csv) · [Research notes](docs/study.md) · [Python pipeline](research/pipeline.py)

I developed **SAFIR-AML** for my thesis at the University of Wollongong in Dubai. I wanted to understand how a fraud detection system could catch suspicious transactions while keeping false alarms manageable for reviewers.

I used transaction histories to identify changes in user behaviour and graph features to trace connections through shared devices and recipients. I combined predictions from several models and designed a decision layer that records the evidence behind each recommendation to **allow**, **review** or **block** a transaction.

**Diya Dileep Ellikkottil** · University of Wollongong in Dubai · Supervised by Abeer Alkhouly

![Eight models ranked by F1, alongside a comparison of five feature sets](docs/comparison.png)

## What I found

I evaluated SAFIR-AML on **100,000 synthetic transactions**, including 5,000 labelled fraud cases. I reserved the first 70% for training, the next 15% for validation and the last 15% for testing, in chronological order. I compared the models on the same subset of test transactions.

| Model | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| XGBoost | **0.9650** | 0.7558 | 0.8477 | 0.9220 |
| CatBoost | 0.6280 | **0.9588** | 0.7590 | 0.9450 |
| Average fusion | 0.9048 | 0.8340 | 0.8680 | 0.9447 |
| **SAFIR, validation-selected** | 0.9177 | 0.8258 | **0.8693** | **0.9459** |

**Precision and recall tell different stories.** CatBoost caught the largest share of fraud cases in this comparison. SAFIR raised precision, reducing the share of false alarms among flagged transactions. Its F1 advantage over average fusion was only 0.0013. These point estimates alone cannot establish a statistically significant advantage.

**The strongest individual feature gain came from transaction graphs.** In a separate [ablation study](results/ablation.csv), I found that adding graph features to the base inputs raised PR-AUC from 0.6431 to 0.9324. Combining all feature groups reached 0.9435.

## Explore in a minute

Download and extract the repository, then open **[docs/index.html](docs/index.html)** locally in a browser. Choose a ranking metric and select a model to see its scores. The page works offline with the reported results. GitHub's file viewer displays the HTML source.

To check the tables, dashboard and Python syntax with the standard library, run from the project root.

```bash
python -m unittest discover -s tests -v
```

## How I built SAFIR-AML

| Stage | Engineering question | Implementation |
|---|---|---|
| Behaviour | Is this unusual for this user? | Prior transaction memory and deviation features |
| Relationships | Which devices or recipients connect transactions? | Graph features derived from training data |
| Prediction | Do the models agree? | Simulated federated clients, tree models and temporal networks |
| Selection | Which operating point fits the task? | Validation-based fusion and threshold selection |
| Review | Which cases need attention? | Uncertainty estimates, harm-aware routing and a reason ledger |

See [research setup and limitations](docs/study.md) for the input contract, model settings and evaluation boundaries. This repository contains the research implementation and reported results. The training CSV is excluded. No live payments are processed.
