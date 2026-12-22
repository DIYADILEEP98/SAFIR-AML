# Study design and reproducibility

**Smart Adaptive Federated Intelligence Framework for Financial Fraud and AML Detection**  
Diya Dileep Ellikkottil · University of Wollongong in Dubai

## Reading the results

We ordered 100,000 synthetic transactions by time and used 70,000 for training, 15,000 for validation and 15,000 for testing. Sequence models need prior observations, so aligned comparisons use a subset. Avoid applying aligned rates to the entire test partition.

| Source in the research report | Export | Interpretation |
|---|---|---|
| Table VI | [Aligned models](../results/models.csv) | Compare experts and fusion at their reported operating points |
| Table VIII | [Tuned candidates](../results/thresholds.csv) | Compare validation-selected thresholds, including 0.9240 for the selected model |
| Table IX | [Feature ablation](../results/ablation.csv) | Compare individual additions to the base features |
| Table XI | [Uncertainty groups](../results/uncertainty.csv) | Inspect where the system concentrates cases for review |

The uncertainty diagnostic groups 1,165 of 13,442 observations as uncertain. Their fraud rate was 60.17%, compared with 0.23% among the remaining 12,277. This is a retrospective observation. A deployment would need separate checks of review capacity and calibration over time.

The [original poster](poster.pdf) agrees on the selected model's headline scores. Several baseline values differ. For example, the poster shows 0.9472 PR-AUC for CatBoost and the aligned report table shows 0.9450. The dashboard consistently uses the report. The available materials do not establish why the figures differ.

## Run the research pipeline

Use an isolated Python environment with a compatible PyTorch build. The dependency list is unpinned. SHAP is optional. The original script was adapted to read configurable input and output paths. It performs computation at module load, so run it as a script.

The expected input is the original preprocessed Stage 3 research CSV with 115 columns, including the binary target `Class`, `timestamp`, and the study's user, entity and context fields. An arbitrary transaction CSV will not be compatible. The data and trained weights are excluded. Only the offline explorer and snapshot tests can run without them.

Windows PowerShell, from the repository root, with the original CSV in the data folder

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:SAFIR_DATA = "data\CLEAN_STAGE3_RESEARCH_READY_DATASET.csv"
$env:SAFIR_OUTPUT = "outputs"
& .\.venv\Scripts\python.exe research\pipeline.py
```

The supplied configuration sets seed 42, sequence length 10, 12 simulated clients, 30 rounds, 5 local epochs, batch size 64 and client fraction 0.8. Use a fresh output directory for each run to preserve earlier tables and plots.

## Limits

- Model scores measure synthetic fraud detection. The study does not independently validate money-laundering detection on confirmed AML cases.
- Federated training is simulated. The experiment does not demonstrate a formal privacy guarantee or a live multi-bank deployment.
- Action labels are decision-support outputs. A reviewer should validate evidence and costs before any operational decision.
- The dashboard and CSVs contain transcribed aggregate results. The included tests validate consistency and syntax. They do not reproduce training or audit every feature for leakage.
