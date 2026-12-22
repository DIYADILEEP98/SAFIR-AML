import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import random
import copy
SHAP_AVAILABLE = False


try:
    import shap
    SHAP_AVAILABLE = True
except Exception as e:
    print("SHAP skipped because it could not be imported.")
    print("Reason:", e)
import matplotlib.pyplot as plt
import os
# =========================================================
# OUTPUT CONTROL + PROFESSIONAL PLOT STYLE
# =========================================================
VERBOSE = False

# Set this depending on what you want
SAVE_FIGURES = True
SHOW_FIGURES = False
# =========================================================
# PROFESSIONAL PLOT STYLE FOR REPORT / POSTER
# =========================================================

PLOT_COLORS = {
    "blue": "#2E86AB",
    "orange": "#F18F01",
    "green": "#2CA58D",
    "red": "#C73E1D",
    "purple": "#6A4C93",
    "grey": "#6C757D",
    "light_grey": "#E9ECEF",
    "dark": "#212529"
}

plt.rcParams.update({
    "figure.figsize": (11, 6.5),
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "lines.linewidth": 2.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.facecolor": "white",
    "figure.facecolor": "white"
})

def style_axis(ax, title=None, xlabel=None, ylabel=None, legend=True):
    if title:
        ax.set_title(title, pad=14, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=10, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=10, fontweight="bold")

    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if legend:
        handles, labels = ax.get_legend_handles_labels()
        if len(handles) > 0:
            ax.legend(frameon=True, fancybox=True, framealpha=0.95)

def add_bar_labels(ax, fmt="{:.2f}", rotation=0, fontsize=9):
    for container in ax.containers:
        ax.bar_label(
            container,
            labels=[
                fmt.format(v.get_height()) if isinstance(v.get_height(), (int, float, np.floating)) else ""
                for v in container
            ],
            padding=3,
            fontsize=fontsize,
            rotation=rotation
        )
def log(msg="", force=False):
    if VERBOSE or force:
        print(msg)

# =========================================================
# POSTER FIGURE CONTROL
# Only these figures will be saved/displayed.
# Everything else will be automatically closed.
# =========================================================

POSTER_KEEP_FIGURES = {
    "FIGURE_1_performance_dashboard.png",
    "FIGURE_2_final_confusion_matrix.png",
    "FIGURE_3_ablation_and_risk_decisions.png",
    "FIGURE_24_top_aml_graph_risk_entities_v2.png",
    "FIGURE_fraud_ring_ego_network.png",
    "FIGURE_9_scenario_false_positive_rate.png",
    "FIGURE_8_safir_policy_harm.png",
    "FIGURE_21_feature_group_contribution.png",

    # New validation graphs
    "FIGURE_31_precision_recall_curves_models.png",
    "FIGURE_32_roc_curves_models.png",
    "FIGURE_33_model_metric_comparison_bar.png",
    "FIGURE_34_model_error_counts_fp_fn.png",
    "FIGURE_35_class_distribution_pie.png",
    "FIGURE_36_safir_action_distribution_pie.png",
    "FIGURE_37_pbml_risk_quantile_fraud_rate.png",
        # Extra validation figures worth saving
    "FIGURE_22_aligned_only_fair_comparison.png",
    "FIGURE_16_calibration_curve.png",
    "FIGURE_10_conformal_uncertainty_width.png",
    "FIGURE_7B_threshold_tradeoff_with_harm.png",
    "FIGURE_23_sequence_model_comparison.png",
    "FIGURE_4_explainability_summary.png",
    "FIGURE_5_drift_summary.png",
}
def finalize_plot(filename=None):
    fig = plt.gcf()

    # Skip all non-poster figures
    if filename is not None and filename not in POSTER_KEEP_FIGURES:
        plt.close(fig)
        return

    plt.tight_layout()

    if SAVE_FIGURES and filename is not None:
        save_path = os.path.join(GRAPH_DIR, filename)
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
            edgecolor="none"
        )
        print(f"Saved figure: {save_path}")

    if SHOW_FIGURES:
        plt.show(block=False)
        plt.pause(1.0)
    else:
        plt.close(fig)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    pairwise_distances_argmin_min,
    brier_score_loss
)

from sklearn.cluster import MiniBatchKMeans
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

# =========================================================
# CONFIG
# =========================================================

file_path = os.environ.get("SAFIR_DATA", "data/CLEAN_STAGE3_RESEARCH_READY_DATASET.csv")

target_col = "Class"
SEQ_LEN = 10
SEED = 42
N_CLIENTS = 12
FED_ROUNDS = 30
LOCAL_EPOCHS = 5
FED_BATCH_SIZE = 64
CLIENT_FRACTION = 0.8

OUTPUT_DIR = os.environ.get("SAFIR_OUTPUT", "outputs")
GRAPH_DIR = os.path.join(OUTPUT_DIR, "research_graphs")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

# =========================================================
# LOAD DATA
# =========================================================

if not os.path.isfile(file_path):
    raise FileNotFoundError(
        f"\nDataset file not found.\n"
        f"Current file_path is:\n{file_path}\n\n"
        f"Fix file_path so it points directly to a .csv file."
    )

df = pd.read_csv(file_path)

print("\nDataset loaded successfully from:")
print(file_path)

# Safety checks
print("\n=== DATASET CHECK ===")
print("Dataset shape:", df.shape)
print("Fraud rate:", round(df[target_col].mean(), 4))
print("Timestamp range:", df["timestamp"].min(), "to", df["timestamp"].max())

if "hour" in df.columns:
    print("Unique hours:", df["hour"].nunique())

if "day_index" in df.columns:
    print("Unique days:", df["day_index"].nunique())

# =========================================================
# REMOVE LEAKAGE FEATURES
# =========================================================
drop_cols = [
    target_col,

    # Multi-task labels: not used as direct fraud input
    "interaction_family",
    "channel_4class",

    # Stage 3 analysis / direct label-like columns
    "fraud_pattern",
    "legitimate_anomaly_candidate",
    "activity_type",

    # ID / identity columns
    "user_id",
    "pseudo_user_id",
    "device_id",
    "merchant_id",
    "beneficiary_id",
    "location_id",
    "pseudo_device_id",
    "pseudo_merchant_id",
    "pseudo_beneficiary_id",
    "pseudo_location_id",

    # Country / categorical context columns
    "user_country",
    "txn_country",

    # Raw time / order / session columns
    "timestamp",
    "event_time",
    "time_index",
    "session_id",
    "global_txn_order",
    "day_real",
    "day_of_week"
]


X_df = df.drop(columns=drop_cols, errors="ignore")
X_df = X_df.select_dtypes(include=[np.number]).fillna(0)
#  REMOVE PCA V FEATURES (V1–V28)
X_df = X_df[[col for col in X_df.columns if not col.startswith("V")]]


y = df[target_col].astype(int)

# =========================================================
# REMOVE CONSTANT FEATURES
# =========================================================
constant_cols = [
    col for col in X_df.columns
    if X_df[col].nunique(dropna=False) <= 1
]

print("\nConstant columns removed:")
print(constant_cols)

X_df = X_df.drop(columns=constant_cols, errors="ignore")

print("\nFinal training feature count:", X_df.shape[1])
# =========================================================
# SINGLE-FEATURE SHORTCUT / LEAKAGE AUDIT
# Checks whether any one feature alone is suspiciously predictive.
# If a single feature has very high AUC, it may be leakage or a shortcut.
# =========================================================

print("\nRunning single-feature shortcut/leakage audit...")

single_feature_rows = []

audit_X = X_df.copy()

for col in audit_X.columns:
    values = audit_X[col].replace([np.inf, -np.inf], np.nan).fillna(0)

    if values.nunique(dropna=False) <= 1:
        continue

    try:
        auc = roc_auc_score(y, values)
        auc_directionless = max(auc, 1 - auc)
        pr_auc = average_precision_score(y, values)

        single_feature_rows.append({
            "feature": col,
            "single_feature_auc_directionless": auc_directionless,
            "single_feature_pr_auc": pr_auc,
            "unique_values": values.nunique(dropna=False)
        })

    except Exception:
        pass

single_feature_audit_df = (
    pd.DataFrame(single_feature_rows)
    .sort_values("single_feature_auc_directionless", ascending=False)
)

single_feature_audit_df["shortcut_warning"] = np.where(
    single_feature_audit_df["single_feature_auc_directionless"] >= 0.85,
    "HIGH_SHORTCUT_RISK",
    np.where(
        single_feature_audit_df["single_feature_auc_directionless"] >= 0.75,
        "MEDIUM_REVIEW_REQUIRED",
        "LOW"
    )
)

single_feature_audit_path = os.path.join(
    OUTPUT_DIR,
    "SINGLE_FEATURE_SHORTCUT_LEAKAGE_AUDIT.csv"
)

single_feature_audit_df.to_csv(single_feature_audit_path, index=False)

print("\n================ SINGLE-FEATURE SHORTCUT AUDIT ================")
print(single_feature_audit_df.head(30).round(4).to_string(index=False))
print("\nSaved to:", single_feature_audit_path)
# =========================================================
# ADD TASK A + TASK C TARGETS
# =========================================================

family_col = "interaction_family"
channel_col = "channel_4class"

le_family = LabelEncoder()
le_channel = LabelEncoder()

y_family = le_family.fit_transform(df[family_col])
y_channel = le_channel.fit_transform(df[channel_col])

print("\nTask A Classes:", list(le_family.classes_))
print("Task B Classes:", list(le_channel.classes_))


# =========================================================
# SPLIT (TIME-BASED)
# =========================================================
n = len(df)
train_end = int(n * 0.7)
val_end = int(n * 0.85)


X_train = X_df.iloc[:train_end]
X_val   = X_df.iloc[train_end:val_end]
X_test  = X_df.iloc[val_end:]
# =========================================================
# USER PAST BEHAVIOUR MEMORY LAYER - PBML
# Learns each user's normal behaviour using only previous transactions.
# This is causal: current-row and future-row information is not used.
# =========================================================

print("\nAdding User Past Behaviour Memory Layer...")

X_train = X_train.copy()
X_val = X_val.copy()
X_test = X_test.copy()

pbml_work = df.reset_index().rename(columns={"index": "original_index"}).copy()
pbml_work["timestamp"] = pd.to_datetime(pbml_work["timestamp"], errors="coerce")
pbml_work = pbml_work.sort_values(["user_id", "timestamp", "original_index"]).reset_index(drop=True)

pbml_features = pd.DataFrame(index=df.index)

# ---------------------------------------------------------
# 1. Prior-only numeric behaviour memory
# ---------------------------------------------------------

numeric_memory_cols = [
    "Amount",
    "txn_velocity",
    "time_gap_minutes",
    "travel_speed"
]

numeric_memory_cols = [c for c in numeric_memory_cols if c in pbml_work.columns]

for col in numeric_memory_cols:
    grp = pbml_work.groupby("user_id")[col]

    prior_mean = grp.transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )

    prior_std = grp.transform(
        lambda s: s.shift(1).expanding(min_periods=2).std()
    )

    prior_min = grp.transform(
        lambda s: s.shift(1).expanding(min_periods=1).min()
    )

    prior_max = grp.transform(
        lambda s: s.shift(1).expanding(min_periods=1).max()
    )

    surprise_z = (
        (pbml_work[col] - prior_mean) /
        (prior_std.replace(0, np.nan) + 1e-6)
    )

    idx = pbml_work["original_index"].values

    pbml_features.loc[idx, f"user_prior_{col}_mean"] = prior_mean.fillna(0).values
    pbml_features.loc[idx, f"user_prior_{col}_std"] = prior_std.fillna(0).values
    pbml_features.loc[idx, f"user_prior_{col}_min"] = prior_min.fillna(0).values
    pbml_features.loc[idx, f"user_prior_{col}_max"] = prior_max.fillna(0).values
    pbml_features.loc[idx, f"user_{col}_surprise_z"] = surprise_z.replace(
        [np.inf, -np.inf],
        0
    ).fillna(0).clip(-10, 10).values

# ---------------------------------------------------------
# 2. User history depth and maturity
# ---------------------------------------------------------

pbml_work["user_history_count_prior"] = (
    pbml_work.groupby("user_id").cumcount()
)

pbml_work["user_is_cold_start"] = (
    pbml_work["user_history_count_prior"] < 5
).astype(int)

pbml_work["user_is_mature_profile"] = (
    pbml_work["user_history_count_prior"] >= 20
).astype(int)

idx = pbml_work["original_index"].values

pbml_features.loc[idx, "pbml_user_history_count_prior"] = pbml_work[
    "user_history_count_prior"
].values

pbml_features.loc[idx, "pbml_user_is_cold_start"] = pbml_work[
    "user_is_cold_start"
].values

pbml_features.loc[idx, "pbml_user_is_mature_profile"] = pbml_work[
    "user_is_mature_profile"
].values

# ---------------------------------------------------------
# 3. Prior-only entity memory
# Detects whether the user has seen this device/merchant/beneficiary/location before.
# ---------------------------------------------------------

def add_prior_entity_memory(entity_col, prefix):
    if entity_col not in pbml_work.columns:
        return

    seen_entities = {}
    prior_unique_counts = []
    novelty_flags = []
    reuse_counts = []

    for uid, ent in zip(pbml_work["user_id"], pbml_work[entity_col]):
        user_seen = seen_entities.setdefault(uid, {})

        prior_unique_counts.append(len(user_seen))
        novelty_flags.append(int(ent not in user_seen and len(user_seen) > 0))
        reuse_counts.append(user_seen.get(ent, 0))

        user_seen[ent] = user_seen.get(ent, 0) + 1

    idx = pbml_work["original_index"].values

    pbml_features.loc[idx, f"pbml_prior_unique_{prefix}_count"] = prior_unique_counts
    pbml_features.loc[idx, f"pbml_new_{prefix}_for_user"] = novelty_flags
    pbml_features.loc[idx, f"pbml_prior_{prefix}_reuse_count"] = reuse_counts


add_prior_entity_memory("pseudo_device_id", "device")
add_prior_entity_memory("pseudo_merchant_id", "merchant")
add_prior_entity_memory("pseudo_beneficiary_id", "beneficiary")
add_prior_entity_memory("pseudo_location_id", "location")

# ---------------------------------------------------------
# 4. Behaviour transition memory
# Detects sudden change in interaction family or channel.
# ---------------------------------------------------------

for cat_col, prefix in [
    ("device_type", "device_type"),
    ("payment_instrument", "payment_instrument")
]:
    if cat_col in pbml_work.columns:
        previous_value = pbml_work.groupby("user_id")[cat_col].shift(1)

        changed_flag = (
            previous_value.notna() &
            (previous_value.astype(str) != pbml_work[cat_col].astype(str))
        ).astype(int)

        idx = pbml_work["original_index"].values
        pbml_features.loc[idx, f"pbml_{prefix}_changed_from_previous"] = changed_flag.values

# ---------------------------------------------------------
# 5. Composite user behavioural surprise score
# This is unsupervised and label-free.
# ---------------------------------------------------------

surprise_cols = [
    c for c in pbml_features.columns
    if c.endswith("_surprise_z")
]

novelty_cols = [
    c for c in pbml_features.columns
    if c.startswith("pbml_new_") or c.endswith("_changed_from_previous")
]

if len(surprise_cols) > 0:
    pbml_features["pbml_numeric_surprise_score"] = (
        pbml_features[surprise_cols].abs().clip(0, 5).mean(axis=1)
    )
else:
    pbml_features["pbml_numeric_surprise_score"] = 0

if len(novelty_cols) > 0:
    pbml_features["pbml_entity_novelty_score"] = (
        pbml_features[novelty_cols].fillna(0).mean(axis=1)
    )
else:
    pbml_features["pbml_entity_novelty_score"] = 0

pbml_features["pbml_user_behavior_memory_risk"] = (
    pbml_features["pbml_numeric_surprise_score"] * 0.60 +
    pbml_features["pbml_entity_novelty_score"] * 0.40
)

# =========================================================
# ADVANCED PBML FEATURES
# These are label-free and prior-only, so they are safe for research.
# =========================================================

# ---------------------------------------------------------
# A. Prior amount percentile
# ---------------------------------------------------------
def prior_percentile_rank(series):
    out = []
    history = []

    for value in series:
        if len(history) == 0:
            out.append(0.5)
        else:
            out.append(np.mean(np.array(history) <= value))
        history.append(value)

    return pd.Series(out, index=series.index)

if "Amount" in pbml_work.columns:
    pbml_work["pbml_amount_prior_percentile"] = (
        pbml_work.groupby("user_id")["Amount"]
        .transform(prior_percentile_rank)
    )

    idx = pbml_work["original_index"].values

    pbml_features.loc[idx, "pbml_amount_prior_percentile"] = (
        pbml_work["pbml_amount_prior_percentile"].fillna(0.5).values
    )

    pbml_features.loc[idx, "pbml_amount_extreme_percentile_flag"] = (
        (pbml_work["pbml_amount_prior_percentile"] >= 0.95).astype(int).values
    )

# ---------------------------------------------------------
# B. Prior time-of-day deviation
# ---------------------------------------------------------
if "hour" in pbml_work.columns:
    prior_hour_mean = (
        pbml_work.groupby("user_id")["hour"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )

    prior_hour_std = (
        pbml_work.groupby("user_id")["hour"]
        .transform(lambda s: s.shift(1).expanding(min_periods=2).std())
    )

    hour_deviation = (
        (pbml_work["hour"] - prior_hour_mean).abs() /
        (prior_hour_std.replace(0, np.nan) + 1e-6)
    )

    idx = pbml_work["original_index"].values

    pbml_features.loc[idx, "pbml_hour_deviation_z"] = (
        hour_deviation.replace([np.inf, -np.inf], 0)
        .fillna(0)
        .clip(0, 10)
        .values
    )

# ---------------------------------------------------------
# C. Prior behavioural entropy
# ---------------------------------------------------------
def prior_entropy_for_user(values):
    counts = {}
    entropies = []

    for v in values:
        total = sum(counts.values())

        if total == 0:
            entropies.append(0)
        else:
            probs = np.array(list(counts.values())) / total
            entropy = -np.sum(probs * np.log2(probs + 1e-12))
            entropies.append(entropy)

        counts[v] = counts.get(v, 0) + 1

    return pd.Series(entropies, index=values.index)

for cat_col, prefix in [
    ("device_type", "device_type"),
    ("payment_instrument", "payment_instrument")
]:
    if cat_col in pbml_work.columns:
        entropy_values = (
            pbml_work.groupby("user_id")[cat_col]
            .transform(prior_entropy_for_user)
        )

        idx = pbml_work["original_index"].values

        pbml_features.loc[idx, f"pbml_prior_{prefix}_entropy"] = (
            entropy_values.fillna(0).values
        )

# ---------------------------------------------------------
# D. Recompute PBML composite risk after adding advanced features
# ---------------------------------------------------------
advanced_pbml_cols = [
    c for c in [
        "pbml_amount_prior_percentile",
        "pbml_amount_extreme_percentile_flag",
        "pbml_hour_deviation_z",
        "pbml_prior_channel_entropy",
        "pbml_prior_device_type_entropy",
        "pbml_prior_family_entropy",
        "pbml_prior_payment_instrument_entropy"
    ]
    if c in pbml_features.columns
]

if len(advanced_pbml_cols) > 0:
    pbml_features["pbml_advanced_behavior_score"] = (
        pbml_features[advanced_pbml_cols]
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
        .mean(axis=1)
    )
else:
    pbml_features["pbml_advanced_behavior_score"] = 0

pbml_features["pbml_user_behavior_memory_risk"] = (
    pbml_features["pbml_numeric_surprise_score"] * 0.50 +
    pbml_features["pbml_entity_novelty_score"] * 0.30 +
    pbml_features["pbml_advanced_behavior_score"] * 0.20
)
# =========================================================
# PBML PERCENTILE RISK FEATURES
# Converts raw user-memory risk into train-based percentile flags.
# This is easier to use in SAFIR explanations and avoids test leakage.
# =========================================================

pbml_train_risk = pbml_features.iloc[:train_end]["pbml_user_behavior_memory_risk"]
pbml_risk_p90 = pbml_train_risk.quantile(0.90)
pbml_risk_p95 = pbml_train_risk.quantile(0.95)

pbml_features["pbml_high_deviation_flag"] = (
    pbml_features["pbml_user_behavior_memory_risk"] >= pbml_risk_p90
).astype(int)

pbml_features["pbml_extreme_deviation_flag"] = (
    pbml_features["pbml_user_behavior_memory_risk"] >= pbml_risk_p95
).astype(int)

def train_based_percentile(values, train_values):
    train_sorted = np.sort(np.asarray(train_values))
    values = np.asarray(values)
    return np.searchsorted(train_sorted, values, side="right") / max(len(train_sorted), 1)

pbml_features["pbml_risk_percentile_train_based"] = train_based_percentile(
    pbml_features["pbml_user_behavior_memory_risk"].values,
    pbml_train_risk.values
)

pbml_features = pbml_features.replace([np.inf, -np.inf], 0).fillna(0)

pbml_cols = list(pbml_features.columns)

# ---------------------------------------------------------
# 6. Add PBML features to train/val/test
# ---------------------------------------------------------

X_train = pd.concat(
    [X_train, pbml_features.iloc[:train_end][pbml_cols]],
    axis=1
)

X_val = pd.concat(
    [X_val, pbml_features.iloc[train_end:val_end][pbml_cols]],
    axis=1
)

X_test = pd.concat(
    [X_test, pbml_features.iloc[val_end:][pbml_cols]],
    axis=1
)

print("User Past Behaviour Memory features added:", len(pbml_cols))

# Optional: save enriched dataset for audit only
pbml_audit_dataset = pd.concat([df, pbml_features], axis=1)

pbml_audit_dataset.to_csv(
    os.path.join(OUTPUT_DIR, "CLEAN_STAGE3_WITH_USER_BEHAVIOUR_MEMORY.csv"),
    index=False
)

print("PBML enriched audit dataset saved.")

# =========================================================
# PBML DIAGNOSTIC: Does user behaviour memory separate fraud?
# This is not the final model. It proves the behavioural memory signal is useful.
# =========================================================

pbml_test_diag = pd.DataFrame({
    "true_label": y.iloc[val_end:].values,
    "pbml_user_behavior_memory_risk": X_test["pbml_user_behavior_memory_risk"].values,
    "pbml_numeric_surprise_score": X_test["pbml_numeric_surprise_score"].values,
    "pbml_entity_novelty_score": X_test["pbml_entity_novelty_score"].values
})

pbml_auc = roc_auc_score(
    pbml_test_diag["true_label"],
    pbml_test_diag["pbml_user_behavior_memory_risk"]
)

pbml_pr_auc = average_precision_score(
    pbml_test_diag["true_label"],
    pbml_test_diag["pbml_user_behavior_memory_risk"]
)

pbml_quantile_summary = pbml_test_diag.groupby(
    pd.qcut(
        pbml_test_diag["pbml_user_behavior_memory_risk"],
        q=5,
        duplicates="drop"
    )
).agg(
    count=("true_label", "count"),
    fraud_rate=("true_label", "mean"),
    avg_memory_risk=("pbml_user_behavior_memory_risk", "mean"),
    avg_numeric_surprise=("pbml_numeric_surprise_score", "mean"),
    avg_entity_novelty=("pbml_entity_novelty_score", "mean")
).reset_index()

pbml_metrics = pd.DataFrame({
    "Metric": [
        "PBML ROC-AUC",
        "PBML PR-AUC",
        "PBML Test Mean Risk"
    ],
    "Value": [
        round(pbml_auc, 4),
        round(pbml_pr_auc, 4),
        round(pbml_test_diag["pbml_user_behavior_memory_risk"].mean(), 4)
    ]
})

print("\n================ USER PAST BEHAVIOUR MEMORY DIAGNOSTIC ================")
print(pbml_metrics.to_string(index=False))
print("\nPBML risk quantile summary:")
print(pbml_quantile_summary.round(4).to_string(index=False))

pbml_metrics.to_csv(
    os.path.join(OUTPUT_DIR, "PBML_USER_MEMORY_METRICS.csv"),
    index=False
)

pbml_quantile_summary.to_csv(
    os.path.join(OUTPUT_DIR, "PBML_USER_MEMORY_QUANTILES.csv"),
    index=False
)

# =========================================================
# TRAIN-ONLY RELATIONAL GRAPH FEATURES
# IDs are used only to build historical relationship statistics.
# Raw IDs are NOT fed into the model.
# =========================================================

print("\nAdding train-only relational graph features...")

rel_df = df.copy()
train_rel = rel_df.iloc[:train_end].copy()

def add_entity_history_features(entity_col, prefix):
    global X_train, X_val, X_test

    if entity_col not in rel_df.columns:
        print(f"Skipping {entity_col}: not found")
        return

    # Publication-safe temporal version:
    # - Training rows receive prior-only entity history, never full-training future aggregates.
    # - Validation/test rows receive frozen statistics computed from the full training period only.
    train_work = train_rel[[entity_col, "user_id", "Amount"]].copy()
    grp = train_work.groupby(entity_col, sort=False)

    count_col = f"{prefix}_train_txn_count"
    unique_col = f"{prefix}_train_unique_users"
    avg_col = f"{prefix}_train_avg_amount"
    std_col = f"{prefix}_train_amount_std"

    prior_count = grp.cumcount()
    prior_amount_sum = grp["Amount"].cumsum() - train_work["Amount"]
    prior_avg = prior_amount_sum / prior_count.replace(0, np.nan)
    prior_std = grp["Amount"].transform(
        lambda s: s.shift(1).expanding(min_periods=2).std()
    )

    seen_users = {}
    prior_unique_users = []
    for ent, uid in zip(train_work[entity_col], train_work["user_id"]):
        users = seen_users.setdefault(ent, set())
        prior_unique_users.append(len(users))
        users.add(uid)

    X_train[count_col] = prior_count.fillna(0).values
    X_train[unique_col] = np.asarray(prior_unique_users, dtype=float)
    X_train[avg_col] = prior_avg.fillna(0).values
    X_train[std_col] = prior_std.fillna(0).values

    # Frozen train-only statistics for future periods.
    entity_stats = train_rel.groupby(entity_col).agg(
        **{
            count_col: ("Class", "count"),
            unique_col: ("user_id", "nunique"),
            avg_col: ("Amount", "mean"),
            std_col: ("Amount", "std")
        }
    ).reset_index()

    entity_stats = entity_stats.fillna(0)

    # Map to validation/test using only train-derived statistics.
    stat_cols = [c for c in entity_stats.columns if c != entity_col]
    stat_map = entity_stats.set_index(entity_col)

    for col in stat_cols:
        X_val[col]   = rel_df.iloc[train_end:val_end][entity_col].map(stat_map[col]).fillna(0).values
        X_test[col]  = rel_df.iloc[val_end:][entity_col].map(stat_map[col]).fillna(0).values

    # relational rarity
    rarity_col = f"{prefix}_relational_rarity"

    X_train[rarity_col] = 1 / (1 + X_train[count_col])
    X_val[rarity_col]   = 1 / (1 + X_val[count_col])
    X_test[rarity_col]  = 1 / (1 + X_test[count_col])


add_entity_history_features("pseudo_device_id", "device")
add_entity_history_features("pseudo_merchant_id", "merchant")
add_entity_history_features("pseudo_beneficiary_id", "beneficiary")

print("Train-only relational graph features added.")
# =========================================================
# REAL AML GRAPH NODE METRICS FOR DASHBOARD + MODEL EVIDENCE
# Builds real graph metrics from train period only and exports CSVs.
# Dashboard will read these instead of demo/default graph values.
# =========================================================

print("\nBuilding real train-only AML graph node metrics...")

import networkx as nx

graph_train = df.iloc[:train_end].copy()

entity_specs = [
    ("pseudo_device_id", "DEVICE"),
    ("pseudo_merchant_id", "MERCHANT"),
    ("pseudo_beneficiary_id", "BENEFICIARY"),
    ("pseudo_location_id", "LOCATION")
]

G = nx.Graph()
edge_rows = []

for idx, row in graph_train.iterrows():
    user_node = f"USER::{row['user_id']}"
    G.add_node(user_node, node_id=user_node, entity_type="USER", raw_id=row["user_id"])

    for col, etype in entity_specs:
        if col not in graph_train.columns:
            continue

        ent = row[col]
        if pd.isna(ent):
            continue

        ent_node = f"{etype}::{ent}"
        G.add_node(ent_node, node_id=ent_node, entity_type=etype, raw_id=ent)

        amount = float(row["Amount"]) if "Amount" in graph_train.columns else 0.0
        fraud = int(row[target_col])

        if G.has_edge(user_node, ent_node):
            G[user_node][ent_node]["txn_count"] += 1
            G[user_node][ent_node]["total_amount"] += amount
            G[user_node][ent_node]["fraud_count"] += fraud
        else:
            G.add_edge(
                user_node,
                ent_node,
                txn_count=1,
                total_amount=amount,
                fraud_count=fraud
            )

# Basic graph metrics
degree_dict = dict(G.degree())
pagerank_dict = nx.pagerank(G, alpha=0.85) if G.number_of_nodes() > 0 else {}
centrality_dict = nx.degree_centrality(G) if G.number_of_nodes() > 1 else {}

node_rows = []

global_fraud_rate = graph_train[target_col].mean()

for node in G.nodes():
    etype = G.nodes[node].get("entity_type", "UNKNOWN")
    raw_id = G.nodes[node].get("raw_id", "")

    connected_users = set()
    total_volume = 0.0
    fraud_count = 0
    txn_count = 0

    for nbr in G.neighbors(node):
        edge_data = G[node][nbr]

        total_volume += edge_data.get("total_amount", 0.0)
        fraud_count += edge_data.get("fraud_count", 0)
        txn_count += edge_data.get("txn_count", 0)

        if str(nbr).startswith("USER::"):
            connected_users.add(nbr)
        if str(node).startswith("USER::") and not str(nbr).startswith("USER::"):
            connected_users.add(node)

    node_fraud_exposure = fraud_count / max(txn_count, 1)
    fraud_lift = (node_fraud_exposure + 1e-6) / (global_fraud_rate + 1e-6)

    # Normalize components safely
    degree_score = min(degree_dict.get(node, 0) / 50.0, 1.0)
    pagerank_score = min(pagerank_dict.get(node, 0) * 20.0, 1.0)
    centrality_score = min(centrality_dict.get(node, 0) * 20.0, 1.0)
    shared_user_score = min(len(connected_users) / 25.0, 1.0)
    volume_score = min(np.log1p(total_volume) / np.log1p(500000), 1.0)
    fraud_lift_score = min(fraud_lift / 5.0, 1.0)

    # Main graph-risk score
    graph_risk = (
        0.20 * degree_score +
        0.15 * pagerank_score +
        0.15 * centrality_score +
        0.20 * shared_user_score +
        0.15 * volume_score +
        0.15 * fraud_lift_score
    )

    node_rows.append({
        "node_id": node,
        "raw_id": raw_id,
        "entity_type": etype,
        "degree": degree_dict.get(node, 0),
        "pagerank": pagerank_dict.get(node, 0),
        "centrality": centrality_dict.get(node, 0),
        "connected_unique_users": len(connected_users),
        "total_volume_routed": total_volume,
        "txn_count": txn_count,
        "fraud_count": fraud_count,
        "node_fraud_exposure": node_fraud_exposure,
        "fraud_lift": fraud_lift,
        "topological_aml_risk": graph_risk,
        "risk_label": (
            "HIGH" if graph_risk >= 0.70 else
            "MEDIUM" if graph_risk >= 0.35 else
            "LOW"
        )
    })

for u, v, data in G.edges(data=True):
    edge_rows.append({
        "source": u,
        "target": v,
        "txn_count": data.get("txn_count", 0),
        "total_amount": data.get("total_amount", 0.0),
        "fraud_count": data.get("fraud_count", 0)
    })

aml_node_metrics = pd.DataFrame(node_rows)
aml_edge_list = pd.DataFrame(edge_rows)

aml_node_metrics.to_csv(
    os.path.join(OUTPUT_DIR, "AML_GRAPH_NODE_METRICS_REAL.csv"),
    index=False
)

aml_edge_list.to_csv(
    os.path.join(OUTPUT_DIR, "AML_GRAPH_EDGE_LIST_REAL.csv"),
    index=False
)

aml_graph_summary = pd.DataFrame([{
    "Nodes": G.number_of_nodes(),
    "Edges": G.number_of_edges(),
    "Users": int((aml_node_metrics["entity_type"] == "USER").sum()),
    "Devices": int((aml_node_metrics["entity_type"] == "DEVICE").sum()),
    "Merchants": int((aml_node_metrics["entity_type"] == "MERCHANT").sum()),
    "Beneficiaries": int((aml_node_metrics["entity_type"] == "BENEFICIARY").sum()),
    "Locations": int((aml_node_metrics["entity_type"] == "LOCATION").sum())
}])

aml_graph_summary.to_csv(
    os.path.join(OUTPUT_DIR, "AML_GRAPH_SUMMARY_REAL.csv"),
    index=False
)

print("Real AML graph node metrics saved:")
print(os.path.join(OUTPUT_DIR, "AML_GRAPH_NODE_METRICS_REAL.csv"))
print(os.path.join(OUTPUT_DIR, "AML_GRAPH_EDGE_LIST_REAL.csv"))
print(os.path.join(OUTPUT_DIR, "AML_GRAPH_SUMMARY_REAL.csv"))

# =========================================================
# MAP REAL GRAPH RISK BACK TO TRANSACTIONS
# These maps replace dashboard demo risk.
# =========================================================

def make_risk_map(entity_type):
    temp = aml_node_metrics[aml_node_metrics["entity_type"] == entity_type].copy()
    return dict(zip(temp["raw_id"].astype(str), temp["topological_aml_risk"]))

device_graph_risk_map = make_risk_map("DEVICE")
merchant_graph_risk_map = make_risk_map("MERCHANT")
beneficiary_graph_risk_map = make_risk_map("BENEFICIARY")
location_graph_risk_map = make_risk_map("LOCATION")

def add_real_graph_risk_features(frame):
    out = pd.DataFrame(index=frame.index)

    out["device_graph_risk"] = (
        frame["pseudo_device_id"].astype(str).map(device_graph_risk_map).fillna(0)
        if "pseudo_device_id" in frame.columns else 0
    )

    out["merchant_graph_risk"] = (
        frame["pseudo_merchant_id"].astype(str).map(merchant_graph_risk_map).fillna(0)
        if "pseudo_merchant_id" in frame.columns else 0
    )

    out["beneficiary_graph_risk"] = (
        frame["pseudo_beneficiary_id"].astype(str).map(beneficiary_graph_risk_map).fillna(0)
        if "pseudo_beneficiary_id" in frame.columns else 0
    )

    out["location_graph_risk"] = (
        frame["pseudo_location_id"].astype(str).map(location_graph_risk_map).fillna(0)
        if "pseudo_location_id" in frame.columns else 0
    )

    out["txn_aml_graph_risk"] = out[
        ["device_graph_risk", "merchant_graph_risk", "beneficiary_graph_risk", "location_graph_risk"]
    ].max(axis=1)

    return out

real_graph_train = add_real_graph_risk_features(df.iloc[:train_end])
real_graph_val = add_real_graph_risk_features(df.iloc[train_end:val_end])
real_graph_test = add_real_graph_risk_features(df.iloc[val_end:])

X_train = pd.concat([X_train, real_graph_train], axis=1)
X_val = pd.concat([X_val, real_graph_val], axis=1)
X_test = pd.concat([X_test, real_graph_test], axis=1)

print("Real AML graph-risk features added to X_train, X_val, and X_test.")
# =========================================================
# TRAIN-ONLY CLUSTERING FEATURES - NO TEST DISTRIBUTION LEAKAGE
# =========================================================
print("\nAdding train-only clustering/anomaly features...")

# Publication-safe clustering features.
# Avoid using prebuilt risk/trust scores inside unsupervised clustering.
cluster_cols = [
    "Amount",
    "txn_velocity",
    "time_gap_minutes",
    "travel_speed",

    "pbml_user_behavior_memory_risk",
    "pbml_numeric_surprise_score",
    "pbml_entity_novelty_score",
    "pbml_advanced_behavior_score",
    "pbml_user_history_count_prior",
    "pbml_user_is_cold_start",
    "pbml_amount_prior_percentile",
    "pbml_hour_deviation_z",

    "device_graph_risk",
    "merchant_graph_risk",
    "beneficiary_graph_risk",
    "location_graph_risk",
    "txn_aml_graph_risk"
]
cluster_cols = [c for c in cluster_cols if c in X_train.columns]

cluster_scaler = StandardScaler()
cluster_train = cluster_scaler.fit_transform(X_train[cluster_cols].fillna(0))
cluster_val   = cluster_scaler.transform(X_val[cluster_cols].fillna(0))
cluster_test  = cluster_scaler.transform(X_test[cluster_cols].fillna(0))

kmeans = MiniBatchKMeans(
    n_clusters=8,
    random_state=SEED,
    batch_size=2048,
    n_init="auto"
)

X_train = X_train.copy()
X_val = X_val.copy()
X_test = X_test.copy()

X_train["txn_cluster"] = kmeans.fit_predict(cluster_train)
X_val["txn_cluster"] = kmeans.predict(cluster_val)
X_test["txn_cluster"] = kmeans.predict(cluster_test)

_, train_dist = pairwise_distances_argmin_min(cluster_train, kmeans.cluster_centers_)
_, val_dist   = pairwise_distances_argmin_min(cluster_val, kmeans.cluster_centers_)
_, test_dist  = pairwise_distances_argmin_min(cluster_test, kmeans.cluster_centers_)

X_train["txn_cluster_distance"] = train_dist
X_val["txn_cluster_distance"] = val_dist
X_test["txn_cluster_distance"] = test_dist

anomaly_cutoff = np.quantile(train_dist, 0.95)

X_train["cluster_anomaly_flag"] = (train_dist >= anomaly_cutoff).astype(int)
X_val["cluster_anomaly_flag"] = (val_dist >= anomaly_cutoff).astype(int)
X_test["cluster_anomaly_flag"] = (test_dist >= anomaly_cutoff).astype(int)

# rebuild X_df after safe clustering
X_df = pd.concat([X_train, X_val, X_test], axis=0).sort_index()

y_train = y.iloc[:train_end]
y_val   = y.iloc[train_end:val_end]
y_test  = y.iloc[val_end:]

# =========================================================
# TRAIN / VALIDATION / TEST DISTRIBUTION DRIFT AUDIT
# Checks whether future test data differs strongly from training data.
# =========================================================

print("\nRunning train-test drift audit...")

from scipy.stats import ks_2samp

drift_rows = []

for col in X_train.columns:
    train_values = X_train[col].replace([np.inf, -np.inf], np.nan).fillna(0)
    test_values = X_test[col].replace([np.inf, -np.inf], np.nan).fillna(0)

    if train_values.nunique() <= 1:
        continue

    try:
        ks_stat, p_value = ks_2samp(train_values, test_values)

        drift_rows.append({
            "feature": col,
            "ks_statistic": ks_stat,
            "p_value": p_value,
            "train_mean": train_values.mean(),
            "test_mean": test_values.mean(),
            "train_std": train_values.std(),
            "test_std": test_values.std()
        })
    except Exception:
        pass

drift_audit_df = (
    pd.DataFrame(drift_rows)
    .sort_values("ks_statistic", ascending=False)
)

drift_audit_df["drift_level"] = pd.cut(
    drift_audit_df["ks_statistic"],
    bins=[-0.001, 0.1, 0.2, 1.0],
    labels=["LOW", "MEDIUM", "HIGH"]
)

drift_path = os.path.join(OUTPUT_DIR, "TRAIN_TEST_FEATURE_DRIFT_AUDIT.csv")
drift_audit_df.to_csv(drift_path, index=False)

print("\n================ TRAIN-TEST DRIFT AUDIT ================")
print(drift_audit_df.head(25).round(4).to_string(index=False))
print("\nSaved to:", drift_path)

# Validation is deliberately partitioned so calibration, meta-learning,
# conformal calibration, and threshold selection do not reuse the same labels.
VAL_BASE_CAL_END = max(1, int(len(y_val) * 0.33))

# Task A split
y_family_train = y_family[:train_end]
y_family_val   = y_family[train_end:val_end]
y_family_test  = y_family[val_end:]

# Task C split
y_channel_train = y_channel[:train_end]
y_channel_val   = y_channel[train_end:val_end]
y_channel_test  = y_channel[val_end:]
# =========================================================
# GLOBAL NO-SHORTCUT FILTER FOR MAIN FRAUD MODELS
# Removes shortcut-prone engineered/rule/context features from
# the main XGBoost, CatBoost, meta, and downstream models.
# =========================================================

GLOBAL_SHORTCUT_DROP = [
    "context_risk_score",
    "behavior_risk_score",
    "cross_border_score",
    "velocity_amount_risk",
    "trust_amount_gap",
    "risk_score",
    "score",

    "cross_border_flag",
    "new_device_high_amount",
    "new_beneficiary_high_amount",
    "low_trust_high_amount",

    "device_trust_score",
    "merchant_trust_score",
    "device_trust_score_safe",
    "merchant_trust_score_safe",
    "trust_gap",
    "device_freq",
    "merchant_freq",
    "beneficiary_freq",
    "merchant_usage_ratio",
    "beneficiary_usage_ratio",

    "session_txn_count",
    "session_amount_sum",
    "session_amount",
    "session_spending_safe",
    "amount_vs_session",

    "user_avg_amount_dynamic",
    "user_std_amount",
    "user_txn_count_dynamic",
    "rolling_avg_5",
    "rolling_count_5",
    "amount_rank",

    "amount_ratio_safe",
    "amount_zscore_safe",

    "atm_access_score",
    "pos_access_score",
    "web_access_score",
    "app_access_score",
    "qr_usage_score",
    "is_digital",
    "is_remote",
    "is_physical_txn",
    "is_transfer",
    "is_purchase",
    "merchant_involved",

    "new_device_flag",
    "new_beneficiary_flag",
    "spending_spike_flag",
    "is_burst",
    "burst_5",
    "location_change",
    "is_high_travel"
]

dropped_global_shortcut_cols = [
    c for c in GLOBAL_SHORTCUT_DROP
    if c in X_train.columns
]

pd.DataFrame({
    "dropped_feature": dropped_global_shortcut_cols
}).to_csv(
    os.path.join(OUTPUT_DIR, "GLOBAL_NO_SHORTCUT_DROPPED_FEATURES.csv"),
    index=False
)

print("\nGlobal no-shortcut filter dropped features:")
print(dropped_global_shortcut_cols)

X_train = X_train.drop(columns=dropped_global_shortcut_cols, errors="ignore")
X_val   = X_val.drop(columns=dropped_global_shortcut_cols, errors="ignore")
X_test  = X_test.drop(columns=dropped_global_shortcut_cols, errors="ignore")

X_df = pd.concat([X_train, X_val, X_test], axis=0).sort_index()

# =========================================================
# SCALE
# =========================================================
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)
# =========================================================
# SEPARATE FEATURE SET FOR CHANNEL MODEL
# Removes direct channel shortcut features
# =========================================================
# =========================================================
# SEPARATE FEATURE SET FOR FAMILY MODEL
# Removes shortcut-like features that may directly reveal
# transaction family or engineered risk context.
# =========================================================

family_shortcut_cols = [
    # Direct channel/access indicators
    "atm_access_score",
    "pos_access_score",
    "web_access_score",
    "app_access_score",
    "qr_usage_score",
    "is_digital",
    "is_remote",
    "is_physical_txn",
    "is_transfer",
    "is_purchase",
    "merchant_involved",

    # Pre-engineered risk/ratio/context variables
    "amount_ratio_safe",
    "amount_zscore_safe",
    "context_risk_score",
    "behavior_risk_score",
    "cross_border_score",
    "velocity_amount_risk",
    "trust_amount_gap",

    # Trust/frequency features that may use full history
    "device_trust_score",
    "merchant_trust_score",
    "device_trust_score_safe",
    "merchant_trust_score_safe",
    "device_freq",
    "merchant_freq",
    "beneficiary_freq",
    "merchant_usage_ratio",
    "beneficiary_usage_ratio",

    # Rule-like shortcut indicators
    "new_device_high_amount",
    "new_beneficiary_high_amount",
    "low_trust_high_amount",
    "spending_spike_flag",
    "is_burst",
    "burst_5"
]

X_family_df = X_df.drop(columns=family_shortcut_cols, errors="ignore")

X_family_train = X_family_df.iloc[:train_end]
X_family_val   = X_family_df.iloc[train_end:val_end]
X_family_test  = X_family_df.iloc[val_end:]

family_scaler = StandardScaler()
X_family_train_s = family_scaler.fit_transform(X_family_train)
X_family_val_s   = family_scaler.transform(X_family_val)
X_family_test_s  = family_scaler.transform(X_family_test)

print("\nFamily model safe feature count:", X_family_train.shape[1])

channel_shortcut_cols = [
    "atm_access_score",
    "pos_access_score",
    "web_access_score",
    "app_access_score",
    "is_digital",
    "is_remote",
    "is_physical_txn",
    "is_transfer",
    "is_purchase",
    "merchant_involved",
    "qr_usage_score"
]

X_channel_df = X_df.drop(columns=channel_shortcut_cols, errors="ignore")

X_channel_train = X_channel_df.iloc[:train_end]
X_channel_val   = X_channel_df.iloc[train_end:val_end]
X_channel_test  = X_channel_df.iloc[val_end:]

channel_scaler = StandardScaler()
X_channel_train_s = channel_scaler.fit_transform(X_channel_train)
X_channel_val_s   = channel_scaler.transform(X_channel_val)
X_channel_test_s  = channel_scaler.transform(X_channel_test)

# =========================================================
# EVALUATION HELPER FUNCTIONS
# =========================================================

stage_results = []

def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if not np.any(mask):
            continue

        bin_conf = y_prob[mask].mean()
        bin_acc = y_true[mask].mean()
        ece += (mask.mean()) * abs(bin_acc - bin_conf)

    return float(ece)

def evaluate_binary_stage(stage_name, y_true, y_prob, threshold=0.5, print_result=False):
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    result = {
        "Stage": stage_name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob),
        "Brier": brier_score_loss(y_true, y_prob),
        "ECE": expected_calibration_error(y_true, y_prob),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Total": len(y_true),
        "Fraud Support": int(np.sum(y_true)),
        "Legitimate Support": int(len(y_true) - np.sum(y_true))
    }

    stage_results.append(result)

    if print_result or VERBOSE:
        print(f"\n=== {stage_name} ===")
        print(pd.DataFrame([result]).round(4).to_string(index=False))
        print("Confusion Matrix:")
        print(cm)


def evaluate_multiclass_stage(stage_name, y_true, y_pred, print_result=False):
    result = {
        "Stage": stage_name,
        "Threshold": np.nan,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1-score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "ROC-AUC": np.nan,
        "PR-AUC": np.nan,
        "Brier": np.nan,
        "ECE": np.nan,
        "TN": np.nan,
        "FP": np.nan,
        "FN": np.nan,
        "TP": np.nan,
        "Total": len(y_true),
        "Fraud Support": np.nan,
        "Legitimate Support": np.nan
    }

    stage_results.append(result)

    if print_result or VERBOSE:
        print(f"\n=== {stage_name} ===")
        print(pd.DataFrame([result]).round(4).to_string(index=False))
        print("Confusion Matrix:")
        print(confusion_matrix(y_true, y_pred))

    
# =========================================================
# PRIVACY-PRESERVING FEDERATED LEARNING LAYER
# =========================================================
print("\nTraining Federated Fraud Model...")

# Simulated clients using user_id groups
# In real federated learning, each bank/client keeps data locally.
# 🔥 BETTER CLIENT SPLIT (REALISTIC)
client_ids = (
    df["device_type"].astype(str) + "_" +
    (df["hour"] // 6).astype(str)
).astype("category").cat.codes % N_CLIENTS

train_client_ids = client_ids[:train_end]


class FedMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).view(-1)


def get_model_params(model):
    return copy.deepcopy(model.state_dict())


def set_model_params(model, params):
    model.load_state_dict(copy.deepcopy(params))


def average_models_weighted(client_params, client_sizes):
    total_size = sum(client_sizes)
    avg_params = copy.deepcopy(client_params[0])

    for key in avg_params.keys():
        avg_params[key] = client_params[0][key] * (client_sizes[0] / total_size)

        for i in range(1, len(client_params)):
            avg_params[key] += client_params[i][key] * (client_sizes[i] / total_size)

    return avg_params


def train_local_model(global_params, X_local, y_local, input_dim):
    local_model = FedMLP(input_dim)
    set_model_params(local_model, global_params)

    y_local_array = y_local.values if hasattr(y_local, "values") else y_local

    if len(np.unique(y_local_array)) == 2 and np.sum(y_local_array) >= 6:
        smote = SMOTE(
            random_state=SEED,
            k_neighbors=min(5, int(np.sum(y_local_array)) - 1)
        )
        X_local, y_local_array = smote.fit_resample(X_local, y_local_array)

    X_tensor = torch.tensor(X_local, dtype=torch.float32)
    y_tensor = torch.tensor(y_local_array, dtype=torch.float32).view(-1)

    optimizer = torch.optim.Adam(
        local_model.parameters(),
        lr=0.0005,
        weight_decay=1e-5
    )

    loader = DataLoader(
        TensorDataset(X_tensor, y_tensor),
        batch_size=FED_BATCH_SIZE,
        shuffle=True
    )

    fed_criterion = nn.BCEWithLogitsLoss()

    local_model.train()

    for epoch in range(LOCAL_EPOCHS):
        for xb, yb in loader:
            pred = local_model(xb)
            loss = fed_criterion(pred, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return get_model_params(local_model)


input_dim = X_train_s.shape[1]
global_model = FedMLP(input_dim)
global_params = get_model_params(global_model)

for rnd in range(FED_ROUNDS):
    client_params = []
    client_sizes = []

    selected_clients = np.random.choice(
        range(N_CLIENTS),
        size=max(1, int(CLIENT_FRACTION * N_CLIENTS)),
        replace=False
    )

    for client in selected_clients:
        idx = np.where(train_client_ids == client)[0]

        if len(idx) < 20:
            continue

        X_local = X_train_s[idx]
        y_local = y_train.iloc[idx]

        updated_params = train_local_model(
            global_params,
            X_local,
            y_local,
            input_dim
        )

        client_params.append(updated_params)
        client_sizes.append(len(idx))

    if len(client_params) == 0:
        raise Exception("No valid federated clients found.")

    global_params = average_models_weighted(client_params, client_sizes)
    set_model_params(global_model, global_params)

    if VERBOSE or (rnd + 1) in [1, FED_ROUNDS] or (rnd + 1) % 10 == 0:
        print(f"Federated Round {rnd + 1}/{FED_ROUNDS} complete")


# Generate federated fraud probabilities
global_model.eval()

with torch.no_grad():
    train_fed = torch.sigmoid(global_model(torch.tensor(X_train_s, dtype=torch.float32))).numpy()
    val_fed   = torch.sigmoid(global_model(torch.tensor(X_val_s, dtype=torch.float32))).numpy()
    test_fed  = torch.sigmoid(global_model(torch.tensor(X_test_s, dtype=torch.float32))).numpy()

train_fed = np.clip(train_fed, 1e-5, 1 - 1e-5)
val_fed   = np.clip(val_fed, 1e-5, 1 - 1e-5)
test_fed  = np.clip(test_fed, 1e-5, 1 - 1e-5)

print("Federated Fraud Model Training Complete.")

# =========================================================
# FEDERATED MODEL STANDALONE EVALUATION
# =========================================================

evaluate_binary_stage(
    "Federated Fraud Model",
    y_test,
    test_fed,
    threshold=0.5
)
# Optional detailed federated threshold testing saved only if needed
fed_threshold_results = []

for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
    fed_temp_pred = (test_fed >= th).astype(int)

    fed_threshold_results.append({
        "threshold": th,
        "precision": precision_score(y_test, fed_temp_pred, zero_division=0),
        "recall": recall_score(y_test, fed_temp_pred, zero_division=0),
        "f1": f1_score(y_test, fed_temp_pred, zero_division=0)
    })

pd.DataFrame(fed_threshold_results).to_csv(
    os.path.join(OUTPUT_DIR, "federated_threshold_results.csv"),
    index=False
)
# =========================================================
# TASK A: INTERACTION FAMILY MODEL
# =========================================================
print("\nTraining Interaction Family Model...")

family_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="multi:softprob",
    num_class=len(le_family.classes_),
    eval_metric="mlogloss",
    random_state=SEED
)

from sklearn.utils.class_weight import compute_sample_weight

weights_family = compute_sample_weight("balanced", y_family_train)

family_model.fit(
    X_family_train_s,
    y_family_train,
    sample_weight=weights_family
)

family_pred = family_model.predict(X_family_test_s)
if VERBOSE:
    print("\n=== INTERACTION FAMILY DETAILED REPORT ===")
    print(classification_report(
        y_family_test,
        family_pred,
        target_names=le_family.classes_
    ))

evaluate_multiclass_stage(
    "Task A - Interaction Family Prediction",
    y_family_test,
    family_pred
)

# Save Task A confusion matrix
family_cm = pd.DataFrame(
    confusion_matrix(y_family_test, family_pred),
    index=le_family.classes_,
    columns=le_family.classes_
)

family_cm.to_csv(
    os.path.join(OUTPUT_DIR, "TASK_A_FAMILY_CONFUSION_MATRIX.csv")
)

print("\nTask A family confusion matrix saved.")


# =========================================================
# TASK B: CHANNEL PREDICTION MODEl
# =========================================================
print("\nTraining Channel Model...")

channel_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="multi:softprob",
    num_class=len(le_channel.classes_),
    eval_metric="mlogloss",
    random_state=SEED
)

channel_model.fit(X_channel_train_s, y_channel_train)

channel_pred = channel_model.predict(X_channel_test_s)

if VERBOSE:
    print("\n=== CHANNEL DETAILED REPORT ===")
    print(classification_report(
        y_channel_test,
        channel_pred,
        target_names=le_channel.classes_
    ))

evaluate_multiclass_stage(
    "Task B - Channel Prediction",
    y_channel_test,
    channel_pred
)

# Save Task B confusion matrix
channel_cm = pd.DataFrame(
    confusion_matrix(y_channel_test, channel_pred),
    index=le_channel.classes_,
    columns=le_channel.classes_
)

channel_cm.to_csv(
    os.path.join(OUTPUT_DIR, "TASK_B_CHANNEL_CONFUSION_MATRIX.csv")
)

print("\nTask B channel confusion matrix saved.")
# =========================================================
# OUT-OF-FOLD FAMILY / CHANNEL PREDICTIONS FOR TRAIN SET
# Prevents stacking leakage from in-sample auxiliary predictions.
# =========================================================

from sklearn.model_selection import StratifiedKFold

def get_oof_multiclass_predictions(model_fn, X, y, n_classes, n_splits=5):
    oof_probs = np.zeros((X.shape[0], n_classes))

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=SEED
    )

    for fold, (tr_idx, hold_idx) in enumerate(skf.split(X, y)):
        model = model_fn()
        model.fit(X[tr_idx], y[tr_idx])
        oof_probs[hold_idx] = model.predict_proba(X[hold_idx])
        print(f"OOF fold {fold + 1}/{n_splits} complete")

    return oof_probs

def make_family_model():
    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=len(le_family.classes_),
        eval_metric="mlogloss",
        random_state=SEED,
        tree_method="hist"
    )

def make_channel_model():
    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=len(le_channel.classes_),
        eval_metric="mlogloss",
        random_state=SEED,
        tree_method="hist"
    )

print("\nGenerating out-of-fold family predictions for training rows...")
train_family_prob = get_oof_multiclass_predictions(
    make_family_model,
    X_family_train_s,
    y_family_train,
    len(le_family.classes_),
    n_splits=5
)

print("\nGenerating out-of-fold channel predictions for training rows...")
train_channel_prob = get_oof_multiclass_predictions(
    make_channel_model,
    X_channel_train_s,
    y_channel_train,
    len(le_channel.classes_),
    n_splits=5
)

# For validation/test, use the final family/channel models trained on full training data.
# Family uses safe family-specific features.
# Channel uses safe channel-specific features.

val_family_prob   = family_model.predict_proba(X_family_val_s)
test_family_prob  = family_model.predict_proba(X_family_test_s)

val_channel_prob  = channel_model.predict_proba(X_channel_val_s)
test_channel_prob = channel_model.predict_proba(X_channel_test_s)
# =========================================================
# BEHAVIOUR-CHANNEL CONSISTENCY MATRIX
# =========================================================

valid_family_channel_pairs = {
    "CARD_PRESENT_RETAIL": ["POS", "ATM"],
    "CARD_NOT_PRESENT_RETAIL": ["ECOMMERCE"],
    "ACCOUNT_TO_ACCOUNT": ["DIGITAL_TRANSFER", "ATM"],
    "PEER_TO_PEER": ["DIGITAL_TRANSFER"]
}

def compute_conflict_score(family_probs, channel_probs):
    family_pred = le_family.inverse_transform(np.argmax(family_probs, axis=1))
    channel_pred = le_channel.inverse_transform(np.argmax(channel_probs, axis=1))

    conflict_scores = []

    for fam, ch in zip(family_pred, channel_pred):
        expected_channels = valid_family_channel_pairs.get(fam, [])
        conflict_scores.append(0 if ch in expected_channels else 1)

    return np.array(conflict_scores)

train_conflict_score = compute_conflict_score(train_family_prob, train_channel_prob)
val_conflict_score   = compute_conflict_score(val_family_prob, val_channel_prob)
test_conflict_score  = compute_conflict_score(test_family_prob, test_channel_prob)

# =========================================================
# HIERARCHICAL FAMILY + CHANNEL CONTEXT FEATURES
# Step 1: predict transaction family
# Step 2: predict transaction channel
# Step 3: feed predicted context into fraud model
# =========================================================

print("\nAdding predicted family/channel context to fraud model...")

# -----------------------------
# 1. Predicted class labels
# -----------------------------
train_family_pred = np.argmax(train_family_prob, axis=1)
val_family_pred   = np.argmax(val_family_prob, axis=1)
test_family_pred  = np.argmax(test_family_prob, axis=1)

train_channel_pred = np.argmax(train_channel_prob, axis=1)
val_channel_pred   = np.argmax(val_channel_prob, axis=1)
test_channel_pred  = np.argmax(test_channel_prob, axis=1)

# -----------------------------
# 2. Prediction confidence
# -----------------------------
train_family_conf = np.max(train_family_prob, axis=1)
val_family_conf   = np.max(val_family_prob, axis=1)
test_family_conf  = np.max(test_family_prob, axis=1)

train_channel_conf = np.max(train_channel_prob, axis=1)
val_channel_conf   = np.max(val_channel_prob, axis=1)
test_channel_conf  = np.max(test_channel_prob, axis=1)

# -----------------------------
# 3. Uncertainty margin
# Difference between top-1 and top-2 probability.
# Low margin means model is unsure about family/channel.
# -----------------------------
def top2_margin(prob_matrix):
    sorted_probs = np.sort(prob_matrix, axis=1)
    return sorted_probs[:, -1] - sorted_probs[:, -2]

train_family_margin = top2_margin(train_family_prob)
val_family_margin   = top2_margin(val_family_prob)
test_family_margin  = top2_margin(test_family_prob)

train_channel_margin = top2_margin(train_channel_prob)
val_channel_margin   = top2_margin(val_channel_prob)
test_channel_margin  = top2_margin(test_channel_prob)

# -----------------------------
# 4. Add compact predicted labels and confidence features
# -----------------------------
X_train["predicted_family_class"] = train_family_pred
X_val["predicted_family_class"]   = val_family_pred
X_test["predicted_family_class"]  = test_family_pred

X_train["predicted_channel_class"] = train_channel_pred
X_val["predicted_channel_class"]   = val_channel_pred
X_test["predicted_channel_class"]  = test_channel_pred

X_train["predicted_family_confidence"] = train_family_conf
X_val["predicted_family_confidence"]   = val_family_conf
X_test["predicted_family_confidence"]  = test_family_conf

X_train["predicted_channel_confidence"] = train_channel_conf
X_val["predicted_channel_confidence"]   = val_channel_conf
X_test["predicted_channel_confidence"]  = test_channel_conf

X_train["predicted_family_uncertainty_margin"] = train_family_margin
X_val["predicted_family_uncertainty_margin"]   = val_family_margin
X_test["predicted_family_uncertainty_margin"]  = test_family_margin

X_train["predicted_channel_uncertainty_margin"] = train_channel_margin
X_val["predicted_channel_uncertainty_margin"]   = val_channel_margin
X_test["predicted_channel_uncertainty_margin"]  = test_channel_margin

# -----------------------------
# 5. Add family-channel conflict score
# This tells the fraud model whether the predicted family and channel make sense together.
# Example:
# CARD_PRESENT_RETAIL should usually happen through POS/ATM.
# CARD_NOT_PRESENT_RETAIL should usually happen through ECOMMERCE.
# -----------------------------
X_train["predicted_family_channel_conflict"] = train_conflict_score
X_val["predicted_family_channel_conflict"]   = val_conflict_score
X_test["predicted_family_channel_conflict"]  = test_conflict_score

# -----------------------------
# 6. Add probability distribution features
# These give the fraud model richer information than only the predicted class.
# -----------------------------
for i, cls_name in enumerate(le_family.classes_):
    safe_name = str(cls_name).replace(" ", "_").replace("/", "_")
    X_train[f"pred_family_prob_{safe_name}"] = train_family_prob[:, i]
    X_val[f"pred_family_prob_{safe_name}"]   = val_family_prob[:, i]
    X_test[f"pred_family_prob_{safe_name}"]  = test_family_prob[:, i]

for i, cls_name in enumerate(le_channel.classes_):
    safe_name = str(cls_name).replace(" ", "_").replace("/", "_")
    X_train[f"pred_channel_prob_{safe_name}"] = train_channel_prob[:, i]
    X_val[f"pred_channel_prob_{safe_name}"]   = val_channel_prob[:, i]
    X_test[f"pred_channel_prob_{safe_name}"]  = test_channel_prob[:, i]

# -----------------------------
# 7. Rebuild final feature dataframe and scaler
# Important: after adding new features, scale again before fraud models.
# -----------------------------
X_df = pd.concat([X_train, X_val, X_test], axis=0).sort_index()

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

print("Predicted family/channel context added to fraud model.")
print("New fraud feature count:", X_train.shape[1])
# =========================================================
# XGBOOST MODEL
# =========================================================
print("Training XGBoost...")


scale_pos_weight = (len(y_train) - y_train.sum()) / (y_train.sum() + 1e-6)
scale_pos_weight *= 1.2

xgb = XGBClassifier(
    n_estimators=800,
    max_depth=4,
    learning_rate=0.025,
    subsample=0.9,
    colsample_bytree=0.85,
    min_child_weight=5,
    gamma=0.5,
    reg_lambda=8,
    reg_alpha=1,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    random_state=SEED,
    tree_method="hist"
)

xgb.fit(X_train_s, y_train)



feature_names = X_df.columns
importances = xgb.feature_importances_

feat_imp = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

feat_imp.to_csv(
    os.path.join(OUTPUT_DIR, "xgboost_feature_importance.csv"),
    index=False
)
# =========================================================
# FEATURE ORIGIN / LEAKAGE AUDIT TABLE
# Helps defend the model against leakage criticism.
# =========================================================

def audit_feature_origin(feature):
    f = feature.lower()

    if f in ["class", "fraud_pattern", "activity_type", "legitimate_anomaly_candidate"]:
        return "HIGH_RISK_LABEL_DERIVED"

    if "id" in f or "pseudo" in f:
        return "IDENTIFIER_RELATED"

    if "train_" in f or "relational_rarity" in f:
        return "TRAIN_ONLY_RELATIONAL_HISTORY"

    if "cluster" in f:
        return "TRAIN_ONLY_UNSUPERVISED_CLUSTERING"

    if "probability" in f or f in ["xgb", "catboost", "temporal", "fed"]:
        return "MODEL_OUTPUT_META_FEATURE"
    if "graph_risk" in f or "aml_graph" in f:
        return "TRAIN_ONLY_AML_GRAPH_FEATURE"

    if "risk_score" in f or "score" in f:
        return "ENGINEERED_RISK_SCORE_REVIEW_REQUIRED"

    if "amount" in f or "velocity" in f or "gap" in f or "trust" in f:
        return "BEHAVIOURAL_TRANSACTION_FEATURE"

    return "STANDARD_NUMERIC_FEATURE"

feature_audit_df = pd.DataFrame({
    "feature": X_df.columns
})

feature_audit_df["origin_category"] = feature_audit_df["feature"].apply(audit_feature_origin)

feature_audit_df["requires_manual_review"] = feature_audit_df["origin_category"].isin([
    "HIGH_RISK_LABEL_DERIVED",
    "IDENTIFIER_RELATED",
    "ENGINEERED_RISK_SCORE_REVIEW_REQUIRED"
])

feature_audit_df.to_csv(
    os.path.join(OUTPUT_DIR, "FEATURE_ORIGIN_LEAKAGE_AUDIT.csv"),
    index=False
)

if VERBOSE:
    print("\n=== FEATURE ORIGIN / LEAKAGE AUDIT ===")
    print(feature_audit_df["origin_category"].value_counts())

if VERBOSE:
    print("\n=== XGBOOST TOP FEATURES ===")
    print(feat_imp.head(20))


# =========================================================
# PROBABILITY CALIBRATION FOR XGBOOST
# Stabilizes thresholds and risk decisions
# =========================================================
# =========================================================
# PROBABILITY CALIBRATION FOR XGBOOST
# Compatible with newer scikit-learn versions
# =========================================================

try:
    from sklearn.frozen import FrozenEstimator

    xgb_calibrated = CalibratedClassifierCV(
        estimator=FrozenEstimator(xgb),
        method="isotonic"
    )

    xgb_calibrated.fit(X_val_s[:VAL_BASE_CAL_END], y_val.iloc[:VAL_BASE_CAL_END])

    train_xgb = xgb_calibrated.predict_proba(X_train_s)[:, 1]
    val_xgb   = xgb_calibrated.predict_proba(X_val_s)[:, 1]
    test_xgb  = xgb_calibrated.predict_proba(X_test_s)[:, 1]

    print("XGBoost probabilities calibrated using the first validation block only.")

except Exception as e:
    print("Calibration skipped due to error:", e)
    print("Using raw XGBoost probabilities instead.")

    train_xgb = xgb.predict_proba(X_train_s)[:, 1]
    val_xgb   = xgb.predict_proba(X_val_s)[:, 1]
    test_xgb  = xgb.predict_proba(X_test_s)[:, 1]

# =========================================================
# XGBOOST STANDALONE FRAUD EVALUATION
# =========================================================

evaluate_binary_stage(
    "XGBoost Fraud Model",
    y_test,
    test_xgb,
    threshold=0.5
)

# =========================================================
# CATBOOST MODEL - SECOND TABULAR EXPERT
# Strong complementary model to XGBoost
# =========================================================
print("\nTraining CatBoost Fraud Model...")

cat_model = CatBoostClassifier(
    iterations=900,
    depth=5,
    learning_rate=0.025,
    loss_function="Logloss",
    eval_metric="PRAUC",
    random_seed=SEED,
    verbose=False,
    class_weights=[1, scale_pos_weight],
    l2_leaf_reg=8
)

cat_model.fit(
    X_train,
    y_train,
    eval_set=(X_val, y_val),
    use_best_model=True
)

train_cat = cat_model.predict_proba(X_train)[:, 1]
val_cat   = cat_model.predict_proba(X_val)[:, 1]
test_cat  = cat_model.predict_proba(X_test)[:, 1]

train_cat = np.clip(train_cat, 1e-5, 1 - 1e-5)
val_cat   = np.clip(val_cat, 1e-5, 1 - 1e-5)
test_cat  = np.clip(test_cat, 1e-5, 1 - 1e-5)

evaluate_binary_stage(
    "CatBoost Fraud Model",
    y_test,
    test_cat,
    threshold=0.5
)
# =========================================================
# STRICT NO-SHORTCUT XGBOOST CHECK
# Tests whether performance survives without engineered risk shortcuts
# =========================================================


strict_drop = [
    # Rule-like / risk-score features
    "context_risk_score",
    "behavior_risk_score",
    "cross_border_score",
    "velocity_amount_risk",
    "trust_amount_gap",
    "risk_score",
    "score",

    # Explicit rule indicators
    "cross_border_flag",
    "new_device_high_amount",
    "new_beneficiary_high_amount",
    "low_trust_high_amount",

    # Trust/frequency features: safe only if recomputed prior-only
    "device_trust_score",
    "merchant_trust_score",
    "device_trust_score_safe",
    "merchant_trust_score_safe",
    "trust_gap",
    "device_freq",
    "merchant_freq",
    "beneficiary_freq",
    "merchant_usage_ratio",
    "beneficiary_usage_ratio",

    # Session aggregates: can leak future session totals
    "session_txn_count",
    "session_amount_sum",
    "session_amount",
    "session_spending_safe",
    "amount_vs_session",

    # Dynamic/rolling user aggregates: safe only if proven prior-only
    "user_avg_amount_dynamic",
    "user_std_amount",
    "user_txn_count_dynamic",
    "rolling_avg_5",
    "rolling_count_5",
    "amount_rank",

    # Access/channel shortcut features
    "atm_access_score",
    "pos_access_score",
    "web_access_score",
    "app_access_score",
    "qr_usage_score",
    "is_digital",
    "is_remote",
    "is_physical_txn",
    "is_transfer",
    "is_purchase",
    "merchant_involved",

    # Predicted family/channel features removed for strict audit
    "predicted_family_class",
    "predicted_channel_class",
    "predicted_family_confidence",
    "predicted_channel_confidence",
    "predicted_family_uncertainty_margin",
    "predicted_channel_uncertainty_margin",
    "predicted_family_channel_conflict"
]

strict_drop += [
    c for c in X_train.columns
    if c.startswith("pred_family_prob_") or c.startswith("pred_channel_prob_")
]

X_train_strict = X_train.drop(columns=strict_drop, errors="ignore")
X_test_strict  = X_test.drop(columns=strict_drop, errors="ignore")

strict_scaler = StandardScaler()
X_train_strict_s = strict_scaler.fit_transform(X_train_strict)
X_test_strict_s  = strict_scaler.transform(X_test_strict)

xgb_strict = XGBClassifier(
    n_estimators=800,
    max_depth=4,
    learning_rate=0.025,
    subsample=0.9,
    colsample_bytree=0.85,
    min_child_weight=5,
    gamma=0.5,
    reg_lambda=8,
    reg_alpha=1,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    random_state=SEED,
    tree_method="hist"
)

xgb_strict.fit(X_train_strict_s, y_train)
strict_prob = xgb_strict.predict_proba(X_test_strict_s)[:, 1]

evaluate_binary_stage(
    "Strict No-Shortcut XGBoost",
    y_test,
    strict_prob,
    threshold=0.5
)

# =========================================================
# FEATURE-GROUP ABLATION STUDY
# Shows what each module contributes scientifically.
# =========================================================

print("\nRunning feature-group ablation study...")

feature_groups = {
    "base_transaction": [
        c for c in X_train.columns
        if not c.startswith("pbml_")
        and not c.startswith("user_prior_")
        and "_surprise_z" not in c
        and "train_" not in c
        and "relational_rarity" not in c
        and not c.startswith("pred_family_")
        and not c.startswith("pred_channel_")
        and c not in [
            "predicted_family_class",
            "predicted_channel_class",
            "predicted_family_confidence",
            "predicted_channel_confidence",
            "predicted_family_uncertainty_margin",
            "predicted_channel_uncertainty_margin",
            "predicted_family_channel_conflict"
        ]
        and "cluster" not in c
    ],

    "pbml_only": [
        c for c in X_train.columns
        if c.startswith("pbml_") or c.startswith("user_prior_") or "_surprise_z" in c
    ],

    "graph_relational": [
        c for c in X_train.columns
        if "train_" in c or "relational_rarity" in c
    ],

    "family_channel_context": [
        c for c in X_train.columns
        if c.startswith("pred_family_")
        or c.startswith("pred_channel_")
        or c in [
            "predicted_family_class",
            "predicted_channel_class",
            "predicted_family_confidence",
            "predicted_channel_confidence",
            "predicted_family_uncertainty_margin",
            "predicted_channel_uncertainty_margin",
            "predicted_family_channel_conflict"
        ]
    ],

    "cluster_anomaly": [
        c for c in X_train.columns
        if "cluster" in c
    ]
}

ablation_feature_summary = pd.DataFrame([
    {
        "feature_group": group,
        "num_features": len(cols),
        "example_features": ", ".join(cols[:10])
    }
    for group, cols in feature_groups.items()
])

ablation_feature_summary.to_csv(
    os.path.join(OUTPUT_DIR, "FEATURE_GROUP_ABLATION_SUMMARY.csv"),
    index=False
)

ablation_sets = {
    "Base only": feature_groups["base_transaction"],
    "Base + PBML": feature_groups["base_transaction"] + feature_groups["pbml_only"],
    "Base + Graph": feature_groups["base_transaction"] + feature_groups["graph_relational"],
    "Base + Family/Channel": feature_groups["base_transaction"] + feature_groups["family_channel_context"],
    "Base + Cluster": feature_groups["base_transaction"] + feature_groups["cluster_anomaly"],
    "Full SAFIR Features": list(X_train.columns)
}

ablation_results = []

for name, cols in ablation_sets.items():
    cols = [c for c in cols if c in X_train.columns]

    Xtr = X_train[cols].fillna(0)
    Xte = X_test[cols].fillna(0)

    abl_scaler = StandardScaler()
    Xtr_s = abl_scaler.fit_transform(Xtr)
    Xte_s = abl_scaler.transform(Xte)

    model = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=SEED,
        tree_method="hist"
    )

    model.fit(Xtr_s, y_train)
    prob = model.predict_proba(Xte_s)[:, 1]
    pred = (prob >= 0.5).astype(int)

    ablation_results.append({
        "Ablation": name,
        "Num Features": len(cols),
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, prob),
        "PR-AUC": average_precision_score(y_test, prob)
    })

ablation_results_df = pd.DataFrame(ablation_results)

ablation_results_df.to_csv(
    os.path.join(OUTPUT_DIR, "FEATURE_GROUP_ABLATION_RESULTS.csv"),
    index=False
)

print("\n================ FEATURE GROUP ABLATION SUMMARY ================")
print(ablation_feature_summary.to_string(index=False))

print("\n================ FEATURE GROUP ABLATION RESULTS ================")
print(ablation_results_df.round(4).to_string(index=False))

# =========================================================
# SHAP EXPLANATION - SAFE OPTIONAL BLOCK
# =========================================================
if SHAP_AVAILABLE:
    print("\nComputing SHAP values...")

    try:
        explainer = shap.TreeExplainer(xgb)
        shap_values = explainer(X_train_s[:1000])
        print("SHAP values computed successfully.")
    except Exception as e:
        print("SHAP computation skipped due to error:", e)
        shap_values = None
else:
    print("\nSHAP skipped. Model training will continue without SHAP.")
    shap_values = None



# =========================================================
# SHAP LOCAL EXPLANATION + TCN MODEL
# =========================================================
if VERBOSE:
    print("\nLocal explanation (single transaction)...")
sample_index = min(50, len(X_train)-1)


# =========================================================
# TCN TEMPORAL MODEL
# Replaces weak LSTM sequence model
# =========================================================

print("Training GRU-Attention Temporal Model...")


# =========================================================
# TEMPORAL DELTA FEATURES FOR TCN
# Helps TCN learn behaviour changes, not just static values
# =========================================================

seq_source = df.copy()
seq_source = pd.concat([seq_source, pbml_features], axis=1)
# =========================================================
# PRIOR-ONLY ROLLING HISTORY FEATURES FOR SEQUENCE LEARNING
# These use only past user transactions, never the current/future row.
# =========================================================

seq_source = seq_source.sort_values(["user_id", "timestamp"]).copy()

rolling_base_cols = [
    "Amount",
    "txn_velocity",
    "time_gap_minutes",
    "new_beneficiary_flag",
    "new_device_flag",
    "spending_spike_flag"
]

rolling_base_cols = [c for c in rolling_base_cols if c in seq_source.columns]

for col in rolling_base_cols:
    seq_source[f"{col}_prev"] = (
        seq_source.groupby("user_id")[col]
        .shift(1)
        .fillna(0)
    )

# Prior rolling mean/std over previous 5 transactions
# Correctly grouped per user, with shift(1) to avoid current-row leakage.
for col in ["Amount", "txn_velocity"]:
    if col in seq_source.columns:
        seq_source[f"{col}_roll_mean_5"] = (
            seq_source
            .groupby("user_id")[col]
            .transform(lambda s: s.shift(1).rolling(window=5, min_periods=1).mean())
            .fillna(0)
        )

        seq_source[f"{col}_roll_std_5"] = (
            seq_source
            .groupby("user_id")[col]
            .transform(lambda s: s.shift(1).rolling(window=5, min_periods=2).std())
            .fillna(0)
        )

# Recent count features over previous 5 transactions
# Correctly grouped per user.
for col in ["new_device_flag", "new_beneficiary_flag", "spending_spike_flag"]:
    if col in seq_source.columns:
        seq_source[f"{col}_recent_count_5"] = (
            seq_source
            .groupby("user_id")[col]
            .transform(lambda s: s.shift(1).rolling(window=5, min_periods=1).sum())
            .fillna(0)
        )

# User history depth before current transaction
seq_source["user_history_count_prior"] = (
    seq_source.groupby("user_id")
    .cumcount()
)

seq_source["is_cold_start_user"] = (
    seq_source["user_history_count_prior"] < 5
).astype(int)

for c in ["txn_cluster", "txn_cluster_distance", "cluster_anomaly_flag"]:
    if c in X_df.columns:
        seq_source[c] = X_df[c].values

seq_source = seq_source.sort_values(["user_id", "timestamp"]).reset_index(drop=False)
seq_source = seq_source.rename(columns={"index": "original_index"})

temporal_delta_cols = [
    "Amount",
    "txn_velocity",
    "time_gap_minutes",
    "amount_ratio_safe",
    "travel_speed"
]

for c in temporal_delta_cols:
    if c in seq_source.columns:
        seq_source[f"{c}_delta"] = (
            seq_source.groupby("user_id")[c]
            .diff()
            .fillna(0)
        )

seq_features = [
    "Amount",
    "txn_velocity",
    "time_gap_minutes",
    "travel_speed",

    "Amount_prev",
    "txn_velocity_prev",
    "time_gap_minutes_prev",

    "Amount_roll_mean_5",
    "Amount_roll_std_5",
    "txn_velocity_roll_mean_5",
    "txn_velocity_roll_std_5",

    "user_history_count_prior",
    "is_cold_start_user",

    "Amount_delta",
    "txn_velocity_delta",
    "time_gap_minutes_delta",
    "travel_speed_delta",

    "pbml_user_behavior_memory_risk",
    "pbml_numeric_surprise_score",
    "pbml_entity_novelty_score",
    "pbml_advanced_behavior_score",
    "pbml_user_history_count_prior",
    "pbml_user_is_cold_start",
    "pbml_user_is_mature_profile",
    "pbml_new_device_for_user",
    "pbml_new_merchant_for_user",
    "pbml_new_beneficiary_for_user",
    "pbml_new_location_for_user",
    "pbml_amount_prior_percentile",
    "pbml_amount_extreme_percentile_flag",
    "pbml_hour_deviation_z"
]

seq_features = [f for f in seq_features if f in seq_source.columns]
print("\nGRU-Attention sequence features used:", seq_features)



train_seq, train_lab = [], []
val_seq, val_lab = [], []
test_seq, test_lab = [], []

train_idx, val_idx, test_idx = [], [], []

for uid, g in seq_source.groupby("user_id"):
    if len(g) < SEQ_LEN:
        continue

    g = g.sort_values("timestamp")

    # Important: no per-user future normalization here
    temp = g[seq_features].fillna(0)

    feats = temp.values.astype(np.float32)
    labels = g[target_col].values.astype(int)

    # IMPORTANT: classify current transaction using current + previous window
    for i in range(SEQ_LEN - 1, len(g)):
        seq = feats[i - SEQ_LEN + 1:i + 1]
        lab = labels[i]
        idx = int(g["original_index"].iloc[i])

        if idx < train_end:
            train_seq.append(seq)
            train_lab.append(lab)
            train_idx.append(idx)
        elif idx < val_end:
            val_seq.append(seq)
            val_lab.append(lab)
            val_idx.append(idx)
        else:
            test_seq.append(seq)
            test_lab.append(lab)
            test_idx.append(idx)

print("\n=== GRU-ATTENTION SEQUENCE STATS ===")

print("Train sequences:", len(train_seq))
print("Val sequences:", len(val_seq))
print("Test sequences:", len(test_seq))

if len(train_seq) == 0:
    raise Exception("❌ No training sequences created. Reduce SEQ_LEN or fix dataset.")

train_seq_original = np.array(train_seq, dtype=np.float32)
train_lab_original = np.array(train_lab, dtype=np.int64)

val_seq = np.array(val_seq, dtype=np.float32)
val_lab = np.array(val_lab, dtype=np.int64)

test_seq = np.array(test_seq, dtype=np.float32)
test_lab = np.array(test_lab, dtype=np.int64)

# =========================================================
# TRAIN-ONLY SCALING FOR SEQUENCE FEATURES
# =========================================================

n_train, n_steps, n_features = train_seq_original.shape

seq_scaler = StandardScaler()
train_flat = train_seq_original.reshape(-1, n_features)
seq_scaler.fit(train_flat)

train_seq_scaled = seq_scaler.transform(train_flat).reshape(n_train, n_steps, n_features)

val_seq_scaled = seq_scaler.transform(
    val_seq.reshape(-1, n_features)
).reshape(val_seq.shape[0], n_steps, n_features)

test_seq_scaled = seq_scaler.transform(
    test_seq.reshape(-1, n_features)
).reshape(test_seq.shape[0], n_steps, n_features)

X_train_seq = torch.tensor(train_seq_scaled, dtype=torch.float32)
y_train_seq = torch.tensor(train_lab_original, dtype=torch.float32)

X_val_seq = torch.tensor(val_seq_scaled, dtype=torch.float32)
y_val_seq = torch.tensor(val_lab, dtype=torch.float32)

X_test_seq = torch.tensor(test_seq_scaled, dtype=torch.float32)

# =========================================================
# CLASS-BALANCED SEQUENCE SAMPLER
# Helps the temporal expert see enough fraud sequences without SMOTE.
# =========================================================

seq_class_counts = np.bincount(train_lab_original, minlength=2).astype(float)
seq_class_weights = 1.0 / np.maximum(seq_class_counts, 1.0)
seq_sample_weights = seq_class_weights[train_lab_original]

sequence_sampler = WeightedRandomSampler(
    weights=torch.tensor(seq_sample_weights, dtype=torch.double),
    num_samples=len(seq_sample_weights),
    replacement=True
)

loader = DataLoader(
    TensorDataset(X_train_seq, y_train_seq),
    batch_size=128,
    sampler=sequence_sampler
)

# =========================================================
# GRU-ATTENTION TEMPORAL MODEL
# Replaces TCN as temporal expert
# =========================================================

class GRUAttentionFraudModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=96, num_layers=2, dropout=0.20):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x shape: batch, seq_len, features
        gru_out, _ = self.gru(x)

        attn_scores = self.attention(gru_out).squeeze(-1)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)

        context = torch.sum(gru_out * attn_weights, dim=1)

        return self.classifier(context).squeeze()


temporal_model = GRUAttentionFraudModel(len(seq_features))

optimizer = torch.optim.Adam(
    temporal_model.parameters(),
    lr=0.0007,
    weight_decay=1e-5
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3
)

# =========================================================
# TEMPORAL CONVOLUTIONAL NETWORK MODEL
# Learns short-term transaction bursts and local temporal patterns.
# =========================================================

class TCNFraudModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=96, dropout=0.20):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x shape: batch, seq_len, features
        x = x.transpose(1, 2)   # batch, features, seq_len
        out = self.network(x)

        # Use last transaction representation
        out = out[:, :, -1]

        return self.classifier(out).squeeze()


# =========================================================
# HYBRID TCN + BI-GRU + ATTENTION TEMPORAL MODEL
# This usually works better when fraud has both short local bursts
# and longer user-behaviour drift. It is still leakage-safe because
# it consumes only the current/past sequence window.
# =========================================================

class HybridTemporalFraudModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=96, dropout=0.20):
        super().__init__()

        self.tcn = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.bigru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.last_raw_projection = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim + 32, 96),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1)
        )

    def forward(self, x):
        raw_last = x[:, -1, :]

        conv_in = x.transpose(1, 2)
        conv_out = self.tcn(conv_in)
        conv_seq = conv_out.transpose(1, 2)

        gru_out, _ = self.bigru(conv_seq)
        attn_scores = self.attention(gru_out).squeeze(-1)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
        context = torch.sum(gru_out * attn_weights, dim=1)

        tcn_last = conv_seq[:, -1, :]
        raw_last = self.last_raw_projection(raw_last)

        fused = torch.cat([context, tcn_last, raw_last], dim=1)
        return self.classifier(fused).squeeze()


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.65, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        alpha_t = torch.where(
            targets == 1,
            torch.full_like(targets, self.alpha),
            torch.full_like(targets, 1.0 - self.alpha)
        )
        loss = alpha_t * ((1 - pt) ** self.gamma) * bce
        return loss.mean()
    
    # =========================================================
# COMMON TRAINING FUNCTION FOR SEQUENCE MODELS
# =========================================================

def train_sequence_model(model, model_name, train_loader, X_val_seq, y_val_seq, max_epochs=40):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0007,
        weight_decay=1e-5
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    criterion = BinaryFocalLoss(alpha=0.75, gamma=2.0)

    best_val_pr_auc = -1
    best_state = None
    patience = 6
    bad_epochs = 0

    for epoch in range(max_epochs):
        model.train()
        total_loss = 0

        for xb, yb in train_loader:
            logits = model(xb)
            loss = criterion(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_seq)
            val_prob = torch.sigmoid(val_logits).numpy()

        val_pr_auc = average_precision_score(y_val_seq.numpy(), val_prob)

        scheduler.step(total_loss)

        if VERBOSE or (epoch + 1) in [1, 5, 10, 20, 30, 40]:
            print(f"{model_name} Epoch {epoch+1} Loss: {total_loss:.4f} | Val PR-AUC: {val_pr_auc:.4f}")

        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= patience:
            print(f"{model_name} early stopping activated.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val_pr_auc


def predict_sequence_model(model, X_seq):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(X_seq)).numpy()

temporal_criterion = BinaryFocalLoss(alpha=0.75, gamma=2.0)


best_val_auc = -1
best_state = None
patience = 6
bad_epochs = 0

for epoch in range(40):
    temporal_model.train()
    total_loss = 0

    for xb, yb in loader:
        pred = temporal_model(xb)
        loss = temporal_criterion(pred, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    temporal_model.eval()
    with torch.no_grad():
        val_logits = temporal_model(X_val_seq)
        val_prob_temp = torch.sigmoid(val_logits).numpy()

    try:
        val_auc = average_precision_score(y_val_seq.numpy(), val_prob_temp)
    except Exception:
        val_auc = 0

    scheduler.step(total_loss)

    if VERBOSE or (epoch + 1) in [1, 5, 10, 20, 30, 40]:
        print(f"Epoch {epoch+1} Loss: {total_loss:.4f} | Val PR-AUC: {val_auc:.4f}")

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        best_state = copy.deepcopy(temporal_model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1

    if bad_epochs >= patience:
        print("Early stopping activated.")
        break

if best_state is not None:
    temporal_model.load_state_dict(best_state)

temporal_model.eval()

with torch.no_grad():
    train_tcn = torch.sigmoid(temporal_model(X_train_seq)).numpy()
    val_tcn   = torch.sigmoid(temporal_model(X_val_seq)).numpy()
    test_tcn  = torch.sigmoid(temporal_model(X_test_seq)).numpy()

train_tcn = np.clip(train_tcn, 1e-5, 1 - 1e-5)
val_tcn   = np.clip(val_tcn, 1e-5, 1 - 1e-5)
test_tcn  = np.clip(test_tcn, 1e-5, 1 - 1e-5)

# Rename current GRU outputs clearly
train_gru = train_tcn.copy()
val_gru = val_tcn.copy()
test_gru = test_tcn.copy()

# =========================================================
# TRAIN TCN SEQUENCE MODEL FOR COMPARISON
# =========================================================

print("\nTraining TCN Temporal Model...")

tcn_model = TCNFraudModel(len(seq_features))

tcn_model, tcn_best_val_pr_auc = train_sequence_model(
    tcn_model,
    "TCN",
    loader,
    X_val_seq,
    y_val_seq,
    max_epochs=40
)

train_tcn_alt = predict_sequence_model(tcn_model, X_train_seq)
val_tcn_alt = predict_sequence_model(tcn_model, X_val_seq)
test_tcn_alt = predict_sequence_model(tcn_model, X_test_seq)

train_tcn_alt = np.clip(train_tcn_alt, 1e-5, 1 - 1e-5)
val_tcn_alt = np.clip(val_tcn_alt, 1e-5, 1 - 1e-5)
test_tcn_alt = np.clip(test_tcn_alt, 1e-5, 1 - 1e-5)

# =========================================================
# TRAIN HYBRID TEMPORAL MODEL FOR STRONGER TEMPORAL EXPERT
# =========================================================

print("\nTraining Hybrid TCN + BiGRU Attention Temporal Model...")

hybrid_temporal_model = HybridTemporalFraudModel(len(seq_features))

hybrid_temporal_model, hybrid_best_val_pr_auc = train_sequence_model(
    hybrid_temporal_model,
    "Hybrid-TCN-BiGRU-Attention",
    loader,
    X_val_seq,
    y_val_seq,
    max_epochs=45
)

train_hybrid = predict_sequence_model(hybrid_temporal_model, X_train_seq)
val_hybrid = predict_sequence_model(hybrid_temporal_model, X_val_seq)
test_hybrid = predict_sequence_model(hybrid_temporal_model, X_test_seq)

train_hybrid = np.clip(train_hybrid, 1e-5, 1 - 1e-5)
val_hybrid = np.clip(val_hybrid, 1e-5, 1 - 1e-5)
test_hybrid = np.clip(test_hybrid, 1e-5, 1 - 1e-5)
           
# =========================================================
# SEQUENCE MODEL COMPARISON: GRU vs TCN vs HYBRID
# Choose the best temporal model before feeding it into meta-fusion
# =========================================================

train_idx = np.array(train_idx)
val_idx   = np.array(val_idx)
test_idx  = np.array(test_idx)

print(
    "\nAligned sequence-test coverage:",
    len(test_idx), "/", len(y_test),
    "=", round(len(test_idx) / max(len(y_test), 1), 4)
)
print("Aligned sequence-test fraud rate:", round(float(y.iloc[test_idx].mean()), 4))
print("Full chronological test fraud rate:", round(float(y_test.mean()), 4))


def best_sequence_threshold(y_val_true, val_prob):
    p_curve, r_curve, th_curve = precision_recall_curve(y_val_true, val_prob)

    best_th = 0.5
    best_f1 = -1
    best_p = 0
    best_r = 0

    for p, r, th in zip(p_curve, r_curve, th_curve):
        f1 = (2 * p * r) / (p + r + 1e-9)

        if f1 > best_f1:
            best_f1 = f1
            best_th = th
            best_p = p
            best_r = r

    return best_th, best_p, best_r, best_f1


gru_best_th, gru_val_p, gru_val_r, gru_val_f1 = best_sequence_threshold(
    y_val_seq.numpy(),
    val_gru
)

tcn_best_th, tcn_val_p, tcn_val_r, tcn_val_f1 = best_sequence_threshold(
    y_val_seq.numpy(),
    val_tcn_alt
)

hybrid_best_th, hybrid_val_p, hybrid_val_r, hybrid_val_f1 = best_sequence_threshold(
    y_val_seq.numpy(),
    val_hybrid
)

sequence_comparison_rows = []

for model_name, val_prob, test_prob, th in [
    ("GRU-Attention", val_gru, test_gru, gru_best_th),
    ("TCN", val_tcn_alt, test_tcn_alt, tcn_best_th),
    ("Hybrid-TCN-BiGRU-Attention", val_hybrid, test_hybrid, hybrid_best_th)
]:
    test_pred_seq = (test_prob >= th).astype(int)

    sequence_comparison_rows.append({
        "Sequence Model": model_name,
        "Selected Threshold": th,
        "Precision": precision_score(test_lab, test_pred_seq, zero_division=0),
        "Recall": recall_score(test_lab, test_pred_seq, zero_division=0),
        "F1-score": f1_score(test_lab, test_pred_seq, zero_division=0),
        "ROC-AUC": roc_auc_score(test_lab, test_prob),
        "PR-AUC": average_precision_score(test_lab, test_prob)
    })

sequence_model_comparison_df = pd.DataFrame(sequence_comparison_rows).round(4)

print("\n\n================ SEQUENCE MODEL COMPARISON ================")
print(sequence_model_comparison_df.to_string(index=False))

sequence_model_comparison_df.to_csv(
    os.path.join(OUTPUT_DIR, "SEQUENCE_MODEL_COMPARISON.csv"),
    index=False
)

# Choose best sequence model by PR-AUC first, then F1-score
best_sequence_row = (
    sequence_model_comparison_df
    .sort_values(["PR-AUC", "F1-score"], ascending=False)
    .iloc[0]
)

best_sequence_model_name = best_sequence_row["Sequence Model"]

print("\nBest sequence model selected:", best_sequence_model_name)
# =========================================================
# FIGURE 23: SEQUENCE MODEL COMPARISON
# Compares GRU-Attention and TCN for user transaction history learning
# =========================================================

plot_seq_df = sequence_model_comparison_df.copy()

x = np.arange(len(plot_seq_df))
width = 0.25

plt.figure(figsize=(10, 6))

bars_p = plt.bar(x - width, plot_seq_df["Precision"], width, label="Precision")
bars_r = plt.bar(x, plot_seq_df["Recall"], width, label="Recall")
bars_f = plt.bar(x + width, plot_seq_df["F1-score"], width, label="F1-score")

plt.xticks(x, plot_seq_df["Sequence Model"], rotation=20, ha="right")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.title("Sequence Model Comparison for User Transaction History")
plt.legend(frameon=True)
plt.grid(axis="y", alpha=0.25)

for bars in [bars_p, bars_r, bars_f]:
    for bar in bars:
        h = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.015,
            f"{h:.2f}",
            ha="center",
            fontsize=9
        )

finalize_plot("FIGURE_23_sequence_model_comparison.png")

if best_sequence_model_name == "TCN":
    train_lstm = train_tcn_alt
    val_lstm = val_tcn_alt
    test_lstm = test_tcn_alt
    best_tcn_th = tcn_best_th
elif best_sequence_model_name == "Hybrid-TCN-BiGRU-Attention":
    train_lstm = train_hybrid
    val_lstm = val_hybrid
    test_lstm = test_hybrid
    best_tcn_th = hybrid_best_th
else:
    train_lstm = train_gru
    val_lstm = val_gru
    test_lstm = test_gru
    best_tcn_th = gru_best_th

selected_temporal_stage = "Selected Temporal Fraud Model"
selected_temporal_stage_tuned = "Selected Temporal Fraud Model - Tuned Threshold"

# convert GLOBAL → LOCAL
train_xgb_aligned = train_xgb[train_idx]
val_xgb_aligned   = val_xgb[val_idx - train_end]
test_xgb_aligned  = test_xgb[test_idx - val_end]

train_fed_aligned = train_fed[train_idx]
val_fed_aligned   = val_fed[val_idx - train_end]
test_fed_aligned  = test_fed[test_idx - val_end]

train_cat_aligned = train_cat[train_idx]
val_cat_aligned   = val_cat[val_idx - train_end]
test_cat_aligned  = test_cat[test_idx - val_end]

print(f"\n=== SELECTED TEMPORAL MODEL EVALUATION: {best_sequence_model_name} ===")

evaluate_binary_stage(
    selected_temporal_stage,
    y.iloc[test_idx],
    test_lstm,
    threshold=0.5
)

evaluate_binary_stage(
    selected_temporal_stage_tuned,
    y.iloc[test_idx],
    test_lstm,
    threshold=best_tcn_th
)

print(f"\nBest {best_sequence_model_name} threshold:", best_tcn_th)
# =========================================================
# META MODEL (STACKING) — FULL FIXED VERSION
# =========================================================
print("Training Meta Model...")

# =========================
# TRAIN META
# =========================
train_meta = pd.DataFrame({
    "xgb": train_xgb_aligned,
    "catboost": train_cat_aligned,
    "temporal": train_lstm,      # train_lstm now stores TCN probability
    "fed": train_fed_aligned,

    "avg": (train_xgb_aligned + train_cat_aligned + train_lstm + train_fed_aligned) / 4,
    "diff": np.abs(train_xgb_aligned - train_lstm),

    "model_disagreement": np.std(
    np.vstack([train_xgb_aligned, train_cat_aligned, train_lstm, train_fed_aligned]),
    axis=0
),

    # Advanced fusion signals
    "fed_xgb_diff": np.abs(train_fed_aligned - train_xgb_aligned),
    "fed_temporal_diff": np.abs(train_fed_aligned - train_lstm),
    "xgb_cat_diff": np.abs(train_xgb_aligned - train_cat_aligned),
    "cat_temporal_diff": np.abs(train_cat_aligned - train_lstm),

    "behavior_shift": np.abs(train_xgb_aligned - train_lstm),
    "temporal_conf": np.abs(train_lstm - 0.5),
    "xgb_conf": np.abs(train_xgb_aligned - 0.5),
    "cat_conf": np.abs(train_cat_aligned - 0.5),
    "fed_conf": np.abs(train_fed_aligned - 0.5),

    "family_conf": np.max(train_family_prob[train_idx], axis=1),
    "channel_conf": np.max(train_channel_prob[train_idx], axis=1),

    "family_entropy": -np.sum(
        train_family_prob[train_idx] * np.log(train_family_prob[train_idx] + 1e-6),
        axis=1
    ),

    "channel_entropy": -np.sum(
        train_channel_prob[train_idx] * np.log(train_channel_prob[train_idx] + 1e-6),
        axis=1
    ),

    "conflict": train_conflict_score[train_idx],
})


# =========================
# VALIDATION META
# =========================
val_meta = pd.DataFrame({
    "xgb": val_xgb_aligned,
    "catboost": val_cat_aligned,
    "temporal": val_lstm,
    "fed": val_fed_aligned,

    "avg": (val_xgb_aligned + val_cat_aligned + val_lstm + val_fed_aligned) / 4,
    "diff": np.abs(val_xgb_aligned - val_lstm),

    "model_disagreement": np.std(
        np.vstack([val_xgb_aligned, val_cat_aligned, val_lstm, val_fed_aligned]),
        axis=0
    ),

    "fed_xgb_diff": np.abs(val_fed_aligned - val_xgb_aligned),
    "fed_temporal_diff": np.abs(val_fed_aligned - val_lstm),
    "xgb_cat_diff": np.abs(val_xgb_aligned - val_cat_aligned),
    "cat_temporal_diff": np.abs(val_cat_aligned - val_lstm),

    "behavior_shift": np.abs(val_xgb_aligned - val_lstm),
    "temporal_conf": np.abs(val_lstm - 0.5),
    "xgb_conf": np.abs(val_xgb_aligned - 0.5),
    "cat_conf": np.abs(val_cat_aligned - 0.5),
    "fed_conf": np.abs(val_fed_aligned - 0.5),

    "family_conf": np.max(val_family_prob[val_idx - train_end], axis=1),
    "channel_conf": np.max(val_channel_prob[val_idx - train_end], axis=1),

    "family_entropy": -np.sum(
        val_family_prob[val_idx - train_end] *
        np.log(val_family_prob[val_idx - train_end] + 1e-6),
        axis=1
    ),

    "channel_entropy": -np.sum(
        val_channel_prob[val_idx - train_end] *
        np.log(val_channel_prob[val_idx - train_end] + 1e-6),
        axis=1
    ),

    "conflict": val_conflict_score[val_idx - train_end],
})


# =========================
# TEST META
# =========================
test_meta = pd.DataFrame({
    "xgb": test_xgb_aligned,
    "catboost": test_cat_aligned,
    "temporal": test_lstm,
    "fed": test_fed_aligned,

    "avg": (test_xgb_aligned + test_cat_aligned + test_lstm + test_fed_aligned) / 4,
    "diff": np.abs(test_xgb_aligned - test_lstm),

    "model_disagreement": np.std(
        np.vstack([test_xgb_aligned, test_cat_aligned, test_lstm, test_fed_aligned]),
        axis=0
    ),

    "fed_xgb_diff": np.abs(test_fed_aligned - test_xgb_aligned),
    "fed_temporal_diff": np.abs(test_fed_aligned - test_lstm),
    "xgb_cat_diff": np.abs(test_xgb_aligned - test_cat_aligned),
    "cat_temporal_diff": np.abs(test_cat_aligned - test_lstm),

    "behavior_shift": np.abs(test_xgb_aligned - test_lstm),
    "temporal_conf": np.abs(test_lstm - 0.5),
    "xgb_conf": np.abs(test_xgb_aligned - 0.5),
    "cat_conf": np.abs(test_cat_aligned - 0.5),
    "fed_conf": np.abs(test_fed_aligned - 0.5),

    "family_conf": np.max(test_family_prob[test_idx - val_end], axis=1),
    "channel_conf": np.max(test_channel_prob[test_idx - val_end], axis=1),

    "family_entropy": -np.sum(
        test_family_prob[test_idx - val_end] *
        np.log(test_family_prob[test_idx - val_end] + 1e-6),
        axis=1
    ),

    "channel_entropy": -np.sum(
        test_channel_prob[test_idx - val_end] *
        np.log(test_channel_prob[test_idx - val_end] + 1e-6),
        axis=1
    ),

    "conflict": test_conflict_score[test_idx - val_end],
})

# =========================================================
# FIX FEATURE ORDER (CRITICAL)
# =========================================================
feature_order = train_meta.columns

val_meta = val_meta[feature_order]
test_meta = test_meta[feature_order]

# =========================================================
# LEAKAGE-SAFE META-LEARNING
# Base models are trained on train set.
# Meta-model is trained only on out-of-sample validation predictions.
# Validation is split into meta-train and meta-calibration.
# =========================================================

y_train_aligned = y.iloc[train_idx]
y_val_aligned   = y.iloc[val_idx]
y_test_aligned  = y.iloc[test_idx]

train_meta_df = train_meta.copy()

# Keep a full validation copy for later SAFIR pseudo-label filling
val_meta_all_df = val_meta.copy()
y_val_all_aligned = y.iloc[val_idx].reset_index(drop=True)

test_meta_df = test_meta.copy()

# Exclude the validation block already used for XGBoost calibration from
# meta-training and threshold/conformal calibration.
val_local_positions = val_idx - train_end
meta_candidate_mask = val_local_positions >= VAL_BASE_CAL_END

val_meta_df = val_meta_all_df.loc[meta_candidate_mask].reset_index(drop=True)
y_val_aligned = y_val_all_aligned.loc[meta_candidate_mask].reset_index(drop=True)
meta_candidate_positions = np.where(meta_candidate_mask)[0]

meta_split = int(len(val_meta_df) * 0.5)

meta_train_X = val_meta_df.iloc[:meta_split]
meta_train_y = y_val_aligned.iloc[:meta_split]

meta_calib_X = val_meta_df.iloc[meta_split:]
meta_calib_y = y_val_aligned.iloc[meta_split:]
meta_calib_positions = meta_candidate_positions[meta_split:]

# Base-model validation probabilities on the same untouched calibration block.
val_xgb_calib = val_xgb_aligned[meta_calib_positions]
val_cat_calib = val_cat_aligned[meta_calib_positions]
val_fed_calib = val_fed_aligned[meta_calib_positions]
val_temporal_calib = val_lstm[meta_calib_positions]
val_avg_calib = (
    val_xgb_calib + val_cat_calib + val_fed_calib + val_temporal_calib
) / 4

meta_scaler = StandardScaler()
meta_train_X_s = meta_scaler.fit_transform(meta_train_X)
meta_calib_X_s = meta_scaler.transform(meta_calib_X)
test_meta_s = meta_scaler.transform(test_meta_df)

# Keep these names compatible with rest of your code
train_meta = meta_train_X_s
val_meta = meta_calib_X_s
test_meta = test_meta_s

y_train_aligned = meta_train_y
y_val_aligned = meta_calib_y
y_test_aligned = y.iloc[test_idx]


gru_threshold_results = []

for th in [0.5, 0.6, 0.7, 0.8, 0.9]:
    temporal_temp_pred = (test_lstm >= th).astype(int)

    gru_threshold_results.append({
        "threshold": th,
        "precision": precision_score(y_test_aligned, temporal_temp_pred, zero_division=0),
        "recall": recall_score(y_test_aligned, temporal_temp_pred, zero_division=0),
        "f1": f1_score(y_test_aligned, temporal_temp_pred, zero_division=0)
    })

pd.DataFrame(gru_threshold_results).to_csv(
    os.path.join(OUTPUT_DIR, "gru_threshold_results.csv"),
    index=False
)
# =========================================================
# TRAIN META MODEL
# =========================================================
meta = XGBClassifier(
    n_estimators=180,
    max_depth=2,
    learning_rate=0.03,
    subsample=0.9,
    colsample_bytree=0.9,
    min_child_weight=5,
    reg_lambda=5,
    reg_alpha=1,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    random_state=SEED,
    tree_method="hist"
)
meta.fit(train_meta, y_train_aligned)

# =========================================================
# META-MODEL FEATURE IMPORTANCE
# =========================================================

meta_feature_names = list(feature_order)

meta_importance_df = pd.DataFrame({
    "feature": meta_feature_names,
    "importance": meta.feature_importances_
}).sort_values(by="importance", ascending=False)

meta_importance_df.to_csv(
    os.path.join(OUTPUT_DIR, "meta_model_feature_importance.csv"),
    index=False
)

if VERBOSE:
    print("\n=== META-MODEL FEATURE IMPORTANCE ===")
    print(meta_importance_df)

# =========================================================
# META PREDICTIONS
# val_pred is for calibration subset only.
# val_pred_full is for full validation rows when needed later.
# =========================================================

val_pred = meta.predict_proba(val_meta)[:, 1]
test_pred = meta.predict_proba(test_meta)[:, 1]



# Full validation predictions for all val_idx rows.
# Used later only to fill all_safir_df pseudo-label probabilities.
val_meta_full_s = meta_scaler.transform(val_meta_all_df)
val_pred_full = meta.predict_proba(val_meta_full_s)[:, 1]

# =========================================================
# CONFORMAL UNCERTAINTY ESTIMATION
# Provides reliability-aware fraud prediction intervals
# =========================================================

alpha = 0.10  # 90% conformal reliability

val_residuals = np.abs(y_val_aligned.values - val_pred)
q_hat = np.quantile(val_residuals, 1 - alpha)

test_lower = np.clip(test_pred - q_hat, 0, 1)
test_upper = np.clip(test_pred + q_hat, 0, 1)

conformal_summary = pd.DataFrame({
    "Metric": [
        "Conformal q_hat",
        "Average Prediction Interval Width"
    ],
    "Value": [
        round(q_hat, 4),
        round(np.mean(test_upper - test_lower), 4)
    ]
})

conformal_summary.to_csv(
    os.path.join(OUTPUT_DIR, "conformal_uncertainty_summary.csv"),
    index=False
)

if VERBOSE:
    print("\n=== CONFORMAL UNCERTAINTY ===")
    print(conformal_summary.to_string(index=False))


# =========================================================
# CONSTRAINED THRESHOLD OPTIMIZATION
# Goal: maximize recall while keeping precision acceptable
# =========================================================
precision, recall, thresholds = precision_recall_curve(y_val_aligned, val_pred)

MIN_PRECISION = 0.60
MIN_THRESHOLD = 0.10
MAX_THRESHOLD = 0.60

best_th = 0.5
best_recall = 0
best_precision = 0

for p, r, t in zip(precision, recall, thresholds):
    if t < MIN_THRESHOLD or t > MAX_THRESHOLD:
        continue

    if p >= MIN_PRECISION and r > best_recall:
        best_recall = r
        best_precision = p
        best_th = t

if VERBOSE:
    print("Constrained Best Threshold:", best_th)
    print("Validation precision at selected threshold:", round(best_precision, 4))
    print("Validation recall at selected threshold:", round(best_recall, 4))

# =========================================================
# MULTI-MODE THRESHOLD POLICY
# Shows low-risk, balanced, and high-security operating modes
# =========================================================

log("\nComputing multi-mode threshold policy...", force=True)

threshold_policy_results = []

for min_precision in [0.60, 0.70, 0.80, 0.85, 0.90]:
    candidates = []

    for p, r, t in zip(precision, recall, thresholds):
        if 0.05 <= t <= 0.90 and p >= min_precision:
            candidates.append((t, p, r))

    if len(candidates) == 0:
        threshold_policy_results.append({
            "precision_target": min_precision,
            "threshold": np.nan,
            "validation_precision": np.nan,
            "validation_recall": np.nan,
            "test_precision": np.nan,
            "test_recall": np.nan,
            "test_f1": np.nan,
            "note": "No validation threshold met this precision target"
        })
        continue

    mode_best_th, mode_val_precision, mode_val_recall = max(
        candidates,
        key=lambda x: x[2]
    )

    mode_pred = (test_pred >= mode_best_th).astype(int)

    threshold_policy_results.append({
        "precision_target": min_precision,
        "threshold": mode_best_th,
        "validation_precision": mode_val_precision,
        "validation_recall": mode_val_recall,
        "test_precision": precision_score(y_test_aligned, mode_pred, zero_division=0),
        "test_recall": recall_score(y_test_aligned, mode_pred, zero_division=0),
        "test_f1": f1_score(y_test_aligned, mode_pred, zero_division=0),
        "note": "valid"
    })

threshold_policy_df = pd.DataFrame(threshold_policy_results)
print("\n================ THRESHOLD POLICY SUMMARY ================")
print(threshold_policy_df.round(4).to_string(index=False))

threshold_policy_df.to_csv(
    os.path.join(OUTPUT_DIR, "threshold_policy_results.csv"),
    index=False
)

balanced_th = threshold_policy_df.loc[
    threshold_policy_df["precision_target"] == 0.80,
    "threshold"
].values[0]

conformal_uncertain = (
    (test_lower <= balanced_th) &
    (test_upper >= balanced_th)
).astype(int)
# =========================================================
# CONFORMAL UNCERTAINTY DIAGNOSTIC TABLE
# Shows whether uncertainty identifies riskier/ambiguous transactions.
# =========================================================

conformal_diag_df = pd.DataFrame({
    "true_label": y_test_aligned.values,
    "fraud_probability": test_pred,
    "predicted_label": (test_pred >= balanced_th).astype(int),
    "interval_width": test_upper - test_lower,
    "conformal_uncertain": conformal_uncertain
})

conformal_uncertainty_diag = conformal_diag_df.groupby("conformal_uncertain").agg(
    count=("true_label", "count"),
    fraud_rate=("true_label", "mean"),
    avg_fraud_probability=("fraud_probability", "mean"),
    predicted_fraud_rate=("predicted_label", "mean"),
    avg_interval_width=("interval_width", "mean")
).reset_index()

conformal_uncertainty_diag["group"] = conformal_uncertainty_diag[
    "conformal_uncertain"
].map({
    0: "Certain",
    1: "Uncertain"
})

conformal_uncertainty_diag = conformal_uncertainty_diag[
    [
        "group",
        "count",
        "fraud_rate",
        "avg_fraud_probability",
        "predicted_fraud_rate",
        "avg_interval_width"
    ]
]

print("\n================ CONFORMAL UNCERTAINTY DIAGNOSTIC ================")
print(conformal_uncertainty_diag.round(4).to_string(index=False))

conformal_uncertainty_diag.to_csv(
    os.path.join(OUTPUT_DIR, "CONFORMAL_UNCERTAINTY_DIAGNOSTIC.csv"),
    index=False
)

log(f"Conformal uncertain cases: {conformal_uncertain.sum()}", force=True)
log(f"Balanced threshold selected: {balanced_th}", force=True)

# =========================================================
# FIGURE 10: CONFORMAL UNCERTAINTY WIDTH DISTRIBUTION
# Shows how uncertain the model is across test transactions
# =========================================================

interval_width = test_upper - test_lower

plt.figure(figsize=(9, 6))
plt.hist(interval_width, bins=30)
plt.xlabel("Prediction Interval Width")
plt.ylabel("Number of Transactions")
plt.title("Conformal Uncertainty Interval Width Distribution")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
finalize_plot("FIGURE_10_conformal_uncertainty_width.png")
# =========================================================
# FIGURE 7: THRESHOLD TRADE-OFF CURVE
# Shows why the chosen operating threshold is defensible
# =========================================================

plt.figure(figsize=(9, 6))

plt.plot(thresholds, precision[:-1], label="Precision")
plt.plot(thresholds, recall[:-1], label="Recall")
plt.axvline(
    balanced_th,
    linestyle="--",
    label=f"Balanced threshold = {balanced_th:.3f}"
)

plt.xlabel("Decision Threshold")
plt.ylabel("Score")
plt.title("Precision-Recall Trade-off Across Thresholds")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
finalize_plot("FIGURE_7_threshold_tradeoff.png")

# =========================================================
# HARM-MINIMIZING THRESHOLD SELECTION
# Optimizes financial/social cost rather than only precision
# =========================================================

def harm_score(y_true, y_prob, threshold, fp_cost=1, fn_cost=10):
    y_hat = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat).ravel()
    return fp * fp_cost + fn * fn_cost

harm_candidates = []

for t in thresholds:
    if 0.05 <= t <= 0.95:
        h = harm_score(y_val_aligned, val_pred, t, fp_cost=1, fn_cost=10)
        harm_candidates.append((t, h))

harm_best_th, harm_best_cost = min(harm_candidates, key=lambda x: x[1])

print("\n=== HARM-MINIMIZING THRESHOLD ===")
print("Best harm threshold:", harm_best_th)
print("Validation harm cost:", harm_best_cost)

evaluate_binary_stage(
    "Meta-Model Harm-Minimized Threshold",
    y_test_aligned,
    test_pred,
    threshold=harm_best_th
)
# =========================================================
# FIGURE 7B: THRESHOLD TRADE-OFF WITH HARM THRESHOLD
# =========================================================

plt.figure(figsize=(11, 7))

plt.plot(
    thresholds,
    precision[:-1],
    label="Precision",
    linewidth=2.5
)

plt.plot(
    thresholds,
    recall[:-1],
    label="Recall",
    linewidth=2.5
)

plt.axvline(
    balanced_th,
    linestyle="--",
    linewidth=2,
    label=f"Balanced threshold = {balanced_th:.3f}"
)

plt.axvline(
    harm_best_th,
    linestyle=":",
    linewidth=2.5,
    label=f"Harm-min threshold = {harm_best_th:.3f}"
)

plt.scatter(
    [balanced_th],
    [np.interp(balanced_th, thresholds, precision[:-1])],
    s=90,
    zorder=5,
    label="Balanced operating point"
)

plt.scatter(
    [harm_best_th],
    [np.interp(harm_best_th, thresholds, precision[:-1])],
    s=90,
    zorder=5,
    label="Harm-min operating point"
)

plt.xlabel("Decision Threshold")
plt.ylabel("Score")
plt.title("Threshold Trade-off: Precision, Recall, and Harm-Minimized Decisioning")
plt.xlim(0, 1.0)
plt.ylim(0, 1.05)
plt.legend(loc="lower left", frameon=True)
plt.grid(alpha=0.25)

finalize_plot("FIGURE_7B_threshold_tradeoff_with_harm.png")


# =========================================================
# THRESHOLD COMPARISON: DEFAULT 0.5 VS OPTIMIZED
# =========================================================

evaluate_binary_stage(
    "Meta-Model Default Threshold",
    y_test_aligned,
    test_pred,
    threshold=0.5
)

evaluate_binary_stage(
    "Meta-Model Optimized Threshold",
    y_test_aligned,
    test_pred,
    threshold=best_th
)


# =========================================================
# FINAL EVALUATION
# =========================================================
pred = (test_pred >= balanced_th).astype(int)

evaluate_binary_stage(
    "Meta-Model Balanced Precision Mode",
    y_test_aligned,
    test_pred,
    threshold=balanced_th
)

# =========================================================
# META-FUSION ABLATION: WITHOUT TEMPORAL EXPERT
# Tests whether sequence learning improves or hurts fusion.
# =========================================================

print("\nRunning meta-fusion ablation without temporal expert...")

no_temporal_drop_cols = [
    "temporal",
    "diff",
    "fed_temporal_diff",
    "cat_temporal_diff",
    "behavior_shift",
    "temporal_conf"
]

meta_train_no_temporal = meta_train_X.drop(columns=no_temporal_drop_cols, errors="ignore")
meta_calib_no_temporal = meta_calib_X.drop(columns=no_temporal_drop_cols, errors="ignore")
test_meta_no_temporal = test_meta_df.drop(columns=no_temporal_drop_cols, errors="ignore")

meta_no_temporal_scaler = StandardScaler()
meta_train_no_temporal_s = meta_no_temporal_scaler.fit_transform(meta_train_no_temporal)
meta_calib_no_temporal_s = meta_no_temporal_scaler.transform(meta_calib_no_temporal)
test_meta_no_temporal_s = meta_no_temporal_scaler.transform(test_meta_no_temporal)

meta_no_temporal = XGBClassifier(
    n_estimators=180,
    max_depth=2,
    learning_rate=0.03,
    subsample=0.9,
    colsample_bytree=0.9,
    min_child_weight=5,
    reg_lambda=5,
    reg_alpha=1,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    random_state=SEED,
    tree_method="hist"
)

meta_no_temporal.fit(meta_train_no_temporal_s, meta_train_y)

val_no_temporal_prob = meta_no_temporal.predict_proba(meta_calib_no_temporal_s)[:, 1]
test_no_temporal_prob = meta_no_temporal.predict_proba(test_meta_no_temporal_s)[:, 1]

p_curve_nt, r_curve_nt, th_curve_nt = precision_recall_curve(
    meta_calib_y,
    val_no_temporal_prob
)

nt_best_th = 0.5
nt_best_f1 = -1

for p_val, r_val, th in zip(p_curve_nt, r_curve_nt, th_curve_nt):
    if p_val >= 0.80:
        f1_val = (2 * p_val * r_val) / (p_val + r_val + 1e-9)
        if f1_val > nt_best_f1:
            nt_best_f1 = f1_val
            nt_best_th = th

nt_pred = (test_no_temporal_prob >= nt_best_th).astype(int)

evaluate_binary_stage(
    "Meta-Model Without Temporal Expert",
    y_test_aligned,
    test_no_temporal_prob,
    threshold=nt_best_th
)

temporal_ablation_table = pd.DataFrame([
    {
        "Variant": "Meta with temporal expert",
        "Threshold": balanced_th,
        "Precision": precision_score(y_test_aligned, pred, zero_division=0),
        "Recall": recall_score(y_test_aligned, pred, zero_division=0),
        "F1-score": f1_score(y_test_aligned, pred, zero_division=0),
        "PR-AUC": average_precision_score(y_test_aligned, test_pred),
        "ROC-AUC": roc_auc_score(y_test_aligned, test_pred)
    },
    {
        "Variant": "Meta without temporal expert",
        "Threshold": nt_best_th,
        "Precision": precision_score(y_test_aligned, nt_pred, zero_division=0),
        "Recall": recall_score(y_test_aligned, nt_pred, zero_division=0),
        "F1-score": f1_score(y_test_aligned, nt_pred, zero_division=0),
        "PR-AUC": average_precision_score(y_test_aligned, test_no_temporal_prob),
        "ROC-AUC": roc_auc_score(y_test_aligned, test_no_temporal_prob)
    }
]).round(4)

print("\n================ TEMPORAL EXPERT META-ABLATION ================")
print(temporal_ablation_table.to_string(index=False))

temporal_ablation_table.to_csv(
    os.path.join(OUTPUT_DIR, "TEMPORAL_EXPERT_META_ABLATION.csv"),
    index=False
)

# =========================================================
# VALIDATION-SELECTED CHAMPION MODEL
# Prevents the final system from underperforming a strong base model.
# Selection uses validation-calibration only; test remains final reporting.
# =========================================================

def select_threshold_by_validation(y_true, y_prob, min_precision=0.80):
    p_curve, r_curve, th_curve = precision_recall_curve(y_true, y_prob)
    candidates = []

    for p, r, th in zip(p_curve, r_curve, th_curve):
        if p >= min_precision:
            f1 = (2 * p * r) / (p + r + 1e-9)
            candidates.append((th, p, r, f1))

    if not candidates:
        best_idx = int(np.argmax((2 * p_curve[:-1] * r_curve[:-1]) / (p_curve[:-1] + r_curve[:-1] + 1e-9)))
        return th_curve[best_idx], p_curve[best_idx], r_curve[best_idx], (
            2 * p_curve[best_idx] * r_curve[best_idx] /
            (p_curve[best_idx] + r_curve[best_idx] + 1e-9)
        )

    return max(candidates, key=lambda x: x[3])

champion_candidates = []

candidate_specs = [
    ("XGBoost Tuned Champion Candidate", val_xgb_calib, test_xgb_aligned),
    ("CatBoost Tuned Champion Candidate", val_cat_calib, test_cat_aligned),
    ("Federated Tuned Champion Candidate", val_fed_calib, test_fed_aligned),
    (f"{best_sequence_model_name} Tuned Champion Candidate", val_temporal_calib, test_lstm),
    ("Average Fusion Tuned Champion Candidate", val_avg_calib,
     (test_xgb_aligned + test_cat_aligned + test_fed_aligned + test_lstm) / 4),
    ("Meta Tuned Champion Candidate", val_pred, test_pred),
]

for name, val_prob_candidate, test_prob_candidate in candidate_specs:
    th, val_p, val_r, val_f1 = select_threshold_by_validation(
        y_val_aligned.values,
        val_prob_candidate,
        min_precision=0.80
    )

    test_hat = (test_prob_candidate >= th).astype(int)
    test_p = precision_score(y_test_aligned, test_hat, zero_division=0)
    test_r = recall_score(y_test_aligned, test_hat, zero_division=0)
    test_f1 = f1_score(y_test_aligned, test_hat, zero_division=0)

    champion_candidates.append({
        "Candidate": name,
        "Threshold": th,
        "Validation Precision": val_p,
        "Validation Recall": val_r,
        "Validation F1": val_f1,
        "Test Precision": test_p,
        "Test Recall": test_r,
        "Test F1": test_f1,
        "Test PR-AUC": average_precision_score(y_test_aligned, test_prob_candidate),
        "Test ROC-AUC": roc_auc_score(y_test_aligned, test_prob_candidate)
    })

champion_df = pd.DataFrame(champion_candidates).sort_values(
    ["Validation F1", "Validation Precision"],
    ascending=False
).reset_index(drop=True)

champion_df.to_csv(
    os.path.join(OUTPUT_DIR, "VALIDATION_SELECTED_CHAMPION_TABLE.csv"),
    index=False
)

champion_name = champion_df.loc[0, "Candidate"]
champion_threshold = float(champion_df.loc[0, "Threshold"])
champion_prob_map = {
    name: test_prob_candidate
    for name, _, test_prob_candidate in candidate_specs
}
champion_prob = champion_prob_map[champion_name]
champion_pred = (champion_prob >= champion_threshold).astype(int)

print("\n================ VALIDATION-SELECTED CHAMPION TABLE ================")
print(champion_df.round(4).to_string(index=False))
print("\nChampion selected by validation F1:", champion_name)

evaluate_binary_stage(
    "Validation-Selected Champion Model",
    y_test_aligned,
    champion_prob,
    threshold=champion_threshold
)

# =========================================================
# ALIGNED-ONLY FAIR MODEL COMPARISON
# All models are evaluated on the same sequence-eligible test rows.
# This avoids unfair comparison between full-test and aligned-test results.
# =========================================================

aligned_model_results = []

def add_aligned_result(model_name, y_true, y_prob, threshold):
    y_hat = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat).ravel()

    aligned_model_results.append({
        "Model": model_name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, y_hat),
        "Precision": precision_score(y_true, y_hat, zero_division=0),
        "Recall": recall_score(y_true, y_hat, zero_division=0),
        "F1-score": f1_score(y_true, y_hat, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Total": len(y_true)
    })

add_aligned_result("XGBoost Aligned", y_test_aligned, test_xgb_aligned, 0.5)
add_aligned_result("CatBoost Aligned", y_test_aligned, test_cat_aligned, 0.5)
add_aligned_result("Federated Aligned", y_test_aligned, test_fed_aligned, 0.5)
add_aligned_result(
    f"{best_sequence_model_name} Aligned",
    y_test_aligned,
    test_lstm,
    best_tcn_th
)
add_aligned_result("Average Fusion Aligned", y_test_aligned,
                   (test_xgb_aligned + test_cat_aligned + test_lstm + test_fed_aligned) / 4,
                   0.5)
add_aligned_result("Meta Balanced Aligned", y_test_aligned, test_pred, balanced_th)
add_aligned_result("Meta Harm-Minimized Aligned", y_test_aligned, test_pred, harm_best_th)
add_aligned_result("Validation-Selected Champion Aligned", y_test_aligned, champion_prob, champion_threshold)

aligned_comparison_df = pd.DataFrame(aligned_model_results).round(4)

print("\n\n================ ALIGNED-ONLY FAIR MODEL COMPARISON ================")
print(aligned_comparison_df.to_string(index=False))

aligned_comparison_path = os.path.join(OUTPUT_DIR, "ALIGNED_ONLY_MODEL_COMPARISON.csv")
aligned_comparison_df.to_csv(aligned_comparison_path, index=False)

print("\nAligned-only comparison table saved to:")
print(aligned_comparison_path)

# =========================================================
# STATISTICAL SIGNIFICANCE TEST: MCNEMAR TEST
# Tests whether classifier differences are statistically significant.
# =========================================================

print("\nRunning McNemar statistical significance tests...")

try:
    from scipy.stats import chi2

    def mcnemar_compare(y_true, pred_a, pred_b, name_a, name_b):
        y_true = np.asarray(y_true)
        pred_a = np.asarray(pred_a)
        pred_b = np.asarray(pred_b)

        correct_a = pred_a == y_true
        correct_b = pred_b == y_true

        b = np.sum(correct_a & ~correct_b)
        c = np.sum(~correct_a & correct_b)

        if (b + c) == 0:
            statistic = 0
            p_value = 1.0
        else:
            statistic = ((abs(b - c) - 1) ** 2) / (b + c)
            p_value = 1 - chi2.cdf(statistic, df=1)

        return {
            "Model A": name_a,
            "Model B": name_b,
            "A correct / B wrong": int(b),
            "A wrong / B correct": int(c),
            "McNemar statistic": statistic,
            "p-value": p_value,
            "Significant at 0.05": p_value < 0.05
        }

    xgb_pred_aligned = (test_xgb_aligned >= 0.5).astype(int)
    catboost_pred_aligned = (test_cat_aligned >= 0.5).astype(int)
    meta_balanced_pred = (test_pred >= balanced_th).astype(int)
    champion_pred_aligned = champion_pred

    mcnemar_results = pd.DataFrame([
        mcnemar_compare(
            y_test_aligned.values,
            champion_pred_aligned,
            xgb_pred_aligned,
            "Validation-Selected Champion",
            "XGBoost"
        ),
        mcnemar_compare(
            y_test_aligned.values,
            meta_balanced_pred,
            xgb_pred_aligned,
            "Meta-Balanced",
            "XGBoost"
        ),
        mcnemar_compare(
            y_test_aligned.values,
            meta_balanced_pred,
            champion_pred_aligned,
            "Meta-Balanced",
            "Validation-Selected Champion"
        ),
        mcnemar_compare(
            y_test_aligned.values,
            catboost_pred_aligned,
            xgb_pred_aligned,
            "CatBoost Default",
            "XGBoost"
        )
    ]).round(6)

    print("\n================ MCNEMAR SIGNIFICANCE TEST ================")
    print(mcnemar_results.to_string(index=False))

    mcnemar_results.to_csv(
        os.path.join(OUTPUT_DIR, "MCNEMAR_SIGNIFICANCE_TEST.csv"),
        index=False
    )

except Exception as e:
    print("McNemar test skipped due to error:", e)

# =========================================================
# MODULE 1: AML GRAPH INTELLIGENCE LAYER
# User-Device-Merchant-Beneficiary-Location Network
# =========================================================

print("\nRunning Module 1: AML Graph Intelligence Layer...")

import networkx as nx

aml_graph_df = df.copy()

# ---------------------------------------------------------
# Build heterogeneous AML graph
# Nodes:
#   user, device, merchant, beneficiary, location
# Edges:
#   user connected to entities used in transactions
# ---------------------------------------------------------

G_aml = nx.Graph()

def add_aml_edge(row, entity_col, entity_type):
    """
    Adds an edge between user and transaction entity.
    Example: user -> device, user -> merchant, user -> beneficiary.
    """
    if "user_id" not in row.index or entity_col not in row.index:
        return

    if pd.isna(row["user_id"]) or pd.isna(row[entity_col]):
        return

    user_node = f"user::{row['user_id']}"
    entity_node = f"{entity_type}::{row[entity_col]}"

    amount = row["Amount"] if "Amount" in row.index else 0
    fraud_label = row["Class"] if "Class" in row.index else 0

    if G_aml.has_edge(user_node, entity_node):
        G_aml[user_node][entity_node]["txn_count"] += 1
        G_aml[user_node][entity_node]["total_amount"] += amount
        G_aml[user_node][entity_node]["fraud_count"] += fraud_label
    else:
        G_aml.add_edge(
            user_node,
            entity_node,
            relation=entity_type,
            txn_count=1,
            total_amount=amount,
            fraud_count=fraud_label
        )

# Build graph from available entity columns
entity_columns = {
    "pseudo_device_id": "device",
    "pseudo_merchant_id": "merchant",
    "pseudo_beneficiary_id": "beneficiary",
    "pseudo_location_id": "location"
}

for _, row in aml_graph_df.iterrows():
    for col, entity_type in entity_columns.items():
        if col in aml_graph_df.columns:
            add_aml_edge(row, col, entity_type)

print("AML graph created.")
print("Total nodes:", G_aml.number_of_nodes())
print("Total edges:", G_aml.number_of_edges())

# ---------------------------------------------------------
# Scientific graph metrics
# ---------------------------------------------------------

degree_centrality = nx.degree_centrality(G_aml)
pagerank = nx.pagerank(G_aml, alpha=0.85)

try:
    betweenness_centrality = nx.betweenness_centrality(
        G_aml,
        k=min(1000, G_aml.number_of_nodes()),
        seed=SEED
    )
except Exception:
    betweenness_centrality = {node: 0 for node in G_aml.nodes()}

aml_node_rows = []

for node in G_aml.nodes():
    node_type = node.split("::")[0]

    neighbors = list(G_aml.neighbors(node))
    connected_users = [n for n in neighbors if n.startswith("user::")]

    incident_edges = G_aml.edges(node, data=True)

    total_txn_count = sum(edge_data.get("txn_count", 0) for _, _, edge_data in incident_edges)
    total_amount = sum(edge_data.get("total_amount", 0) for _, _, edge_data in incident_edges)
    total_fraud_count = sum(edge_data.get("fraud_count", 0) for _, _, edge_data in incident_edges)

    fraud_exposure_rate = total_fraud_count / max(total_txn_count, 1)

    aml_node_rows.append({
        "node": node,
        "node_type": node_type,
        "degree": G_aml.degree(node),
        "degree_centrality": degree_centrality.get(node, 0),
        "pagerank": pagerank.get(node, 0),
        "betweenness_centrality": betweenness_centrality.get(node, 0),
        "connected_user_count": len(connected_users),
        "total_txn_count": total_txn_count,
        "total_amount": total_amount,
        "fraud_exposure_rate": fraud_exposure_rate
    })

aml_node_risk_df = pd.DataFrame(aml_node_rows)

# Normalize safely
for col in ["degree_centrality", "pagerank", "betweenness_centrality", "connected_user_count", "total_amount", "fraud_exposure_rate"]:
    max_val = aml_node_risk_df[col].max()
    if max_val > 0:
        aml_node_risk_df[f"{col}_norm"] = aml_node_risk_df[col] / max_val
    else:
        aml_node_risk_df[f"{col}_norm"] = 0

# =========================================================
# IMPROVED AML GRAPH RISK SCORE
# Centrality x Fraud Exposure Above Baseline x Shared-User Behaviour
# =========================================================

# Dataset-level fraud baseline
global_fraud_rate = df["Class"].mean()

print("\nGlobal fraud baseline:", round(global_fraud_rate, 4))

# ---------------------------------------------------------
# 1. Fraud lift
# Measures whether this entity has fraud exposure above normal dataset level.
# Example:
# fraud_exposure_rate = 0.10 and global_fraud_rate = 0.05
# fraud_lift = 2.0
# ---------------------------------------------------------

aml_node_risk_df["fraud_lift"] = (
    aml_node_risk_df["fraud_exposure_rate"] / (global_fraud_rate + 1e-6)
)

# Cap extreme values so one noisy small entity does not dominate
aml_node_risk_df["fraud_lift_capped"] = aml_node_risk_df["fraud_lift"].clip(0, 5)

# Convert fraud lift into suspicious exposure score
# If fraud_lift <= 1, entity is not above baseline, so score becomes 0
aml_node_risk_df["fraud_excess_score"] = (
    (aml_node_risk_df["fraud_lift_capped"] - 1) / 4
).clip(0, 1)

# ---------------------------------------------------------
# 2. Shared-user behaviour
# AML risk is higher when one entity connects many users.
# But we use log scaling so large normal merchants do not dominate too much.
# ---------------------------------------------------------

aml_node_risk_df["shared_user_score"] = np.log1p(
    aml_node_risk_df["connected_user_count"]
)

max_shared_user_score = aml_node_risk_df["shared_user_score"].max()

if max_shared_user_score > 0:
    aml_node_risk_df["shared_user_score"] = (
        aml_node_risk_df["shared_user_score"] / max_shared_user_score
    )
else:
    aml_node_risk_df["shared_user_score"] = 0

# ---------------------------------------------------------
# 3. Suspicious volume score
# Uses transaction count and amount, but with log scaling.
# This avoids ranking only large normal merchants.
# ---------------------------------------------------------

aml_node_risk_df["txn_volume_score"] = np.log1p(
    aml_node_risk_df["total_txn_count"]
)

max_txn_volume_score = aml_node_risk_df["txn_volume_score"].max()

if max_txn_volume_score > 0:
    aml_node_risk_df["txn_volume_score"] = (
        aml_node_risk_df["txn_volume_score"] / max_txn_volume_score
    )
else:
    aml_node_risk_df["txn_volume_score"] = 0

aml_node_risk_df["amount_volume_score"] = np.log1p(
    aml_node_risk_df["total_amount"]
)

max_amount_volume_score = aml_node_risk_df["amount_volume_score"].max()

if max_amount_volume_score > 0:
    aml_node_risk_df["amount_volume_score"] = (
        aml_node_risk_df["amount_volume_score"] / max_amount_volume_score
    )
else:
    aml_node_risk_df["amount_volume_score"] = 0

# ---------------------------------------------------------
# 4. Centrality score
# Combines PageRank, degree centrality, and betweenness.
# ---------------------------------------------------------

aml_node_risk_df["centrality_score"] = (
    aml_node_risk_df["pagerank_norm"] * 0.45 +
    aml_node_risk_df["degree_centrality_norm"] * 0.30 +
    aml_node_risk_df["betweenness_centrality_norm"] * 0.25
)

# ---------------------------------------------------------
# 5. Entity-type weighting
# In AML, beneficiaries and devices are often more suspicious than regular merchants.
# Merchants can be high-volume naturally, so give them slightly lower weight.
# ---------------------------------------------------------

entity_type_weight = {
    "beneficiary": 1.25,
    "device": 1.20,
    "user": 1.10,
    "location": 0.90,
    "merchant": 0.75
}

aml_node_risk_df["entity_type_weight"] = (
    aml_node_risk_df["node_type"].map(entity_type_weight).fillna(1.0)
)

# ---------------------------------------------------------
# 6. Final improved AML graph risk score
# Main idea:
# High risk = central entity + above-baseline fraud + shared behaviour
# ---------------------------------------------------------

aml_node_risk_df["aml_graph_risk_score_v2"] = (
    (
        aml_node_risk_df["centrality_score"] * 0.30 +
        aml_node_risk_df["fraud_excess_score"] * 0.35 +
        aml_node_risk_df["shared_user_score"] * 0.20 +
        aml_node_risk_df["txn_volume_score"] * 0.10 +
        aml_node_risk_df["amount_volume_score"] * 0.05
    )
    * aml_node_risk_df["entity_type_weight"]
)

# ---------------------------------------------------------
# 7. AML risk labels
# ---------------------------------------------------------

def assign_aml_graph_level(score):
    if score >= 0.70:
        return "CRITICAL_GRAPH_AML_RISK"
    elif score >= 0.50:
        return "HIGH_GRAPH_AML_RISK"
    elif score >= 0.30:
        return "MEDIUM_GRAPH_AML_RISK"
    else:
        return "LOW_GRAPH_AML_RISK"

aml_node_risk_df["aml_graph_risk_level_v2"] = (
    aml_node_risk_df["aml_graph_risk_score_v2"].apply(assign_aml_graph_level)
)

# Sort using improved score
aml_node_risk_df = aml_node_risk_df.sort_values(
    "aml_graph_risk_score_v2",
    ascending=False
)

def anonymize_aml_node_name(node):
    node = str(node)
    if "::" in node:
        node_type, node_id = node.split("::", 1)
    else:
        node_type, node_id = "entity", node

    digits = "".join(ch for ch in node_id if ch.isdigit())
    suffix = digits if digits else str(abs(hash(node_id)) % 10000)

    label_map = {
        "device": "Device",
        "merchant": "Merchant",
        "beneficiary": "Beneficiary",
        "location": "Location",
        "user": "User"
    }
    return f"{label_map.get(node_type, 'Entity')} {suffix}"

# Create anonymized display names BEFORE printing/saving.
# This fixes KeyError: ['display_node'] not in index.
aml_node_risk_df["display_node"] = aml_node_risk_df["node"].apply(anonymize_aml_node_name)

print("\nTop AML graph-risk nodes using improved score:")
print(
    aml_node_risk_df[
        [
            "display_node",
            "node_type",
            "degree",
            "connected_user_count",
            "fraud_exposure_rate",
            "fraud_lift",
            "centrality_score",
            "aml_graph_risk_score_v2",
            "aml_graph_risk_level_v2"
        ]
    ].head(20).round(4).to_string(index=False)
)
aml_node_risk_df = aml_node_risk_df.sort_values(
    "aml_graph_risk_score_v2",
    ascending=False
)

aml_node_risk_path = os.path.join(OUTPUT_DIR, "AML_GRAPH_NODE_RISK_TABLE_V2.csv")

aml_node_risk_df.to_csv(
    aml_node_risk_path,
    index=False
)

aml_node_risk_anon_path = os.path.join(OUTPUT_DIR, "AML_GRAPH_NODE_RISK_TABLE_V2_ANONYMIZED.csv")
aml_node_risk_df.drop(columns=["node"], errors="ignore").to_csv(
    aml_node_risk_anon_path,
    index=False
)

# =========================================================
# MAP AML GRAPH RISK BACK TO TEST TRANSACTIONS
# Transaction-level AML graph evidence for SAFIR explanations.
# This defines safir_graph_df and the *_graph_risk_map variables used later.
# =========================================================

def build_node_risk_map(entity_type):
    temp = aml_node_risk_df[aml_node_risk_df["node_type"] == entity_type].copy()
    temp["entity_id"] = temp["node"].astype(str).str.replace(
        f"{entity_type}::", "", regex=False
    )
    return temp.set_index("entity_id")["aml_graph_risk_score_v2"].to_dict()

device_graph_risk_map = build_node_risk_map("device")
merchant_graph_risk_map = build_node_risk_map("merchant")
beneficiary_graph_risk_map = build_node_risk_map("beneficiary")
location_graph_risk_map = build_node_risk_map("location")

safir_graph_df = df.iloc[test_idx].copy()

safir_graph_df["device_graph_risk"] = (
    safir_graph_df["pseudo_device_id"].astype(str).map(device_graph_risk_map).fillna(0)
    if "pseudo_device_id" in safir_graph_df.columns else 0
)

safir_graph_df["merchant_graph_risk"] = (
    safir_graph_df["pseudo_merchant_id"].astype(str).map(merchant_graph_risk_map).fillna(0)
    if "pseudo_merchant_id" in safir_graph_df.columns else 0
)

safir_graph_df["beneficiary_graph_risk"] = (
    safir_graph_df["pseudo_beneficiary_id"].astype(str).map(beneficiary_graph_risk_map).fillna(0)
    if "pseudo_beneficiary_id" in safir_graph_df.columns else 0
)

safir_graph_df["location_graph_risk"] = (
    safir_graph_df["pseudo_location_id"].astype(str).map(location_graph_risk_map).fillna(0)
    if "pseudo_location_id" in safir_graph_df.columns else 0
)

safir_graph_df["txn_aml_graph_risk"] = safir_graph_df[
    [
        "device_graph_risk",
        "merchant_graph_risk",
        "beneficiary_graph_risk",
        "location_graph_risk"
    ]
].max(axis=1)

print("\nTop improved AML graph-risk nodes:")
print(
    aml_node_risk_df[
        [
            "display_node",
            "node_type",
            "degree",
            "connected_user_count",
            "fraud_exposure_rate",
            "fraud_lift",
            "centrality_score",
            "aml_graph_risk_score_v2",
            "aml_graph_risk_level_v2"
        ]
    ].head(20).round(4).to_string(index=False)
)

print("\nAML graph node risk table saved to:")
print(aml_node_risk_path)

# ---------------------------------------------------------
# Graph summary table
# ---------------------------------------------------------

aml_graph_summary = pd.DataFrame({
    "Metric": [
        "Total AML Graph Nodes",
        "Total AML Graph Edges",
        "User Nodes",
        "Device Nodes",
        "Merchant Nodes",
        "Beneficiary Nodes",
        "Location Nodes",
        "Average Degree",
        "Graph Density",
        "Connected Components"
    ],
    "Value": [
        G_aml.number_of_nodes(),
        G_aml.number_of_edges(),
        sum(1 for n in G_aml.nodes() if n.startswith("user::")),
        sum(1 for n in G_aml.nodes() if n.startswith("device::")),
        sum(1 for n in G_aml.nodes() if n.startswith("merchant::")),
        sum(1 for n in G_aml.nodes() if n.startswith("beneficiary::")),
        sum(1 for n in G_aml.nodes() if n.startswith("location::")),
        round(np.mean([d for _, d in G_aml.degree()]), 4) if G_aml.number_of_nodes() > 0 else 0,
        round(nx.density(G_aml), 6),
        nx.number_connected_components(G_aml)
    ]
})

aml_graph_summary_path = os.path.join(OUTPUT_DIR, "AML_GRAPH_SUMMARY.csv")

aml_graph_summary.to_csv(
    aml_graph_summary_path,
    index=False
)

print("\nAML graph summary:")
print(aml_graph_summary.to_string(index=False))

# ---------------------------------------------------------
# Figure: Top AML graph risk nodes
# ---------------------------------------------------------

# ---------------------------------------------------------
# Figure: Top improved AML graph risk nodes
# ---------------------------------------------------------

top_graph_nodes = aml_node_risk_df.head(15).copy()

plt.figure(figsize=(12, 6))

plt.bar(
    top_graph_nodes["node"].astype(str),
    top_graph_nodes["aml_graph_risk_score_v2"]
)

plt.xticks(rotation=35, ha="right")
plt.ylabel("Improved AML Graph Risk Score")
plt.title("Top AML Graph-Risk Entities Using Fraud-Lift Adjusted Score")
plt.grid(axis="y", alpha=0.3)

finalize_plot("FIGURE_24_top_aml_graph_risk_entities_v2.png")

print("Improved AML graph figure displayed.")

# =========================================================
# FIGURE: FRAUD RING EGO NETWORK
# Visualizes one high-risk AML graph entity and connected users.
# =========================================================

try:
    top_ring_node = aml_node_risk_df.iloc[0]["node"]
    ego = nx.ego_graph(G_aml, top_ring_node, radius=1)

    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(ego, seed=SEED)

    node_colors = []
    node_sizes = []

    for node in ego.nodes():
        if node == top_ring_node:
            node_colors.append("red")
            node_sizes.append(700)
        elif node.startswith("user::"):
            node_colors.append("orange")
            node_sizes.append(250)
        else:
            node_colors.append("lightblue")
            node_sizes.append(250)

    nx.draw_networkx_nodes(
        ego,
        pos,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.85
    )

    nx.draw_networkx_edges(
        ego,
        pos,
        alpha=0.4
    )

    labels = {
        node: node.split("::")[0] if node != top_ring_node else top_ring_node
        for node in ego.nodes()
    }

    nx.draw_networkx_labels(
        ego,
        pos,
        labels=labels,
        font_size=8
    )

    plt.title(f"Fraud Ring Ego Network: {top_ring_node}")
    plt.axis("off")
    finalize_plot("FIGURE_fraud_ring_ego_network.png")
except Exception as e:
    print("Fraud ring ego network figure skipped due to error:", e)

# =========================================================
# IMPROVED AML GRAPH RISK SUMMARY
# =========================================================

aml_graph_risk_summary_v2 = (
    aml_node_risk_df
    .groupby(["node_type", "aml_graph_risk_level_v2"])
    .size()
    .reset_index(name="count")
    .sort_values(["node_type", "aml_graph_risk_level_v2"])
)

aml_graph_risk_summary_v2_path = os.path.join(OUTPUT_DIR, "AML_GRAPH_RISK_SUMMARY_V2.csv")

aml_graph_risk_summary_v2.to_csv(
    aml_graph_risk_summary_v2_path,
    index=False
)

print("\nImproved AML graph risk summary:")
print(aml_graph_risk_summary_v2.to_string(index=False))

print("\nImproved AML graph risk summary saved to:")
print(aml_graph_risk_summary_v2_path)
# =========================================================
# DEPLOYMENT-SAFE AML GRAPH RISK DIAGNOSTIC
# Uses TRAIN labels only to calculate entity risk,
# then maps that risk to future test transactions.
# This avoids test-label leakage in AML graph evidence.
# =========================================================

print("\nRunning deployment-safe AML graph risk diagnostic...")

train_graph_df = df.iloc[:train_end].copy()
test_graph_df = df.iloc[test_idx].copy()

entity_cols_for_safe_graph = [
    "pseudo_device_id",
    "pseudo_merchant_id",
    "pseudo_beneficiary_id",
    "pseudo_location_id"
]

entity_cols_for_safe_graph = [
    c for c in entity_cols_for_safe_graph
    if c in train_graph_df.columns
]

global_train_fraud_rate = train_graph_df["Class"].mean()

safe_graph_feature_df = pd.DataFrame(index=test_graph_df.index)

for entity_col in entity_cols_for_safe_graph:

    prefix = entity_col.replace("pseudo_", "").replace("_id", "")

    entity_stats = train_graph_df.groupby(entity_col).agg(
        train_entity_txn_count=("Class", "count"),
        train_entity_fraud_rate=("Class", "mean"),
        train_entity_total_amount=("Amount", "sum"),
        train_entity_unique_users=("user_id", "nunique")
    )

    entity_stats[f"{prefix}_fraud_lift_train"] = (
        entity_stats["train_entity_fraud_rate"] / (global_train_fraud_rate + 1e-6)
    )

    entity_stats[f"{prefix}_safe_graph_risk"] = (
        np.log1p(entity_stats["train_entity_txn_count"]) * 0.20 +
        np.log1p(entity_stats["train_entity_unique_users"]) * 0.20 +
        entity_stats[f"{prefix}_fraud_lift_train"].clip(0, 10) * 0.60
    )

    max_risk = entity_stats[f"{prefix}_safe_graph_risk"].max()

    if max_risk > 0:
        entity_stats[f"{prefix}_safe_graph_risk"] = (
            entity_stats[f"{prefix}_safe_graph_risk"] / max_risk
        )

    risk_map = entity_stats[f"{prefix}_safe_graph_risk"]

    safe_graph_feature_df[f"{prefix}_safe_graph_risk"] = (
        test_graph_df[entity_col].map(risk_map).fillna(0)
    )

safe_graph_feature_df["combined_safe_graph_risk"] = safe_graph_feature_df.mean(axis=1)

safe_graph_diag = pd.DataFrame({
    "true_label": y_test_aligned.values,
    "combined_safe_graph_risk": safe_graph_feature_df.loc[test_idx, "combined_safe_graph_risk"].values
})

safe_graph_summary = safe_graph_diag.groupby(
    pd.qcut(
        safe_graph_diag["combined_safe_graph_risk"],
        q=5,
        duplicates="drop"
    )
).agg(
    count=("true_label", "count"),
    fraud_rate=("true_label", "mean"),
    avg_safe_graph_risk=("combined_safe_graph_risk", "mean")
).reset_index()

safe_graph_auc = roc_auc_score(
    safe_graph_diag["true_label"],
    safe_graph_diag["combined_safe_graph_risk"]
)

safe_graph_pr_auc = average_precision_score(
    safe_graph_diag["true_label"],
    safe_graph_diag["combined_safe_graph_risk"]
)

safe_graph_metrics = pd.DataFrame({
    "Metric": [
        "Train-only global fraud rate",
        "Safe graph ROC-AUC",
        "Safe graph PR-AUC"
    ],
    "Value": [
        round(global_train_fraud_rate, 4),
        round(safe_graph_auc, 4),
        round(safe_graph_pr_auc, 4)
    ]
})

print("\n================ DEPLOYMENT-SAFE AML GRAPH DIAGNOSTIC ================")
print(safe_graph_metrics.to_string(index=False))
print("\nSafe graph risk quantile summary:")
print(safe_graph_summary.round(4).to_string(index=False))

safe_graph_feature_df.to_csv(
    os.path.join(OUTPUT_DIR, "DEPLOYMENT_SAFE_AML_GRAPH_RISK_FEATURES.csv"),
    index=False
)

safe_graph_summary.to_csv(
    os.path.join(OUTPUT_DIR, "DEPLOYMENT_SAFE_AML_GRAPH_RISK_QUANTILES.csv"),
    index=False
)

safe_graph_metrics.to_csv(
    os.path.join(OUTPUT_DIR, "DEPLOYMENT_SAFE_AML_GRAPH_RISK_METRICS.csv"),
    index=False
)
# =========================================================
# FIGURE 22: ALIGNED-ONLY FAIR MODEL COMPARISON
# Shows fair comparison on the same sequence-eligible test subset
# =========================================================

plot_df = aligned_comparison_df.copy()
plot_df = plot_df.sort_values("F1-score", ascending=False).reset_index(drop=True)

x = np.arange(len(plot_df))
width = 0.25

plt.figure(figsize=(13, 6))

bars_p = plt.bar(x - width, plot_df["Precision"], width, label="Precision")
bars_r = plt.bar(x, plot_df["Recall"], width, label="Recall")
bars_f = plt.bar(x + width, plot_df["F1-score"], width, label="F1-score")

plt.xticks(x, plot_df["Model"], rotation=30, ha="right")
plt.ylabel("Score")
plt.ylim(0, 1.08)
plt.title("Aligned-Only Fair Model Comparison")
plt.legend(frameon=True)
plt.grid(axis="y", alpha=0.25)

for bars in [bars_p, bars_r, bars_f]:
    for bar in bars:
        h = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.015,
            f"{h:.2f}",
            ha="center",
            fontsize=8
        )

plt.tight_layout()
finalize_plot("FIGURE_22_aligned_only_fair_comparison.png")
# =========================================================
# FIGURE 6: PRECISION-RECALL CURVES
# Best for imbalanced fraud detection comparison
# =========================================================

plt.figure(figsize=(11, 7))

models_for_pr = {
    "XGBoost": (y_test_aligned, test_xgb_aligned),
    "CatBoost": (y_test_aligned, test_cat_aligned),
    "Federated": (y_test_aligned, test_fed_aligned),
    best_sequence_model_name: (y_test_aligned, test_lstm),
    "Meta-Model": (y_test_aligned, test_pred)
}
# Sort legend by AP score, highest first
pr_items = []

for name, (yt, yp) in models_for_pr.items():
    p_curve, r_curve, _ = precision_recall_curve(yt, yp)
    ap = average_precision_score(yt, yp)
    pr_items.append((ap, name, r_curve, p_curve))

pr_items = sorted(pr_items, reverse=True)

for ap, name, r_curve, p_curve in pr_items:
    plt.plot(
        r_curve,
        p_curve,
        label=f"{name}  |  AP = {ap:.3f}",
        linewidth=2.4
    )

fraud_rate_aligned = y_test_aligned.mean()
plt.axhline(
    fraud_rate_aligned,
    linestyle="--",
    linewidth=1.8,
    label=f"Random baseline = {fraud_rate_aligned:.3f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curves for Fraud Detection Models")
plt.xlim(0, 1.01)
plt.ylim(0, 1.05)
plt.legend(loc="lower left", frameon=True)
plt.grid(alpha=0.25)

finalize_plot("FIGURE_6_precision_recall_curves.png")

# =========================================================
# FIGURE 14: FALSE POSITIVES VS FALSE NEGATIVES BY MODEL
# Shows customer-friction vs missed-fraud trade-off
# =========================================================

error_df = pd.DataFrame(stage_results)

error_df = error_df[
    error_df["Stage"].isin([
        "Federated Fraud Model",
        "XGBoost Fraud Model",
        "CatBoost Fraud Model",
        "Strict No-Shortcut XGBoost",
        selected_temporal_stage,
        "Meta-Model Harm-Minimized Threshold",
        "Meta-Model Balanced Precision Mode"
    ])
].copy()

error_df["Stage"] = error_df["Stage"].replace({
    "Federated Fraud Model": "Federated",
    "XGBoost Fraud Model": "XGBoost",
    "CatBoost Fraud Model": "CatBoost",
    "Strict No-Shortcut XGBoost": "No-Shortcut XGB",
  selected_temporal_stage: best_sequence_model_name,
    "Meta-Model Harm-Minimized Threshold": "Meta-Harm",
    "Meta-Model Balanced Precision Mode": "Meta-Balanced"
})

x = np.arange(len(error_df))
width = 0.35

plt.figure(figsize=(12, 6))

fp_bars = plt.bar(
    x - width / 2,
    error_df["FP"],
    width,
    label="False Positives"
)

fn_bars = plt.bar(
    x + width / 2,
    error_df["FN"],
    width,
    label="False Negatives"
)

plt.xticks(x, error_df["Stage"], rotation=30, ha="right")
plt.ylabel("Number of Transactions")
plt.title("False Positives vs False Negatives by Model")
plt.legend(frameon=True)
plt.grid(axis="y", alpha=0.25)

for bars in [fp_bars, fn_bars]:
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 5,
            f"{int(height)}",
            ha="center",
            fontsize=8
        )

finalize_plot("FIGURE_14_fp_fn_comparison.png")


# =========================================================
# FIGURE 15: META-MODEL PROBABILITY DISTRIBUTION
# Shows separation between legitimate and fraud transactions
# =========================================================

prob_dist_df = pd.DataFrame({
    "true_label": y_test_aligned.values,
    "fraud_probability": test_pred
})

plt.figure(figsize=(11, 6))

plt.hist(
    prob_dist_df[prob_dist_df["true_label"] == 0]["fraud_probability"],
    bins=50,
    alpha=0.60,
    density=True,
    label="Legitimate"
)

plt.hist(
    prob_dist_df[prob_dist_df["true_label"] == 1]["fraud_probability"],
    bins=50,
    alpha=0.60,
    density=True,
    label="Fraud"
)

plt.axvline(
    balanced_th,
    linestyle="--",
    linewidth=2,
    label=f"Balanced Threshold = {balanced_th:.3f}"
)

plt.axvline(
    harm_best_th,
    linestyle=":",
    linewidth=2.5,
    label=f"Harm-Min Threshold = {harm_best_th:.3f}"
)

plt.xlabel("Meta-Model Fraud Probability")
plt.ylabel("Density")
plt.title("Fraud Probability Distribution by True Class")
plt.legend(frameon=True)
plt.grid(axis="y", alpha=0.25)

finalize_plot("FIGURE_15_probability_distribution.png")


# =========================================================
# FIGURE 16: CALIBRATION / RELIABILITY CURVE
# Shows whether fraud probabilities are trustworthy
# =========================================================

prob_true, prob_pred = calibration_curve(
    y_test_aligned.values,
    test_pred,
    n_bins=10,
    strategy="quantile"
)

plt.figure(figsize=(7, 7))

plt.plot(
    prob_pred,
    prob_true,
    marker="o",
    linewidth=2.5,
    label="Meta-Model"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=2,
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Observed Fraud Rate")
plt.title("Calibration / Reliability Curve")
plt.legend(frameon=True)
plt.grid(alpha=0.25)
plt.xlim(0, 1)
plt.ylim(0, 1)

finalize_plot("FIGURE_16_calibration_curve.png")


# =========================================================
# FIGURE 17: MODEL DISAGREEMENT DISTRIBUTION
# Shows uncertainty caused by expert-model conflict
# =========================================================

test_model_disagreement = np.std(
    np.vstack([
        test_xgb_aligned,
        test_cat_aligned,
        test_lstm,
        test_fed_aligned
    ]),
    axis=0
)

plt.figure(figsize=(10, 6))

plt.hist(
    test_model_disagreement[y_test_aligned.values == 0],
    bins=40,
    alpha=0.6,
    label="Legitimate"
)

plt.hist(
    test_model_disagreement[y_test_aligned.values == 1],
    bins=40,
    alpha=0.6,
    label="Fraud"
)

plt.xlabel("Model Disagreement")
plt.ylabel("Number of Transactions")
plt.title("Distribution of Expert Model Disagreement")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
finalize_plot("FIGURE_17_model_disagreement_distribution.png")

# =========================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# Publication-grade statistical reliability
# =========================================================

def bootstrap_metric_ci(y_true, y_prob, threshold, metric_fn, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    scores = []

    for _ in range(n_boot):
        idx_boot = rng.integers(0, len(y_true), len(y_true))
        yt = y_true[idx_boot]
        yp = y_prob[idx_boot]
        yh = (yp >= threshold).astype(int)

        try:
            scores.append(metric_fn(yt, yh))
        except Exception:
            continue

    return np.percentile(scores, [2.5, 50, 97.5])

precision_ci = bootstrap_metric_ci(
    y_test_aligned.values,
    test_pred,
    balanced_th,
    lambda yt, yh: precision_score(yt, yh, zero_division=0)
)

recall_ci = bootstrap_metric_ci(
    y_test_aligned.values,
    test_pred,
    balanced_th,
    lambda yt, yh: recall_score(yt, yh, zero_division=0)
)

f1_ci = bootstrap_metric_ci(
    y_test_aligned.values,
    test_pred,
    balanced_th,
    lambda yt, yh: f1_score(yt, yh, zero_division=0)
)

# =========================================================
# BOOTSTRAP CONFIDENCE INTERVAL TABLE
# =========================================================

bootstrap_ci_table = pd.DataFrame({
    "Metric": ["Precision", "Recall", "F1-score"],
    "Lower 95% CI": [
        precision_ci[0],
        recall_ci[0],
        f1_ci[0]
    ],
    "Median": [
        precision_ci[1],
        recall_ci[1],
        f1_ci[1]
    ],
    "Upper 95% CI": [
        precision_ci[2],
        recall_ci[2],
        f1_ci[2]
    ]
}).round(4)

print("\n\n================ BOOTSTRAP CONFIDENCE INTERVAL TABLE ================")
print(bootstrap_ci_table.to_string(index=False))

bootstrap_ci_table.to_csv(
    os.path.join(OUTPUT_DIR, "BOOTSTRAP_CONFIDENCE_INTERVAL_TABLE.csv"),
    index=False
)
# =========================================================
# SAFIR LAYER:
# Suspicion Attribution + Friction-Aware Intervention
# =========================================================

safir_df = df.iloc[test_idx].copy()
safir_df = pd.concat(
    [
        safir_df.reset_index(drop=True),
        pbml_features.iloc[test_idx].reset_index(drop=True)
    ],
    axis=1
)
safir_df["fraud_probability"] = test_pred
safir_df["xgb_probability"] = test_xgb_aligned
safir_df["catboost_probability"] = test_cat_aligned

# Selected temporal model probability: GRU-Attention or TCN
safir_df["temporal_probability"] = test_lstm

safir_df["fed_probability"] = test_fed_aligned
safir_df["model_disagreement"] = np.std(
    np.vstack([test_xgb_aligned, test_cat_aligned, test_lstm, test_fed_aligned]),
    axis=0
)
safir_df["conformal_lower"] = test_lower
safir_df["conformal_upper"] = test_upper
safir_df["conformal_uncertain"] = conformal_uncertain

# Add aligned family/channel context to SAFIR-XAI.
# This fixes the earlier issue where XAI printed family=0.00 and channel=0.00.
aligned_test_local_idx = np.asarray(test_idx) - val_end

for arr_name, arr_values in {
    "predicted_family_class": test_family_pred,
    "predicted_channel_class": test_channel_pred,
    "predicted_family_confidence": test_family_conf,
    "predicted_channel_confidence": test_channel_conf,
    "predicted_family_uncertainty_margin": test_family_margin,
    "predicted_channel_uncertainty_margin": test_channel_margin,
    "predicted_family_channel_conflict": test_conflict_score
}.items():
    safir_df[arr_name] = np.asarray(arr_values)[aligned_test_local_idx]

safir_df["predicted_family_label"] = le_family.inverse_transform(
    safir_df["predicted_family_class"].astype(int).values
)

safir_df["predicted_channel_label"] = le_channel.inverse_transform(
    safir_df["predicted_channel_class"].astype(int).values
)

# Add transaction-level AML graph risk evidence to SAFIR.
# These columns were mapped from the AML graph node-risk table.
for graph_col in [
    "device_graph_risk",
    "merchant_graph_risk",
    "beneficiary_graph_risk",
    "location_graph_risk",
    "txn_aml_graph_risk"
]:
    if graph_col in safir_graph_df.columns:
        safir_df[graph_col] = safir_graph_df[graph_col].values
    else:
        safir_df[graph_col] = 0.0

def safe_col(row, col, default=0):
    return row[col] if col in row.index else default

def assign_suspicion_cause(row):
    fraud_prob = row["fraud_probability"]

    if (
        safe_col(row, "new_beneficiary_flag") == 1 and
        safe_col(row, "Amount") > safe_col(row, "user_avg_amount_dynamic", 1) * 3 and
        str(safe_col(row, "channel_4class", "")).upper() == "DIGITAL_TRANSFER"
    ):
        return "APP_SCAM_RISK"

    if (
        0.20 <= fraud_prob < 0.85 and
        safe_col(row, "cross_border_score") > 0 and
        safe_col(row, "is_known_device") == 1 and
        safe_col(row, "device_trust_score") > 0.75 and
        safe_col(row, "new_device_flag") == 0 and
        safe_col(row, "new_beneficiary_flag") == 0 and
        safe_col(row, "merchant_trust_score") > 0.55 and
        row["model_disagreement"] < 0.35
    ):
        return "SHARED_ACCOUNT_USE"

    if (
        safe_col(row, "spending_spike_flag") == 1 and
        safe_col(row, "is_known_device") == 1 and
        safe_col(row, "merchant_trust_score") > 0.55 and
        safe_col(row, "new_beneficiary_flag") == 0 and
        safe_col(row, "behavior_channel_conflict") == 0
    ):
        return "LIFE_EVENT_ANOMALY"

    if (
         safe_col(row, "cross_border_score") > 0 and
        safe_col(row, "is_known_device") == 1 and
        safe_col(row, "device_trust_score") > 0.85 and
        safe_col(row, "merchant_trust_score") > 0.75 and
        safe_col(row, "new_device_flag") == 0 and
        safe_col(row, "new_beneficiary_flag") == 0 and
        row["model_disagreement"] < 0.20 and
        fraud_prob < 0.30
    ):
        return "TRUSTED_TRAVEL_ANOMALY"

    if (
        safe_col(row, "txn_aml_graph_risk") >= 0.60 and
        fraud_prob >= 0.50
    ):
        return "FRAUD_RING_INFRASTRUCTURE"

    if (
        safe_col(row, "cross_border_score") > 0 and
        fraud_prob >= 0.50
    ):
        return "HIGH_RISK_CROSS_BORDER"
    
    if (
        safe_col(row, "pbml_high_deviation_flag") == 1 and
        safe_col(row, "pbml_entity_novelty_score") > 0.30 and
        fraud_prob >= 0.45
    ):
        return "USER_BEHAVIOUR_DEVIATION"

    # Conformal uncertainty should be checked before malicious fraud fallback
    if safe_col(row, "conformal_uncertain") == 1:
        return "CONFORMAL_UNCERTAINTY"

    if (
        fraud_prob >= 0.70 and
        (
            safe_col(row, "new_device_flag") == 1 or
            safe_col(row, "new_beneficiary_flag") == 1 or
            safe_col(row, "device_trust_score") < 0.40 or
            safe_col(row, "merchant_trust_score") < 0.40
        )
    ):
        return "MALICIOUS_FRAUD"

    if row["model_disagreement"] > 0.25:
        return "MODEL_UNCERTAINTY"

    if fraud_prob < 0.20:
        return "NORMAL_LEGITIMATE"

    return "SUSPICIOUS_UNCLEAR"


def safir_intervention(row):
    p = row["fraud_probability"]
    cause = row["suspicion_cause"]

    if cause == "NORMAL_LEGITIMATE":
        return "ALLOW"
    if cause == "CONFORMAL_UNCERTAINTY":
        return "OTP / REVIEW"

    if cause in ["LIFE_EVENT_ANOMALY", "SHARED_ACCOUNT_USE", "TRUSTED_TRAVEL_ANOMALY"]:
        if p < 0.30:
            return "ALLOW"
        elif p < 0.70:
            return "OTP / CONTEXT CONFIRMATION"
        else:
            return "HUMAN REVIEW"

    if cause == "HIGH_RISK_CROSS_BORDER":
        if p >= 0.85:
            return "BLOCK"
        else:
            return "HUMAN REVIEW"

    if cause == "FRAUD_RING_INFRASTRUCTURE":
        if p >= 0.80:
            return "BLOCK"
        else:
            return "HUMAN REVIEW"

    if cause == "USER_BEHAVIOUR_DEVIATION":
        if p < 0.65:
            return "OTP / CONTEXT CONFIRMATION"
        elif p < 0.85:
            return "HUMAN REVIEW"
        else:
            return "BLOCK"

    if cause == "APP_SCAM_RISK":
        if p < 0.70:
            return "SMART WARNING"
        else:
            return "DELAY + HUMAN REVIEW"

    if cause == "MODEL_UNCERTAINTY":
        return "OTP / REVIEW"

    if cause == "MALICIOUS_FRAUD":
        if p >= 0.85:
            return "BLOCK"
        else:
            return "HUMAN REVIEW"

    if p < 0.20:
        return "ALLOW"
    elif p < 0.70:
        return "OTP / REVIEW"
    else:
        return "BLOCK"

safir_df["suspicion_cause"] = safir_df.apply(assign_suspicion_cause, axis=1)
safir_df["safir_action"] = safir_df.apply(safir_intervention, axis=1)

# =========================================================
# SAFIR EVIDENCE CARDS
# Human-readable fraud explanation for each transaction.
# =========================================================

def build_safir_evidence(row):
    evidence = []

    if safe_col(row, "fraud_probability") >= 0.80:
        evidence.append(f"High fraud probability: {safe_col(row, 'fraud_probability'):.3f}")

    if safe_col(row, "pbml_high_deviation_flag") == 1:
        evidence.append(
            f"High user-behaviour deviation: PBML risk {safe_col(row, 'pbml_user_behavior_memory_risk'):.3f}"
        )

    if safe_col(row, "pbml_new_device_for_user") == 1:
        evidence.append("New device for this user")

    if safe_col(row, "pbml_new_beneficiary_for_user") == 1:
        evidence.append("New beneficiary for this user")

    if safe_col(row, "pbml_channel_changed_from_previous") == 1:
        evidence.append("Channel changed from user's previous behaviour")

    if safe_col(row, "txn_aml_graph_risk") >= 0.60:
        evidence.append(
            f"Connected to high-risk AML graph entity: graph risk {safe_col(row, 'txn_aml_graph_risk'):.3f}"
        )

    if safe_col(row, "model_disagreement") > 0.25:
        evidence.append(f"High model disagreement: {safe_col(row, 'model_disagreement'):.3f}")

    if safe_col(row, "conformal_uncertain") == 1:
        evidence.append("Prediction interval crosses decision threshold")

    if safe_col(row, "cross_border_score") > 0:
        evidence.append("Cross-border transaction context")

    if safe_col(row, "spending_spike_flag") == 1:
        evidence.append("Spending spike detected")

    if len(evidence) == 0:
        evidence.append("No major risk evidence; low-risk profile")

    return " | ".join(evidence[:5])

safir_df["safir_evidence"] = safir_df.apply(build_safir_evidence, axis=1)

safir_explanation_cards = safir_df[[
    "fraud_probability",
    "suspicion_cause",
    "safir_action",
    "safir_evidence",
    "Class"
]].copy()

# =========================================================
# SAFIR-XAI REASON LEDGER
# Innovation: explains WHY fraud, WHY not fraud, and WHAT would reduce risk.
# This goes beyond SHAP by combining model risk, PBML behaviour,
# graph AML risk, uncertainty, family/channel context, and intervention logic.
# =========================================================

print("\nBuilding SAFIR-XAI Reason Ledger...")

def xai_safe(row, col, default=0):
    try:
        if col in row.index:
            val = row[col]
            if pd.isna(val):
                return default
            return val
        return default
    except Exception:
        return default


def build_xai_reason_ledger(row):
    fraud_prob = xai_safe(row, "fraud_probability", 0)
    cause = str(xai_safe(row, "suspicion_cause", "UNKNOWN"))
    action = str(xai_safe(row, "safir_action", "UNKNOWN"))

    risk_reasons = []
    protective_reasons = []
    counterfactuals = []

    risk_score = 0.0
    protective_score = 0.0

    # -----------------------------------------------------
    # 1. Model probability evidence
    # -----------------------------------------------------
    if fraud_prob >= 0.85:
        risk_reasons.append(f"Very high fraud probability ({fraud_prob:.2f})")
        risk_score += 3.0
        counterfactuals.append("Fraud probability would need to fall below 0.50")
    elif fraud_prob >= 0.70:
        risk_reasons.append(f"High fraud probability ({fraud_prob:.2f})")
        risk_score += 2.5
        counterfactuals.append("Fraud probability would need to fall below the review threshold")
    elif fraud_prob >= 0.45:
        risk_reasons.append(f"Medium fraud probability ({fraud_prob:.2f})")
        risk_score += 1.5
    elif fraud_prob < 0.20:
        protective_reasons.append(f"Low fraud probability ({fraud_prob:.2f})")
        protective_score += 2.5
    else:
        protective_reasons.append(f"Fraud probability is not high ({fraud_prob:.2f})")
        protective_score += 1.0

    # -----------------------------------------------------
    # 2. User Past Behaviour Memory evidence
    # -----------------------------------------------------
    pbml_risk = xai_safe(row, "pbml_user_behavior_memory_risk", 0)
    pbml_pct = xai_safe(row, "pbml_risk_percentile_train_based", 0)
    pbml_high = xai_safe(row, "pbml_high_deviation_flag", 0)
    pbml_extreme = xai_safe(row, "pbml_extreme_deviation_flag", 0)

    if pbml_extreme == 1:
        risk_reasons.append(
            f"Extreme deviation from user's past behaviour "
            f"(PBML risk={pbml_risk:.2f}, percentile={pbml_pct:.2f})"
        )
        risk_score += 2.5
        counterfactuals.append("Transaction should match the user's normal amount/channel/device pattern")
    elif pbml_high == 1:
        risk_reasons.append(
            f"High deviation from user's normal behaviour "
            f"(PBML risk={pbml_risk:.2f})"
        )
        risk_score += 1.8
    else:
        protective_reasons.append("Transaction is close to the user's normal behaviour profile")
        protective_score += 1.5

    # -----------------------------------------------------
    # 3. Entity novelty evidence
    # -----------------------------------------------------
    if xai_safe(row, "pbml_new_device_for_user", 0) == 1:
        risk_reasons.append("Device is new for this user")
        risk_score += 1.2
        counterfactuals.append("Use a previously trusted device")

    if xai_safe(row, "pbml_new_beneficiary_for_user", 0) == 1:
        risk_reasons.append("Beneficiary is new for this user")
        risk_score += 1.4
        counterfactuals.append("Beneficiary should have prior trusted history")

    if xai_safe(row, "pbml_new_merchant_for_user", 0) == 1:
        risk_reasons.append("Merchant is new for this user")
        risk_score += 0.8

    if xai_safe(row, "pbml_new_device_for_user", 0) == 0:
        protective_reasons.append("Device has prior user history")
        protective_score += 0.7

    if xai_safe(row, "pbml_new_beneficiary_for_user", 0) == 0:
        protective_reasons.append("Beneficiary is not new for this user")
        protective_score += 0.7

    # -----------------------------------------------------
    # 4. Family/channel context evidence
    # -----------------------------------------------------
    family_conf = xai_safe(row, "predicted_family_confidence", 0)
    channel_conf = xai_safe(row, "predicted_channel_confidence", 0)
    family_channel_conflict = xai_safe(row, "predicted_family_channel_conflict", 0)

    if family_channel_conflict == 1:
        risk_reasons.append("Predicted transaction family and channel are inconsistent")
        risk_score += 1.5
        counterfactuals.append("Transaction channel should match expected channel for its transaction family")
    else:
        protective_reasons.append("Transaction family and channel appear consistent")
        protective_score += 1.0

    if family_conf < 0.55 or channel_conf < 0.55:
        risk_reasons.append(
            f"Low context prediction confidence "
            f"(family={family_conf:.2f}, channel={channel_conf:.2f})"
        )
        risk_score += 0.8

    # -----------------------------------------------------
    # 5. AML graph evidence
    # -----------------------------------------------------
    graph_risk = xai_safe(row, "txn_aml_graph_risk", 0)

    if graph_risk >= 0.70:
        risk_reasons.append(f"Connected to critical AML graph-risk infrastructure ({graph_risk:.2f})")
        risk_score += 3.0
        counterfactuals.append("Transaction should not share device/beneficiary/merchant links with high-risk graph nodes")
    elif graph_risk >= 0.50:
        risk_reasons.append(f"Connected to elevated AML graph-risk entities ({graph_risk:.2f})")
        risk_score += 2.0
    else:
        protective_reasons.append("No strong AML graph-risk connection detected")
        protective_score += 1.5

    # -----------------------------------------------------
    # 6. Uncertainty and disagreement evidence
    # -----------------------------------------------------
    model_disagreement = xai_safe(row, "model_disagreement", 0)
    conformal_uncertain = xai_safe(row, "conformal_uncertain", 0)

    if model_disagreement >= 0.25:
        risk_reasons.append(f"Expert models disagree strongly ({model_disagreement:.2f})")
        risk_score += 1.2
        counterfactuals.append("More consistent evidence across models would reduce review need")

    if conformal_uncertain == 1:
        risk_reasons.append("Prediction interval crosses the decision threshold")
        risk_score += 1.0
        counterfactuals.append("More stable probability estimate would reduce uncertainty")
    else:
        protective_reasons.append("Prediction is not conformally uncertain")
        protective_score += 0.8

    # -----------------------------------------------------
    # 7. Transaction context evidence
    # -----------------------------------------------------
    if xai_safe(row, "cross_border_score", 0) > 0:
        risk_reasons.append("Cross-border transaction context")
        risk_score += 0.7

    if xai_safe(row, "spending_spike_flag", 0) == 1:
        risk_reasons.append("Spending spike detected")
        risk_score += 1.0
        counterfactuals.append("Amount should be closer to usual user spending")

    if xai_safe(row, "pbml_channel_changed_from_previous", 0) == 1:
        risk_reasons.append("Channel changed from user's previous behaviour")
        risk_score += 0.8

    # -----------------------------------------------------
    # 8. Final explanation label
    # -----------------------------------------------------
    if action in ["BLOCK", "DELAY + HUMAN REVIEW", "HUMAN REVIEW"]:
        final_decision = "HIGH_RISK_OR_REVIEW"
    elif action in ["OTP / REVIEW", "OTP / CONTEXT CONFIRMATION", "STEP_UP", "SMART WARNING"]:
        final_decision = "MEDIUM_RISK_STEP_UP"
    else:
        final_decision = "LOW_RISK_ALLOW"

    if len(risk_reasons) == 0:
        risk_reasons.append("No major fraud-risk evidence detected")

    if len(protective_reasons) == 0:
        protective_reasons.append("Limited protective evidence available")

    if len(counterfactuals) == 0:
        counterfactuals.append("No major change required; risk evidence is already low")

    # Main reason = strongest first available reason
    main_reason = risk_reasons[0] if risk_score >= protective_score else protective_reasons[0]

    # Explanation confidence
    evidence_gap = abs(risk_score - protective_score)
    if conformal_uncertain == 1 or model_disagreement >= 0.25:
        explanation_confidence = "MEDIUM"
    elif evidence_gap >= 3:
        explanation_confidence = "HIGH"
    else:
        explanation_confidence = "MEDIUM"

    # Simple customer-facing message
    if final_decision == "LOW_RISK_ALLOW":
        customer_message = (
            "Transaction allowed because the risk score is low and no strong fraud evidence was detected."
        )
    elif final_decision == "MEDIUM_RISK_STEP_UP":
        customer_message = (
            "Additional verification is required because the transaction shows unusual or uncertain behaviour."
        )
    else:
        customer_message = (
            "Transaction requires review or blocking because multiple fraud-risk signals were detected."
        )

    # Investigator-facing message
    investigator_message = (
        f"Decision={final_decision}; Cause={cause}; Action={action}; "
        f"Risk evidence: {'; '.join(risk_reasons[:4])}. "
        f"Protective evidence: {'; '.join(protective_reasons[:3])}."
    )

    return pd.Series({
        "xai_final_decision": final_decision,
        "xai_main_reason": main_reason,
        "xai_supporting_reasons": " | ".join(risk_reasons[:6]),
        "xai_protective_reasons": " | ".join(protective_reasons[:5]),
        "xai_counterfactual": " | ".join(counterfactuals[:4]),
        "xai_customer_message": customer_message,
        "xai_investigator_message": investigator_message,
        "xai_reason_score": round(risk_score, 3),
        "xai_protective_score": round(protective_score, 3),
        "xai_explanation_confidence": explanation_confidence
    })


xai_reason_ledger = safir_df.apply(build_xai_reason_ledger, axis=1)

safir_xai_df = pd.concat(
    [
        safir_df.reset_index(drop=True),
        xai_reason_ledger.reset_index(drop=True)
    ],
    axis=1
)

safir_xai_output_cols = [
    "fraud_probability",
    "suspicion_cause",
    "safir_action",
    "predicted_family_label",
    "predicted_channel_label",
    "predicted_family_confidence",
    "predicted_channel_confidence",
    "predicted_family_channel_conflict",
    "xai_final_decision",
    "xai_main_reason",
    "xai_supporting_reasons",
    "xai_protective_reasons",
    "xai_counterfactual",
    "xai_customer_message",
    "xai_investigator_message",
    "xai_reason_score",
    "xai_protective_score",
    "xai_explanation_confidence",
    "Class"
]

safir_xai_cards = safir_xai_df[
    [c for c in safir_xai_output_cols if c in safir_xai_df.columns]
].copy()

safir_xai_cards.to_csv(
    os.path.join(OUTPUT_DIR, "SAFIR_XAI_REASON_LEDGER.csv"),
    index=False
)

print("\n================ SAFIR-XAI REASON LEDGER SAMPLE ================")
print(safir_xai_cards.head(10).to_string(index=False))

print("\nSAFIR-XAI reason ledger saved to:")
print(os.path.join(OUTPUT_DIR, "SAFIR_XAI_REASON_LEDGER.csv"))
# =========================================================
# SAFIR-XAI EXPLANATION SUMMARY
# Summarizes explanation types for poster/report.
# =========================================================

xai_summary = safir_xai_cards.groupby(
    ["xai_final_decision", "suspicion_cause", "safir_action"]
).agg(
    count=("fraud_probability", "count"),
    avg_fraud_probability=("fraud_probability", "mean"),
    avg_reason_score=("xai_reason_score", "mean"),
    avg_protective_score=("xai_protective_score", "mean"),
    fraud_rate=("Class", "mean")
).reset_index()

xai_summary = xai_summary.sort_values(
    ["xai_final_decision", "count"],
    ascending=[True, False]
)

xai_summary.to_csv(
    os.path.join(OUTPUT_DIR, "SAFIR_XAI_EXPLANATION_SUMMARY.csv"),
    index=False
)

print("\n================ SAFIR-XAI EXPLANATION SUMMARY ================")
print(xai_summary.head(20).round(4).to_string(index=False))

# =========================================================
# CURATED SAFIR-XAI EXAMPLES
# Saves clean examples for thesis/poster:
# 1. correctly blocked/escalated fraud
# 2. correctly allowed legitimate
# 3. uncertain/review case
# Avoids accidentally showing a false-positive block as the main success case.
# =========================================================

def pick_example(frame, condition, label):
    subset = frame[condition(frame)].copy()
    if len(subset) == 0:
        return None
    row = subset.sort_values("fraud_probability", ascending=False).head(1).copy()
    row["example_type"] = label
    return row

example_rows = []

ex1 = pick_example(
    safir_xai_cards,
    lambda d: (d["Class"] == 1) & (d["safir_action"].isin(["BLOCK", "DELAY + HUMAN REVIEW", "HUMAN REVIEW"])),
    "Correctly escalated fraud"
)
if ex1 is not None:
    example_rows.append(ex1)

ex2 = pick_example(
    safir_xai_cards,
    lambda d: (d["Class"] == 0) & (d["safir_action"] == "ALLOW") & (d["fraud_probability"] < 0.20),
    "Correctly allowed legitimate"
)
if ex2 is not None:
    example_rows.append(ex2)

ex3 = pick_example(
    safir_xai_cards,
    lambda d: (d["safir_action"].astype(str).str.contains("OTP|REVIEW|HUMAN", case=False, regex=True)),
    "Uncertain or review transaction"
)
if ex3 is not None:
    example_rows.append(ex3)

if len(example_rows) > 0:
    curated_examples_df = pd.concat(example_rows, axis=0)
    curated_examples_df.to_csv(
        os.path.join(OUTPUT_DIR, "SAFIR_XAI_CURATED_EXAMPLES.csv"),
        index=False
    )
    print("\nCurated SAFIR-XAI examples saved to:")
    print(os.path.join(OUTPUT_DIR, "SAFIR_XAI_CURATED_EXAMPLES.csv"))

# Dashboard visuals removed: keeping only research-grade figures and tables.

safir_explanation_cards.to_csv(
    os.path.join(OUTPUT_DIR, "SAFIR_EXPLANATION_CARDS.csv"),
    index=False
)

print("\nSAFIR explanation cards saved.")
print(safir_explanation_cards.head(10).to_string(index=False))

print("\n=== SAFIR SUSPICION-CAUSE SUMMARY ===")
print(safir_df["suspicion_cause"].value_counts())

print("\n=== SAFIR INTERVENTION SUMMARY ===")
print(safir_df["safir_action"].value_counts())

# =========================================================
# RESEARCH-LEVEL MULTI-TASK ATTRIBUTION LAYER
# Task 1: Fraud probability already predicted by Meta-model
# Task 2: Learn suspicion cause from SAFIR pseudo-labels
# Task 3: Learn intervention action from SAFIR pseudo-labels
# =========================================================

print("\nTraining Learned Suspicion-Cause and Intervention Models...")

# Build full-row pseudo labels using same SAFIR logic on train/val/test rows
all_safir_df = df.copy()
all_safir_df = pd.concat([all_safir_df, pbml_features], axis=1)

# Add AML graph risk evidence to the full SAFIR dataframe.
# This makes the pseudo-label explanation model aware of graph-risk context.
def map_graph_risk_to_frame(frame):
    out = pd.DataFrame(index=frame.index)
    out["device_graph_risk"] = frame["pseudo_device_id"].astype(str).map(device_graph_risk_map).fillna(0) if "pseudo_device_id" in frame.columns else 0
    out["merchant_graph_risk"] = frame["pseudo_merchant_id"].astype(str).map(merchant_graph_risk_map).fillna(0) if "pseudo_merchant_id" in frame.columns else 0
    out["beneficiary_graph_risk"] = frame["pseudo_beneficiary_id"].astype(str).map(beneficiary_graph_risk_map).fillna(0) if "pseudo_beneficiary_id" in frame.columns else 0
    out["location_graph_risk"] = frame["pseudo_location_id"].astype(str).map(location_graph_risk_map).fillna(0) if "pseudo_location_id" in frame.columns else 0
    out["txn_aml_graph_risk"] = out[[
        "device_graph_risk",
        "merchant_graph_risk",
        "beneficiary_graph_risk",
        "location_graph_risk"
    ]].max(axis=1)
    return out

all_graph_risk_df = map_graph_risk_to_frame(all_safir_df)
all_safir_df = pd.concat([all_safir_df, all_graph_risk_df], axis=1)

# Add model probabilities where available.
# Default 0 is used for non-sequence-aligned rows.
all_safir_df["fraud_probability"] = 0.0
all_safir_df["xgb_probability"] = 0.0
all_safir_df["catboost_probability"] = 0.0
all_safir_df["temporal_probability"] = 0.0
all_safir_df["fed_probability"] = 0.0
all_safir_df["model_disagreement"] = 0.0
all_safir_df["conformal_uncertain"] = 0

# =========================================================
# FILL FRAUD PROBABILITY
# =========================================================

# Training aligned rows use average expert probability
all_safir_df.loc[train_idx, "fraud_probability"] = (
    train_xgb_aligned +
    train_cat_aligned +
    train_lstm +
    train_fed_aligned
) / 4

# Validation aligned rows use full meta-model validation predictions
all_safir_df.loc[val_idx, "fraud_probability"] = val_pred_full

# Test aligned rows use final meta-model prediction
all_safir_df.loc[test_idx, "fraud_probability"] = test_pred

# =========================================================
# FILL INDIVIDUAL EXPERT PROBABILITIES
# =========================================================

# XGBoost probabilities
all_safir_df.loc[train_idx, "xgb_probability"] = train_xgb_aligned
all_safir_df.loc[val_idx, "xgb_probability"] = val_xgb_aligned
all_safir_df.loc[test_idx, "xgb_probability"] = test_xgb_aligned

# CatBoost probabilities
all_safir_df.loc[train_idx, "catboost_probability"] = train_cat_aligned
all_safir_df.loc[val_idx, "catboost_probability"] = val_cat_aligned
all_safir_df.loc[test_idx, "catboost_probability"] = test_cat_aligned

# Selected temporal model probabilities
# This may be GRU-Attention or TCN depending on best_sequence_model_name.
all_safir_df.loc[train_idx, "temporal_probability"] = train_lstm
all_safir_df.loc[val_idx, "temporal_probability"] = val_lstm
all_safir_df.loc[test_idx, "temporal_probability"] = test_lstm

# Federated model probabilities
all_safir_df.loc[train_idx, "fed_probability"] = train_fed_aligned
all_safir_df.loc[val_idx, "fed_probability"] = val_fed_aligned
all_safir_df.loc[test_idx, "fed_probability"] = test_fed_aligned

# =========================================================
# MODEL DISAGREEMENT
# Measures disagreement between XGBoost, CatBoost, temporal model, and federated model
# =========================================================

all_safir_df.loc[train_idx, "model_disagreement"] = np.std(
    np.vstack([
        train_xgb_aligned,
        train_cat_aligned,
        train_lstm,
        train_fed_aligned
    ]),
    axis=0
)

all_safir_df.loc[val_idx, "model_disagreement"] = np.std(
    np.vstack([
        val_xgb_aligned,
        val_cat_aligned,
        val_lstm,
        val_fed_aligned
    ]),
    axis=0
)

all_safir_df.loc[test_idx, "model_disagreement"] = np.std(
    np.vstack([
        test_xgb_aligned,
        test_cat_aligned,
        test_lstm,
        test_fed_aligned
    ]),
    axis=0
)

# Conformal uncertainty exists only for final test aligned rows
all_safir_df.loc[test_idx, "conformal_uncertain"] = conformal_uncertain

# Generate pseudo-labels from SAFIR rules
all_safir_df["pseudo_suspicion_cause"] = all_safir_df.apply(assign_suspicion_cause, axis=1)
all_safir_df["pseudo_safir_action"] = all_safir_df.apply(
    lambda row: safir_intervention({
        "fraud_probability": row["fraud_probability"],
        "suspicion_cause": row["pseudo_suspicion_cause"]
    }),
    axis=1
)
def to_macro_action(action):
    if action == "ALLOW":
        return "ALLOW"

    if action in [
        "OTP / CONTEXT CONFIRMATION",
        "OTP / REVIEW",
        "SMART WARNING"
    ]:
        return "STEP_UP"

    if action in [
        "HUMAN REVIEW",
        "DELAY + HUMAN REVIEW"
    ]:
        return "REVIEW"

    if action == "BLOCK":
        return "BLOCK"

    return "REVIEW"


# =========================================================
# LOW-FRICTION SAFIR V2 POLICY
# Goal: reduce unnecessary STEP_UP / REVIEW for trusted legitimate anomalies
# without allowing high-confidence fraud.
# =========================================================

def safir_low_friction_policy(row):
    p = row["fraud_probability"]
    cause = row["suspicion_cause"]
    disagreement = safe_col(row, "model_disagreement", 0)

    trusted_context = (
        safe_col(row, "is_known_device") == 1 and
        safe_col(row, "device_trust_score") > 0.85 and
        safe_col(row, "merchant_trust_score") > 0.75 and
        safe_col(row, "new_device_flag") == 0 and
        safe_col(row, "new_beneficiary_flag") == 0
    )

    # Very safe transactions
    if p < 0.20:
        return "ALLOW"

    # Reduce friction for trusted legitimate anomaly cases
    if cause in ["TRUSTED_TRAVEL_ANOMALY", "LIFE_EVENT_ANOMALY", "SHARED_ACCOUNT_USE"]:
        if trusted_context and p < 0.55 and disagreement < 0.20:
            return "ALLOW"
        elif p < 0.75:
            return "STEP_UP"
        else:
            return "REVIEW"

    # APP scam cases should still trigger intervention
    if cause == "APP_SCAM_RISK":
        if p < 0.70:
            return "STEP_UP"
        elif p < 0.90:
            return "REVIEW"
        else:
            return "BLOCK"

    # Uncertain model outputs should avoid hard blocking unless high risk
    if cause in ["CONFORMAL_UNCERTAINTY", "MODEL_UNCERTAINTY"]:
        if p < 0.60:
            return "STEP_UP"
        elif p < 0.85:
            return "REVIEW"
        else:
            return "BLOCK"

    # Fraud-ring infrastructure should stay strict because it is network-level AML evidence
    if cause == "FRAUD_RING_INFRASTRUCTURE":
        if p >= 0.80:
            return "BLOCK"
        return "REVIEW"

    # High-risk cross-border behaviour
    if cause == "HIGH_RISK_CROSS_BORDER":
        if p >= 0.88:
            return "BLOCK"
        elif p >= 0.65:
            return "REVIEW"
        else:
            return "STEP_UP"

    # Malicious fraud
    if cause == "MALICIOUS_FRAUD":
        if p >= 0.85:
            return "BLOCK"
        return "REVIEW"

    # General fallback
    if p < 0.50:
        return "ALLOW"
    elif p < 0.80:
        return "STEP_UP"
    else:
        return "BLOCK"


all_safir_df["pseudo_macro_action"] = all_safir_df["pseudo_safir_action"].apply(to_macro_action)

# Features for learned attribution model
attribution_feature_cols = [
    "fraud_probability",
    "xgb_probability",
    "catboost_probability",
    "temporal_probability",
    "fed_probability",
    "model_disagreement",
    "Amount",
    "txn_velocity",
    "amount_ratio_safe",
    "amount_zscore_safe",
    "time_gap_minutes",
    "spending_spike_flag",
    "is_burst",
    "burst_5",
    "device_trust_score",
    "merchant_trust_score",
    "trust_gap",
    "new_device_flag",
    "new_beneficiary_flag",
    "is_known_device",
    "location_change",
    "travel_speed",
    "is_high_travel",
    "cross_border_score",
    "behavior_channel_conflict",
    "context_risk_score",
    "behavior_risk_score",
    "txn_cluster_distance",
    "cluster_anomaly_flag",
    "family_conf",
    "channel_conf",
    "family_entropy",
    "channel_entropy",
    "conflict",
    "device_graph_risk",
    "merchant_graph_risk",
    "beneficiary_graph_risk",
    "location_graph_risk",
    "txn_aml_graph_risk",
    "pbml_user_behavior_memory_risk",
    "pbml_numeric_surprise_score",
    "pbml_entity_novelty_score",
    "pbml_user_history_count_prior",
    "pbml_user_is_cold_start",
    "pbml_user_is_mature_profile",
    "pbml_new_device_for_user",
    "pbml_new_merchant_for_user",
    "pbml_new_beneficiary_for_user",
    "pbml_new_location_for_user",
    "pbml_family_changed_from_previous",
    "pbml_channel_changed_from_previous",
]

# Add meta features back to aligned rows
for col in ["family_conf", "channel_conf", "family_entropy", "channel_entropy", "conflict"]:
    all_safir_df[col] = 0.0

all_safir_df.loc[train_idx, "family_conf"] = np.max(train_family_prob[train_idx], axis=1)
all_safir_df.loc[val_idx, "family_conf"] = np.max(val_family_prob[val_idx - train_end], axis=1)
all_safir_df.loc[test_idx, "family_conf"] = np.max(test_family_prob[test_idx - val_end], axis=1)

all_safir_df.loc[train_idx, "channel_conf"] = np.max(train_channel_prob[train_idx], axis=1)
all_safir_df.loc[val_idx, "channel_conf"] = np.max(val_channel_prob[val_idx - train_end], axis=1)
all_safir_df.loc[test_idx, "channel_conf"] = np.max(test_channel_prob[test_idx - val_end], axis=1)

all_safir_df.loc[train_idx, "family_entropy"] = -np.sum(
    train_family_prob[train_idx] * np.log(train_family_prob[train_idx] + 1e-6),
    axis=1
)
all_safir_df.loc[val_idx, "family_entropy"] = -np.sum(
    val_family_prob[val_idx - train_end] * np.log(val_family_prob[val_idx - train_end] + 1e-6),
    axis=1
)
all_safir_df.loc[test_idx, "family_entropy"] = -np.sum(
    test_family_prob[test_idx - val_end] * np.log(test_family_prob[test_idx - val_end] + 1e-6),
    axis=1
)

all_safir_df.loc[train_idx, "channel_entropy"] = -np.sum(
    train_channel_prob[train_idx] * np.log(train_channel_prob[train_idx] + 1e-6),
    axis=1
)
all_safir_df.loc[val_idx, "channel_entropy"] = -np.sum(
    val_channel_prob[val_idx - train_end] * np.log(val_channel_prob[val_idx - train_end] + 1e-6),
    axis=1
)
all_safir_df.loc[test_idx, "channel_entropy"] = -np.sum(
    test_channel_prob[test_idx - val_end] * np.log(test_channel_prob[test_idx - val_end] + 1e-6),
    axis=1
)

all_safir_df.loc[train_idx, "conflict"] = train_conflict_score[train_idx]
all_safir_df.loc[val_idx, "conflict"] = val_conflict_score[val_idx - train_end]
all_safir_df.loc[test_idx, "conflict"] = test_conflict_score[test_idx - val_end]

# Keep only available numeric features
attribution_feature_cols = [
    c for c in attribution_feature_cols
    if c in all_safir_df.columns
]

X_attr_train = all_safir_df.loc[train_idx, attribution_feature_cols].fillna(0)
X_attr_val = all_safir_df.loc[val_idx, attribution_feature_cols].fillna(0)
X_attr_test = all_safir_df.loc[test_idx, attribution_feature_cols].fillna(0)

# =========================================================
# ENCODE LEARNABLE SUSPICION-CAUSE LABELS
# Important:
# CONFORMAL_UNCERTAINTY is not a fraud cause.
# It is a model-reliability state, so it is mapped to MODEL_UNCERTAINTY
# for learned cause training, then restored later for final reporting.
# =========================================================

all_safir_df["learnable_suspicion_cause"] = (
    all_safir_df["pseudo_suspicion_cause"]
    .replace({
        "CONFORMAL_UNCERTAINTY": "MODEL_UNCERTAINTY"
    })
)

cause_label_order = [
    "APP_SCAM_RISK",
    "SHARED_ACCOUNT_USE",
    "LIFE_EVENT_ANOMALY",
    "TRUSTED_TRAVEL_ANOMALY",
    "HIGH_RISK_CROSS_BORDER",
    "USER_BEHAVIOUR_DEVIATION",
    "FRAUD_RING_INFRASTRUCTURE",
    "MALICIOUS_FRAUD",
    "MODEL_UNCERTAINTY",
    "NORMAL_LEGITIMATE",
    "SUSPICIOUS_UNCLEAR"
]
le_cause = LabelEncoder()
le_cause.fit(cause_label_order)

y_cause_train = le_cause.transform(
    all_safir_df.loc[train_idx, "learnable_suspicion_cause"]
)

y_cause_val = le_cause.transform(
    all_safir_df.loc[val_idx, "learnable_suspicion_cause"]
)

y_cause_test = le_cause.transform(
    all_safir_df.loc[test_idx, "learnable_suspicion_cause"]
)

cause_weights = compute_sample_weight("balanced", y_cause_train)

cause_model = CatBoostClassifier(
    iterations=500,
    depth=5,
    learning_rate=0.03,
    loss_function="MultiClass",
    eval_metric="TotalF1",
    classes_count=len(le_cause.classes_),
    random_seed=SEED,
    verbose=False,
    l2_leaf_reg=8
)

cause_model.fit(
    X_attr_train,
    y_cause_train,
    sample_weight=cause_weights,
    eval_set=(X_attr_val, y_cause_val),
    use_best_model=True
)

cause_pred_test = cause_model.predict(X_attr_test).astype(int).reshape(-1)
cause_pred_label = le_cause.inverse_transform(cause_pred_test)

# Restore conformal uncertainty as a final decision-state explanation.
# This keeps uncertainty separate from learned business/fraud causes.
cause_pred_label = np.where(
    safir_df["conformal_uncertain"].values == 1,
    "CONFORMAL_UNCERTAINTY",
    cause_pred_label
)
cause_report = classification_report(
    y_cause_test,
    cause_pred_test,
    labels=np.arange(len(le_cause.classes_)),
    target_names=le_cause.classes_,
    zero_division=0,
    output_dict=True
)

cause_report_df = pd.DataFrame(cause_report).transpose()

cause_report_df.to_csv(
    os.path.join(OUTPUT_DIR, "learned_suspicion_cause_report.csv")
)



# =========================================================
# ENCODE MACRO-ACTION LABELS
# Fixed label space prevents unseen-label errors.
# =========================================================

action_label_order = [
    "ALLOW",
    "STEP_UP",
    "REVIEW",
    "BLOCK"
]

le_action = LabelEncoder()
le_action.fit(action_label_order)

y_action_train = le_action.transform(
    all_safir_df.loc[train_idx, "pseudo_macro_action"]
)

y_action_val = le_action.transform(
    all_safir_df.loc[val_idx, "pseudo_macro_action"]
)

y_action_test = le_action.transform(
    all_safir_df.loc[test_idx, "pseudo_macro_action"]
)

action_weights = compute_sample_weight("balanced", y_action_train)

action_model = CatBoostClassifier(
    iterations=500,
    depth=5,
    learning_rate=0.03,
    loss_function="MultiClass",
    eval_metric="TotalF1",
    classes_count=len(le_action.classes_),
    random_seed=SEED,
    verbose=False,
    l2_leaf_reg=8
)

action_model.fit(
    X_attr_train,
    y_action_train,
    sample_weight=action_weights,
    eval_set=(X_attr_val, y_action_val),
    use_best_model=True
)

action_pred_test = action_model.predict(X_attr_test).astype(int).reshape(-1)
action_pred_label = le_action.inverse_transform(action_pred_test)

action_report = classification_report(
    y_action_test,
    action_pred_test,
    labels=np.arange(len(le_action.classes_)),
    target_names=le_action.classes_,
    zero_division=0,
    output_dict=True
)

action_report_df = pd.DataFrame(action_report).transpose()

action_report_df.to_csv(
    os.path.join(OUTPUT_DIR, "learned_intervention_action_report.csv")
)

if VERBOSE:
    print("\n=== LEARNED INTERVENTION-ACTION MODEL RESULTS ===")
    print(action_report_df.round(4))
# Save learned attribution outputs
learned_attribution_df = pd.DataFrame({
    "true_fraud_label": y_test_aligned.values,
    "fraud_probability": test_pred,
    "rule_suspicion_cause": safir_df["suspicion_cause"].values,
    "learned_suspicion_cause": cause_pred_label,
    "rule_action": safir_df["safir_action"].values,
    "learned_action": action_pred_label
})

learned_attribution_df.to_csv(
    os.path.join(OUTPUT_DIR, "learned_safir_attribution_results.csv"),
    index=False
)

print("\nLearned SAFIR attribution results saved.")

safir_df[[
    "fraud_probability",
    "xgb_probability",
    "catboost_probability",
    "temporal_probability",
    "fed_probability",
    "model_disagreement",
    "txn_aml_graph_risk",
    "suspicion_cause",
    "safir_action",
    "safir_evidence",
    "Class"
]].to_csv(
    os.path.join(OUTPUT_DIR, "safir_intervention_results.csv"),
    index=False
)

# =========================================================
# RISK DECISION ENGINE
# =========================================================

# Use learned action for research-level system.
# Keep rule action available for ablation comparison.

risk_actions = action_pred_label
# Optional improved low-friction SAFIR policy for ablation/comparison
low_friction_actions = safir_df.apply(safir_low_friction_policy, axis=1).values

decision_df = pd.DataFrame({
    "fraud_probability": test_pred,
    "true_label": y_test_aligned.values,
    "predicted_label": pred,
    "decision": risk_actions,
    "rule_suspicion_cause": safir_df["suspicion_cause"].values,
    "learned_suspicion_cause": cause_pred_label,
    "rule_action": safir_df["safir_action"].values,
    "learned_action": action_pred_label
})
print("\n=== RISK DECISION ENGINE SUMMARY ===")
print(decision_df["decision"].value_counts())

# =========================================================
# FIGURE 11: ACTION DISTRIBUTION BY TRUE CLASS
# Shows whether fraud and legitimate transactions receive different actions
# =========================================================

action_by_class = (
    decision_df
    .groupby(["true_label", "decision"])
    .size()
    .reset_index(name="count")
)

pivot_action = action_by_class.pivot(
    index="decision",
    columns="true_label",
    values="count"
).fillna(0)

# Rename columns safely
rename_cols = {}
if 0 in pivot_action.columns:
    rename_cols[0] = "Legitimate"
if 1 in pivot_action.columns:
    rename_cols[1] = "Fraud"

pivot_action = pivot_action.rename(columns=rename_cols)

pivot_action.plot(kind="bar", figsize=(10, 6))

plt.xlabel("SAFIR Decision")
plt.ylabel("Number of Transactions")
plt.title("SAFIR Action Distribution by True Class")
plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
finalize_plot("FIGURE_11_action_distribution_by_true_class.png")



# =========================================================
# FALSE POSITIVE ANALYSIS
# =========================================================

analysis_df = df.iloc[test_idx].copy()
analysis_df["fraud_probability"] = test_pred
analysis_df["true_label"] = y_test_aligned.values
analysis_df["predicted_label"] = pred
analysis_df["decision"] = risk_actions

false_positive_df = analysis_df[
    (analysis_df["true_label"] == 0) &
    (analysis_df["predicted_label"] == 1)
]

false_positive_summary = {
    "total_false_positives": len(false_positive_df),
    "false_positive_rate": len(false_positive_df) / max((analysis_df["true_label"] == 0).sum(), 1)
}

pd.DataFrame([false_positive_summary]).to_csv(
    os.path.join(OUTPUT_DIR, "false_positive_summary.csv"),
    index=False
)

if VERBOSE:
    print("\n=== FALSE POSITIVE ANALYSIS ===")
    print(false_positive_summary)
cm = confusion_matrix(y_test_aligned, pred)

final_classification_report = classification_report(
    y_test_aligned,
    pred,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(final_classification_report).transpose().to_csv(
    os.path.join(OUTPUT_DIR, "final_classification_report.csv")
)

if VERBOSE:
    print("\nFINAL CLASSIFICATION REPORT")
    print(pd.DataFrame(final_classification_report).transpose().round(4))
    print("\nConfusion Matrix:\n", cm)
# =========================================================
# SAFIR FALSE-POSITIVE HARM ANALYSIS
# =========================================================

safir_fp = decision_df[
    (decision_df["true_label"] == 0) &
    (decision_df["predicted_label"] == 1)
]

safir_tp = decision_df[
    (decision_df["true_label"] == 1) &
    (decision_df["predicted_label"] == 1)
]

safir_diagnostic_summary = pd.DataFrame({
    "Metric": [
        "False Positive Count",
        "True Positive Count",
        "Most Common FP Cause",
        "Most Common FP Action",
        "Most Common TP Action"
    ],
    "Value": [
        len(safir_fp),
        len(safir_tp),
        safir_fp["learned_suspicion_cause"].value_counts().idxmax() if len(safir_fp) > 0 else "None",
        safir_fp["decision"].value_counts().idxmax() if len(safir_fp) > 0 else "None",
        safir_tp["decision"].value_counts().idxmax() if len(safir_tp) > 0 else "None"
    ]
})

safir_diagnostic_summary.to_csv(
    os.path.join(OUTPUT_DIR, "safir_diagnostic_summary.csv"),
    index=False
)

if VERBOSE:
    print("\n=== SAFIR DIAGNOSTIC SUMMARY ===")
    print(safir_diagnostic_summary.to_string(index=False))
# =========================================================
# SAFIR FRICTION-AWARE COST EVALUATION
# =========================================================

ACTION_COST = {
    "ALLOW": 0.0,
    "STEP_UP": 0.5,
    "REVIEW": 2.5,
    "BLOCK": 5.0,

    # keep old labels for rule-based SAFIR ablation compatibility
    "OTP / CONTEXT CONFIRMATION": 0.3,
    "OTP / REVIEW": 0.5,
    "SMART WARNING": 0.7,
    "DELAY + HUMAN REVIEW": 2.0,
    "HUMAN REVIEW": 3.0
}
decision_df["action_cost"] = decision_df["decision"].map(ACTION_COST).fillna(1.0)
# =========================================================
# SAFIR FRICTION-AWARE HARM EVALUATION
# Required for SAFIR final summary and executive summary
# =========================================================

fraud_loss_cost = (
    (decision_df["true_label"] == 1) &
    (decision_df["decision"].isin([
        "ALLOW",
        "STEP_UP",
        "OTP / CONTEXT CONFIRMATION",
        "OTP / REVIEW",
        "SMART WARNING"
    ]))
).sum() * 10

legitimate_friction_cost = decision_df[
    decision_df["true_label"] == 0
]["action_cost"].sum()

total_safir_harm = fraud_loss_cost + legitimate_friction_cost

safir_harm_summary = pd.DataFrame({
    "Metric": [
        "Fraud Loss Cost",
        "Legitimate User Friction Cost",
        "Total SAFIR Harm",
        "Average Action Cost - Legitimate",
        "Average Action Cost - Fraud"
    ],
    "Value": [
        fraud_loss_cost,
        round(legitimate_friction_cost, 4),
        round(total_safir_harm, 4),
        round(decision_df[decision_df["true_label"] == 0]["action_cost"].mean(), 4),
        round(decision_df[decision_df["true_label"] == 1]["action_cost"].mean(), 4)
    ]
})

safir_harm_summary.to_csv(
    os.path.join(OUTPUT_DIR, "safir_harm_summary.csv"),
    index=False
)

print("\n=== SAFIR FRICTION-AWARE HARM SUMMARY ===")
print(safir_harm_summary.to_string(index=False))

# =========================================================
# SAFIR SCENARIO BENCHMARK
# Tests real-life fintech scenarios
# =========================================================

scenario_df = safir_df.copy()
scenario_df["true_label"] = y_test_aligned.values
scenario_df["predicted_label"] = pred
scenario_df["decision"] = risk_actions

def assign_scenario(row):
    # 1. Legitimate life-event spending
    if (
        safe_col(row, "spending_spike_flag") == 1 and
        safe_col(row, "is_known_device") == 1 and
        safe_col(row, "merchant_trust_score") > 0.55 and
        safe_col(row, "new_beneficiary_flag") == 0
    ):
        return "WEDDING_OR_LIFE_EVENT"

    # 2. APP scam style transfer
    if (
        safe_col(row, "new_beneficiary_flag") == 1 and
        safe_col(row, "Amount") > safe_col(row, "user_avg_amount_dynamic", 1) * 3 and
        str(safe_col(row, "channel_4class", "")).upper() == "DIGITAL_TRANSFER"
    ):
        return "APP_SCAM_STYLE_TRANSFER"

    # 3. High-risk cross-border behaviour
    if (
        safe_col(row, "cross_border_score") > 0 and
        (
            safe_col(row, "new_device_flag") == 1 or
            safe_col(row, "new_beneficiary_flag") == 1 or
            safe_col(row, "device_trust_score") < 0.50
        )
    ):
        return "RISKY_CROSS_BORDER_BEHAVIOUR"

    # 4. New device + new beneficiary
    if (
        safe_col(row, "new_device_flag") == 1 and
        safe_col(row, "new_beneficiary_flag") == 1 and
        safe_col(row, "device_trust_score") < 0.45
    ):
        return "NEW_DEVICE_NEW_BENEFICIARY_RISK"

    # 5. Trusted cross-border family/shared usage
    if (
        safe_col(row, "cross_border_score") > 0 and
        safe_col(row, "is_known_device") == 1 and
        safe_col(row, "device_trust_score") > 0.75 and
        safe_col(row, "new_beneficiary_flag") == 0
    ):
        return "TRUSTED_TRAVEL_OR_SHARED_ACCOUNT"

    return "NORMAL_OR_LOW_RISK"

scenario_df["scenario"] = scenario_df.apply(assign_scenario, axis=1)

scenario_report = scenario_df.groupby("scenario").agg(
    total=("Class", "count"),
    fraud_rate=("true_label", "mean"),
    avg_fraud_probability=("fraud_probability", "mean"),
    block_rate=("decision", lambda x: (x == "BLOCK").mean()),
    step_up_rate=("decision", lambda x: (x == "STEP_UP").mean()),
    review_rate=("decision", lambda x: (x == "REVIEW").mean()),
    allow_rate=("decision", lambda x: (x == "ALLOW").mean()),
    false_positive_count=("predicted_label", lambda x: 0)
).reset_index()

# proper false-positive count per scenario
fp_by_scenario = scenario_df[
    (scenario_df["true_label"] == 0) &
    (scenario_df["predicted_label"] == 1)
].groupby("scenario").size()

scenario_report["false_positive_count"] = scenario_report["scenario"].map(fp_by_scenario).fillna(0).astype(int)

print("\n=== SAFIR REAL-LIFE SCENARIO BENCHMARK ===")
print(scenario_report)

scenario_report.to_csv(
    os.path.join(OUTPUT_DIR, "safir_scenario_benchmark.csv"),
    index=False
)

scenario_fpr = scenario_df.groupby("scenario").apply(
    lambda g: ((g["true_label"] == 0) & (g["predicted_label"] == 1)).sum()
    / max((g["true_label"] == 0).sum(), 1)
).reset_index(name="scenario_false_positive_rate")

print("\n=== SCENARIO FALSE POSITIVE RATE ===")
print(scenario_fpr)

scenario_fpr.to_csv(
    os.path.join(OUTPUT_DIR, "safir_scenario_fpr.csv"),
    index=False
)

# =========================================================
# SCENARIO-LEVEL HARM TABLE
# Shows customer harm and fraud risk by real-life scenario.
# =========================================================

scenario_df["action_cost"] = scenario_df["decision"].map(ACTION_COST).fillna(1.0)

scenario_harm = scenario_df.groupby("scenario").apply(
    lambda g: pd.Series({
        "total": len(g),
        "fraud_rate": g["true_label"].mean(),
        "avg_fraud_probability": g["fraud_probability"].mean(),
        "false_positive_rate": ((g["true_label"] == 0) & (g["predicted_label"] == 1)).sum()
                               / max((g["true_label"] == 0).sum(), 1),
        "false_negative_count": ((g["true_label"] == 1) & (g["predicted_label"] == 0)).sum(),
        "legitimate_friction_cost": g[g["true_label"] == 0]["action_cost"].sum(),
        "avg_action_cost": g["action_cost"].mean(),
        "block_rate": (g["decision"] == "BLOCK").mean(),
        "step_up_rate": (g["decision"] == "STEP_UP").mean(),
        "review_rate": (g["decision"] == "REVIEW").mean(),
        "allow_rate": (g["decision"] == "ALLOW").mean()
    })
).reset_index()

scenario_harm.to_csv(
    os.path.join(OUTPUT_DIR, "SCENARIO_LEVEL_HARM_TABLE.csv"),
    index=False
)

print("\n================ SCENARIO-LEVEL HARM TABLE ================")
print(scenario_harm.round(4).to_string(index=False))
# =========================================================
# DASHBOARD-READY REAL SAFIR SCENARIO EXPORTS
# This converts the real model-based scenario outputs into the
# exact format expected by the Streamlit dashboard.
# Add this AFTER scenario_harm is created and printed.
# =========================================================

print("\nCreating dashboard-ready real SAFIR scenario files...")

# ---------------------------------------------------------
# 1. Export dashboard scenario summary
# ---------------------------------------------------------
# Your existing scenario_harm table uses research-style column names.
# The dashboard needs cleaner presentation-style column names.

dashboard_scenario_analysis = scenario_harm.copy()

dashboard_scenario_analysis = dashboard_scenario_analysis.rename(columns={
    "scenario": "Scenario",
    "total": "Rows",
    "avg_fraud_probability": "Mean Anomaly Score",
    "false_positive_rate": "False Positive Rate",
    "false_negative_count": "Missed Fraud Cases",
    "block_rate": "Hard Block Rate",
    "fraud_rate": "Fraud Exposure Rate",
    "legitimate_friction_cost": "Legit Friction Cost",
    "avg_action_cost": "Avg Cost"
})

# In the dashboard, Step-Up can include both STEP_UP and REVIEW style checks.
# This better matches the idea of OTP / manual review / extra verification.
if "step_up_rate" in scenario_harm.columns and "review_rate" in scenario_harm.columns:
    dashboard_scenario_analysis["Step-Up Rate"] = (
        scenario_harm["step_up_rate"] + scenario_harm["review_rate"]
    )
elif "step_up_rate" in scenario_harm.columns:
    dashboard_scenario_analysis["Step-Up Rate"] = scenario_harm["step_up_rate"]
else:
    dashboard_scenario_analysis["Step-Up Rate"] = 0.0

# Keep only the columns needed by the dashboard
dashboard_scenario_analysis = dashboard_scenario_analysis[[
    "Scenario",
    "Rows",
    "Mean Anomaly Score",
    "False Positive Rate",
    "Missed Fraud Cases",
    "Step-Up Rate",
    "Hard Block Rate",
    "Fraud Exposure Rate",
    "Legit Friction Cost",
    "Avg Cost"
]]

dashboard_scenario_path = os.path.join(
    OUTPUT_DIR,
    "SAFIR_SCENARIO_ANALYSIS.csv"
)

dashboard_scenario_analysis.to_csv(
    dashboard_scenario_path,
    index=False
)

print("Saved dashboard scenario analysis:")
print(dashboard_scenario_path)


# ---------------------------------------------------------
# 2. Export transaction-level prediction table for dashboard
# ---------------------------------------------------------
# This lets the dashboard show real model outputs instead of fallback values.

dashboard_prediction_cols = []

candidate_cols = [
    "scenario",
    "true_label",
    "predicted_label",
    "fraud_probability",
    "decision",
    "Class",
    "Amount",
    "hour",
    "day_index",
    "channel_4class",
    "interaction_family",
    "device_type",
    "payment_instrument",
    "cross_border_flag",
    "cross_border_score",
    "new_device_flag",
    "new_beneficiary_flag",
    "spending_spike_flag",
    "is_burst",
    "burst_5",
    "travel_speed",
    "txn_velocity",
    "time_gap_minutes",
    "pseudo_device_id",
    "pseudo_beneficiary_id",
    "pseudo_merchant_id",
    "pseudo_location_id"
]

for col in candidate_cols:
    if col in scenario_df.columns:
        dashboard_prediction_cols.append(col)

dashboard_predictions = scenario_df[dashboard_prediction_cols].copy()

# Add row id
dashboard_predictions.insert(0, "row_id", np.arange(len(dashboard_predictions)))

# Standardize important dashboard column names
dashboard_predictions = dashboard_predictions.rename(columns={
    "scenario": "Scenario",
    "true_label": "True Label",
    "predicted_label": "Predicted Label",
    "fraud_probability": "Champion Fraud Probability",
    "decision": "SAFIR Action"
})

# Add false positive / false negative flags
if "True Label" in dashboard_predictions.columns and "Predicted Label" in dashboard_predictions.columns:
    dashboard_predictions["False Positive"] = (
        (dashboard_predictions["True Label"] == 0) &
        (dashboard_predictions["Predicted Label"] == 1)
    ).astype(int)

    dashboard_predictions["False Negative"] = (
        (dashboard_predictions["True Label"] == 1) &
        (dashboard_predictions["Predicted Label"] == 0)
    ).astype(int)

prediction_export_path = os.path.join(
    OUTPUT_DIR,
    "SAFIR_MODEL_PREDICTIONS_ALIGNED.csv"
)

dashboard_predictions.to_csv(
    prediction_export_path,
    index=False
)

print("Saved dashboard transaction-level predictions:")
print(prediction_export_path)


# ---------------------------------------------------------
# 3. Export SAFIR-XAI reason ledger for dashboard
# ---------------------------------------------------------
# This creates explanation rows from real predictions and real scenario labels.

def dashboard_reason_from_row(row):
    reasons = []

    prob = row.get("Champion Fraud Probability", row.get("fraud_probability", 0))
    action = str(row.get("SAFIR Action", row.get("decision", "")))

    try:
        prob = float(prob)
    except Exception:
        prob = 0.0

    if prob >= 0.80:
        reasons.append("Very high champion fraud probability")
    elif prob >= 0.50:
        reasons.append("Moderate-to-high fraud probability")

    if row.get("Amount", 0) >= 1000:
        reasons.append("High transaction amount")

    if row.get("new_device_flag", 0) == 1:
        reasons.append("New or unrecognised device")

    if row.get("new_beneficiary_flag", 0) == 1:
        reasons.append("New beneficiary")

    if row.get("cross_border_flag", 0) == 1:
        reasons.append("Cross-border transaction signal")

    if row.get("cross_border_score", 0) >= 50:
        reasons.append("High cross-border risk score")

    if row.get("spending_spike_flag", 0) == 1:
        reasons.append("Spending spike compared with normal behaviour")

    burst_value = row.get("is_burst", row.get("burst_5", 0))
    if burst_value == 1:
        reasons.append("Burst transaction behaviour")

    if row.get("txn_velocity", 0) >= 5:
        reasons.append("High transaction velocity")

    if row.get("travel_speed", 0) >= 400:
        reasons.append("Unusual travel-speed or location shift")

    if len(reasons) == 0:
        reasons.append("No strong single trigger; classified using combined SAFIR evidence")

    return "; ".join(reasons)


def dashboard_customer_message(action):
    action = str(action).upper()

    if action == "ALLOW":
        return "Transaction approved. No extra action required."

    if action == "STEP_UP":
        return "Please complete an additional verification step."

    if action == "REVIEW":
        return "This transaction requires additional review before completion."

    if action == "BLOCK":
        return "This transaction has been paused for fraud protection."

    return "Transaction requires risk-based verification."


xai_ledger = dashboard_predictions.copy()

xai_ledger["Suspicion Reason"] = xai_ledger.apply(
    dashboard_reason_from_row,
    axis=1
)

xai_ledger["Customer Message"] = xai_ledger["SAFIR Action"].apply(
    dashboard_customer_message
)

# Keep dashboard-friendly columns
xai_keep_cols = [
    "row_id",
    "Scenario",
    "True Label",
    "Predicted Label",
    "Champion Fraud Probability",
    "SAFIR Action",
    "Suspicion Reason",
    "Customer Message",
    "Amount",
    "channel_4class",
    "interaction_family"
]

xai_keep_cols = [c for c in xai_keep_cols if c in xai_ledger.columns]

xai_ledger = xai_ledger[xai_keep_cols]

xai_ledger_path = os.path.join(
    OUTPUT_DIR,
    "SAFIR_XAI_REASON_LEDGER.csv"
)

xai_ledger.to_csv(
    xai_ledger_path,
    index=False
)

print("Saved dashboard SAFIR-XAI reason ledger:")
print(xai_ledger_path)

print("Dashboard-ready real SAFIR scenario export complete.")
# =========================================================
# FIGURE 9: SCENARIO FALSE POSITIVE RATE
# Shows robustness in real-world legitimate anomaly cases
# =========================================================

plt.figure(figsize=(11, 6))

plt.bar(
    scenario_fpr["scenario"],
    scenario_fpr["scenario_false_positive_rate"]
)

plt.xticks(rotation=30, ha="right")
plt.ylabel("False Positive Rate")
plt.title("Scenario-Level False Positive Rate")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
finalize_plot("FIGURE_9_scenario_false_positive_rate.png")


# =========================================================
# COST-SENSITIVE EVALUATION
# =========================================================

tn, fp, fn, tp = cm.ravel()

FP_COST = 1       # customer friction / manual review
FN_COST = 10      # missed fraud cost
OTP_COST = 0.2    # step-up verification friction

total_cost = (fp * FP_COST) + (fn * FN_COST)

cost_sensitive_summary = pd.DataFrame({
    "Metric": [
        "True Positives",
        "True Negatives",
        "False Positives",
        "False Negatives",
        "False Positive Cost",
        "False Negative Cost",
        "Total Cost"
    ],
    "Value": [
        tp,
        tn,
        fp,
        fn,
        fp * FP_COST,
        fn * FN_COST,
        total_cost
    ]
})

cost_sensitive_summary.to_csv(
    os.path.join(OUTPUT_DIR, "cost_sensitive_summary.csv"),
    index=False
)

if VERBOSE:
    print("\n=== COST-SENSITIVE EVALUATION ===")
    print(cost_sensitive_summary.to_string(index=False))
# =========================================================
# COUNTERFACTUAL / AUGMENTED FRAUD STRESS TESTING
# =========================================================

log("\nRunning counterfactual fraud stress testing...", force=True)

stress_X = X_test.copy()

if "Amount" in stress_X.columns:
    stress_X["Amount"] = stress_X["Amount"] * 3

if "txn_velocity" in stress_X.columns:
    stress_X["txn_velocity"] = stress_X["txn_velocity"] * 2

if "device_trust_score" in stress_X.columns:
    stress_X["device_trust_score"] = stress_X["device_trust_score"] * 0.5

stress_X_s = scaler.transform(stress_X)

stress_xgb_prob = xgb.predict_proba(stress_X_s)[:, 1]

stress_results = pd.DataFrame({
    "original_xgb_probability": test_xgb,
    "augmented_stress_probability": stress_xgb_prob,
    "risk_increase": stress_xgb_prob - test_xgb
})

stress_summary = stress_results.describe()
stress_summary.to_csv(
    os.path.join(OUTPUT_DIR, "counterfactual_stress_summary.csv")
)

if VERBOSE:
    print(stress_summary)

stress_results.to_csv(
    os.path.join(OUTPUT_DIR, "counterfactual_stress_test_results.csv"),
    index=False
)

# =========================================================
# LEGITIMATE ANOMALY COUNTERFACTUAL TEST
# Tests if the model over-penalizes trusted unusual behaviour
# =========================================================

legit_cf = X_test.copy()

# Simulate large but trusted legitimate event
if "Amount" in legit_cf.columns:
    legit_cf["Amount"] = legit_cf["Amount"] * 3

if "is_known_device" in legit_cf.columns:
    legit_cf["is_known_device"] = 1

if "device_trust_score" in legit_cf.columns:
    legit_cf["device_trust_score"] = np.maximum(legit_cf["device_trust_score"], 0.85)

if "merchant_trust_score" in legit_cf.columns:
    legit_cf["merchant_trust_score"] = np.maximum(legit_cf["merchant_trust_score"], 0.75)

if "new_beneficiary_flag" in legit_cf.columns:
    legit_cf["new_beneficiary_flag"] = 0

legit_cf_s = scaler.transform(legit_cf)
legit_cf_xgb_prob = xgb.predict_proba(legit_cf_s)[:, 1]

legit_cf_df = pd.DataFrame({
    "original_xgb_probability": test_xgb,
    "trusted_large_event_probability": legit_cf_xgb_prob,
    "probability_change": legit_cf_xgb_prob - test_xgb
})

legit_cf_summary = legit_cf_df.describe()
legit_cf_summary.to_csv(
    os.path.join(OUTPUT_DIR, "legitimate_anomaly_counterfactual_summary.csv")
)

if VERBOSE:
    print("\n=== LEGITIMATE ANOMALY COUNTERFACTUAL TEST ===")
    print(legit_cf_summary)

legit_cf_df.to_csv(
    os.path.join(OUTPUT_DIR, "legitimate_anomaly_counterfactual.csv"),
    index=False
)

# =========================================================
# FIGURE 12: COUNTERFACTUAL RISK SHIFT
# Compares fraud-stress risk increase vs trusted legitimate anomaly shift
# =========================================================

plt.figure(figsize=(10, 6))

plt.hist(
    stress_results["risk_increase"],
    bins=30,
    alpha=0.6,
    label="Fraud Stress Risk Increase"
)

plt.hist(
    legit_cf_df["probability_change"],
    bins=30,
    alpha=0.6,
    label="Trusted Legitimate Anomaly Risk Change"
)

plt.xlabel("Change in XGBoost Fraud Probability")
plt.ylabel("Number of Transactions")
plt.title("Counterfactual Risk Sensitivity")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
finalize_plot("FIGURE_12_counterfactual_risk_shift.png")
# =========================================================
# ABLATION STUDY
# =========================================================

ablation_results = []

def add_ablation_result(name, y_true, y_prob, threshold):
    y_pred_temp = (y_prob >= threshold).astype(int)

    ablation_results.append({
        "Model Variant": name,
        "Accuracy": accuracy_score(y_true, y_pred_temp),
        "Precision": precision_score(y_true, y_pred_temp, zero_division=0),
        "Recall": recall_score(y_true, y_pred_temp, zero_division=0),
        "F1-score": f1_score(y_true, y_pred_temp, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob)
    })

add_ablation_result("XGBoost Only", y_test_aligned, test_xgb_aligned, 0.5)
add_ablation_result("CatBoost Only", y_test_aligned, test_cat_aligned, 0.5)
add_ablation_result(
    f"{best_sequence_model_name} Only",
    y_test_aligned,
    test_lstm,
    0.5
)
add_ablation_result("Federated Only", y_test_aligned, test_fed_aligned, 0.5)


add_ablation_result(
    f"Average Fusion: XGB + CatBoost + {best_sequence_model_name} + Fed",
    y_test_aligned,
    (test_xgb_aligned + test_cat_aligned + test_lstm + test_fed_aligned) / 4,
    0.5
)
# Fusion without GRU: checks whether temporal expert helps or hurts
fusion_without_gru = (test_xgb_aligned + test_cat_aligned + test_fed_aligned) / 3

add_ablation_result(
    f"Average Fusion Without {best_sequence_model_name}",
    y_test_aligned,
    fusion_without_gru,
    0.5
)

# Fusion without CatBoost: checks whether high-recall tabular expert is essential
fusion_without_cat = (test_xgb_aligned + test_lstm + test_fed_aligned) / 3

add_ablation_result(
    "Average Fusion Without CatBoost",
    y_test_aligned,
    fusion_without_cat,
    0.5
)

add_ablation_result("Full Meta-Model Balanced", y_test_aligned, test_pred, balanced_th)

ablation_df = pd.DataFrame(ablation_results)

if VERBOSE:
    print("\n=== ABLATION STUDY RESULTS ===")
    print(ablation_df.round(4))

ablation_df.to_csv(
    os.path.join(OUTPUT_DIR, "ablation_study_results.csv"),
    index=False
)
# =========================================================
# EXPLAINABLE FRAUD PATHS
# Saved as CSV for dissertation. Printed only when VERBOSE=True.
# =========================================================

fraud_path_rows = []

if VERBOSE:
    print("\nGenerating Explainable Fraud Paths...")

explain_df = analysis_df.copy()

important_cases = pd.concat([
    explain_df[(explain_df["true_label"] == 1) & (explain_df["predicted_label"] == 1)].head(3),
    explain_df[(explain_df["true_label"] == 0) & (explain_df["predicted_label"] == 1)].head(3),
    explain_df[(explain_df["true_label"] == 1) & (explain_df["predicted_label"] == 0)].head(2),
    explain_df[explain_df["decision"] == "STEP_UP"].head(2)
])

sample_ids = important_cases.index.values
if not (SHAP_AVAILABLE and "explainer" in globals() and explainer is not None):
    print("\nExplainable fraud paths skipped because SHAP is unavailable.")
    sample_ids = []

for i, idx in enumerate(sample_ids):

    row_scaled = scaler.transform(X_df.iloc[idx:idx+1])
    shap_vals = explainer(row_scaled)
    shap_values_single = shap_vals.values[0]

    feature_names = X_df.columns
    top_idx = np.argsort(np.abs(shap_values_single))[-3:][::-1]

    # Behaviour family + channel
    if idx < train_end:
        local_idx = idx
        fam_arr = train_family_prob
        ch_arr = train_channel_prob
    elif idx < val_end:
        local_idx = idx - train_end
        fam_arr = val_family_prob
        ch_arr = val_channel_prob
    else:
        local_idx = idx - val_end
        fam_arr = test_family_prob
        ch_arr = test_channel_prob

    fam_pred = le_family.inverse_transform(
        [fam_arr.argmax(axis=1)[local_idx]]
    )[0]

    ch_pred = le_channel.inverse_transform(
        [ch_arr.argmax(axis=1)[local_idx]]
    )[0]

    expected_channels = valid_family_channel_pairs.get(fam_pred, [])
    conflict_flag = int(ch_pred not in expected_channels)

    # Temporal shift
    if idx in train_idx:
        pos = np.where(train_idx == idx)[0][0]
        shift = abs(train_xgb_aligned[pos] - train_lstm[pos])
    elif idx in val_idx:
        pos = np.where(val_idx == idx)[0][0]
        shift = abs(val_xgb_aligned[pos] - val_lstm[pos])
    elif idx in test_idx:
        pos = np.where(test_idx == idx)[0][0]
        shift = abs(test_xgb_aligned[pos] - test_lstm[pos])
    else:
        pos = None
        shift = 0

    if idx in test_idx:
        test_pos = np.where(test_idx == idx)[0][0]
        prob = test_pred[test_pos]
        rule_cause = safir_df.iloc[test_pos]["suspicion_cause"]
        learned_cause = cause_pred_label[test_pos]
        rule_action = safir_df.iloc[test_pos]["safir_action"]
        learned_action = action_pred_label[test_pos]
    else:
        test_pos = None
        prob = 0
        rule_cause = "NA"
        learned_cause = "NA"
        rule_action = "NA"
        learned_action = "NA"

    explanation = []

    for j in top_idx:
        direction = "increases risk" if shap_values_single[j] > 0 else "reduces risk"
        explanation.append(f"{feature_names[j]} ({direction})")

    if conflict_flag:
        explanation.append("behavior-channel mismatch")

    if shift > 0.2:
        explanation.append("temporal anomaly")

    fraud_path_rows.append({
        "transaction_index": idx,
        "fraud_probability": round(prob, 4),
        "behavior_pattern": fam_pred,
        "channel_used": ch_pred,
        "behavior_channel_conflict": conflict_flag,
        "behavior_shift_score": round(shift, 4),
        "rule_suspicion_cause": rule_cause,
        "learned_suspicion_cause": learned_cause,
        "rule_action": rule_action,
        "learned_action": learned_action,
        "top_feature_1": feature_names[top_idx[0]],
        "top_feature_2": feature_names[top_idx[1]],
        "top_feature_3": feature_names[top_idx[2]],
        "path_summary": " → ".join(explanation)
    })

    if VERBOSE:
        print(f"\n--- Transaction {i+1} | Index {idx} ---")
        print("Fraud Probability:", round(prob, 4))
        print("Behaviour Pattern:", fam_pred)
        print("Channel Used:", ch_pred)
        print("Conflict:", conflict_flag)
        print("Behaviour Shift:", round(shift, 4))
        print("Rule Cause:", rule_cause)
        print("Learned Cause:", learned_cause)
        print("Rule Action:", rule_action)
        print("Learned Action:", learned_action)
        print("Path:", " → ".join(explanation))

fraud_path_df = pd.DataFrame(fraud_path_rows)

fraud_path_df.to_csv(
    os.path.join(OUTPUT_DIR, "EXPLAINABLE_FRAUD_PATHS.csv"),
    index=False
)

# =========================================================
# DRIFT ANALYSIS: FRAUD BEHAVIOUR CHANGE OVER TIME
# =========================================================

drift_df = df.copy()

if "day_index" in drift_df.columns:

    drift_summary = drift_df.groupby("day_index").agg(
        total_transactions=("Class", "count"),
        fraud_count=("Class", "sum"),
        fraud_rate=("Class", "mean"),
        avg_amount=("Amount", "mean"),
        avg_velocity=("txn_velocity", "mean")
    ).reset_index()

    if VERBOSE:
        print("\n=== DRIFT ANALYSIS: FRAUD RATE OVER TIME ===")
        print(drift_summary.head())

    drift_path = os.path.join(OUTPUT_DIR, "drift_analysis_results.csv")
    drift_summary.to_csv(drift_path, index=False)

    # =========================================================
    # POPULATION STABILITY INDEX - NUMERIC DRIFT QUANTIFICATION
    # =========================================================

    def calculate_psi(expected, actual, buckets=10):
        expected = pd.Series(expected).replace([np.inf, -np.inf], np.nan).dropna()
        actual = pd.Series(actual).replace([np.inf, -np.inf], np.nan).dropna()

        quantiles = np.quantile(expected, np.linspace(0, 1, buckets + 1))
        quantiles = np.unique(quantiles)

        if len(quantiles) <= 2:
            return 0

        expected_counts = pd.cut(
            expected,
            bins=quantiles,
            include_lowest=True
        ).value_counts(normalize=True)

        actual_counts = pd.cut(
            actual,
            bins=quantiles,
            include_lowest=True
        ).value_counts(normalize=True)

        expected_counts = expected_counts.replace(0, 1e-6)
        actual_counts = actual_counts.replace(0, 1e-6)

        return np.sum(
            (actual_counts - expected_counts) *
            np.log(actual_counts / expected_counts)
        )

    psi_results = []

    drift_features = [
        "Amount",
        "txn_velocity",
        "amount_ratio_safe",
        "device_trust_score",
        "merchant_trust_score",
        "cross_border_score"
    ]

    for col in drift_features:
        if col in df.columns:
            psi = calculate_psi(
                df.iloc[:train_end][col],
                df.iloc[val_end:][col]
            )

            psi_results.append({
                "feature": col,
                "psi_train_vs_test": psi,
                "drift_level": (
                    "high" if psi > 0.25 else
                    "moderate" if psi > 0.10 else
                    "low"
                )
            })

    psi_df = pd.DataFrame(psi_results)

    if VERBOSE:
        print("\n=== PSI DRIFT RESULTS ===")
        print(psi_df)

    psi_df.to_csv(
        os.path.join(OUTPUT_DIR, "psi_drift_results.csv"),
        index=False
    )

    plt.figure(figsize=(10, 5))
    plt.plot(drift_summary["day_index"], drift_summary["fraud_rate"], marker="o")
    plt.title("Fraud Rate Drift Over Time")
    plt.xlabel("Day Index")
    plt.ylabel("Fraud Rate")
    plt.grid(True)
    plt.tight_layout()
    finalize_plot("09_fraud_rate_drift.png")

    plt.figure(figsize=(10, 5))
    plt.plot(drift_summary["day_index"], drift_summary["avg_amount"], marker="o")
    plt.title("Average Transaction Amount Drift Over Time")
    plt.xlabel("Day Index")
    plt.ylabel("Average Amount")
    plt.grid(True)
    plt.tight_layout()
    finalize_plot("10_amount_drift.png")

    if "txn_velocity" in drift_df.columns:
        plt.figure(figsize=(10, 5))
        plt.plot(drift_summary["day_index"], drift_summary["avg_velocity"], marker="o")
        plt.title("Transaction Velocity Drift Over Time")
        plt.xlabel("Day Index")
        plt.ylabel("Average Transaction Velocity")
        plt.grid(True)
        plt.tight_layout()
        finalize_plot("11_velocity_drift.png")

    log(f"Drift analysis saved to: {drift_path}", force=True)

else:
    print("\nDrift analysis skipped because day_index column is missing.")

comparison_df = pd.DataFrame(stage_results)

print("\n\n================ FINAL STAGE-WISE COMPARISON TABLE ================")
print(comparison_df.round(4))

comparison_path = os.path.join(OUTPUT_DIR, "stage_wise_comparison_results.csv")
comparison_df.to_csv(comparison_path, index=False)

print(f"\nStage-wise comparison table saved to: {comparison_path}")

# =========================================================
# RESEARCH-PAPER STYLE GRAPHS - REAL OUTPUT VALUES
# =========================================================

# =========================================================
# CLEAN FINAL DISSERTATION FIGURES ONLY
# =========================================================

print("\nGenerating clean dissertation figures...")

os.makedirs(GRAPH_DIR, exist_ok=True)

comparison_df = pd.DataFrame(stage_results)

metric_df = comparison_df[
    comparison_df["Stage"].isin([
        "Federated Fraud Model",
        "XGBoost Fraud Model",
        selected_temporal_stage,
        "CatBoost Fraud Model",
        "Meta-Model Balanced Precision Mode",
        "Meta-Model Harm-Minimized Threshold"
    ])
].copy()

metric_df["Stage"] = metric_df["Stage"].replace({
    "Federated Fraud Model": "Federated",
    "XGBoost Fraud Model": "XGBoost",
    selected_temporal_stage: best_sequence_model_name,
    "CatBoost Fraud Model": "CatBoost",
    "Meta-Model Balanced Precision Mode": "Meta-Balanced",
    "Meta-Model Harm-Minimized Threshold": "Meta-Harm"
})


# -----------------------------
# FIGURE 1: Performance dashboard
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

models = metric_df["Stage"].tolist()
x = np.arange(len(models))
width = 0.25

axes[0].bar(x - width, metric_df["Precision"], width, label="Precision")
axes[0].bar(x, metric_df["Recall"], width, label="Recall")
axes[0].bar(x + width, metric_df["F1-score"], width, label="F1-score")
axes[0].set_xticks(x)
axes[0].set_xticklabels(models)
axes[0].set_ylim(0, 1.05)
axes[0].set_title("Fraud Detection Metrics")
axes[0].set_ylabel("Score")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

axes[1].bar(x - width / 2, metric_df["ROC-AUC"], width, label="ROC-AUC")
axes[1].bar(x + width / 2, metric_df["PR-AUC"], width, label="PR-AUC")
axes[1].set_xticks(x)
axes[1].set_xticklabels(models)
axes[1].set_ylim(0, 1.05)
axes[1].set_title("AUC Metrics")
axes[1].set_ylabel("Score")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)

plt.suptitle("Final Model Performance Dashboard", fontsize=16)
plt.tight_layout()

finalize_plot("FIGURE_1_performance_dashboard.png")

# -----------------------------
# FIGURE 2: Final confusion matrix
# -----------------------------
cm_final = confusion_matrix(y_test_aligned, pred)

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm_final, cmap="Blues")

ax.set_title("Final Champion Confusion Matrix", pad=14, fontweight="bold")
ax.set_xlabel("Predicted Class", fontweight="bold")
ax.set_ylabel("True Class", fontweight="bold")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Legitimate", "Fraud"])
ax.set_yticklabels(["Legitimate", "Fraud"])

# Add numbers and meaning
labels = [["TN", "FP"], ["FN", "TP"]]

for i in range(cm_final.shape[0]):
    for j in range(cm_final.shape[1]):
        ax.text(
            j,
            i,
            f"{labels[i][j]}\n{cm_final[i, j]:,}",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="white" if cm_final[i, j] > cm_final.max() / 2 else "black"
        )

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Transaction Count", fontweight="bold")

plt.figtext(
    0.5,
    -0.02,
    "TN = correctly allowed legitimate, FP = legitimate flagged, FN = missed fraud, TP = detected fraud",
    ha="center",
    fontsize=9
)

finalize_plot("FIGURE_2_final_confusion_matrix.png")

# -----------------------------
# FIGURE 3: Ablation + decisions
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(17, 6))

x = np.arange(len(ablation_df))
width = 0.25

axes[0].bar(x - width, ablation_df["Precision"], width, label="Precision")
axes[0].bar(x, ablation_df["Recall"], width, label="Recall")
axes[0].bar(x + width, ablation_df["F1-score"], width, label="F1-score")
axes[0].set_xticks(x)
axes[0].set_xticklabels(ablation_df["Model Variant"], rotation=25, ha="right")
axes[0].set_ylim(0, 1.05)
axes[0].set_title("Ablation Study")
axes[0].set_ylabel("Score")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

decision_counts = decision_df["decision"].value_counts()
axes[1].bar(decision_counts.index, decision_counts.values)
axes[1].set_title("Risk Decision Distribution")
axes[1].set_xlabel("Decision Type")
axes[1].set_ylabel("Number of Transactions")
axes[1].grid(axis="y", alpha=0.3)

plt.suptitle("Model Contribution and Operational Risk Decisions", fontsize=16)
plt.tight_layout()
finalize_plot("FIGURE_3_ablation_and_risk_decisions.png")
# =========================================================
# SAFIR ABLATION: DOES SAFIR REDUCE HARM?
# =========================================================

safir_ablation = []

def summarize_policy(name, decisions):
    temp = decision_df.copy()
    temp["policy_decision"] = decisions
    temp["policy_cost"] = temp["policy_decision"].map(ACTION_COST).fillna(1.0)

    fraud_loss = (
        (temp["true_label"] == 1) &
        (temp["policy_decision"].isin([
            "ALLOW",
            "STEP_UP",
            "OTP / CONTEXT CONFIRMATION",
            "OTP / REVIEW",
            "SMART WARNING"
        ]))
    ).sum() * 10

    user_friction = temp[temp["true_label"] == 0]["policy_cost"].sum()

    safir_ablation.append({
        "Policy": name,
        "Fraud Loss Cost": fraud_loss,
        "Legitimate Friction Cost": user_friction,
        "Total Harm": fraud_loss + user_friction,
        "Block Rate": (temp["policy_decision"] == "BLOCK").mean(),
        "Step-Up Rate": temp["policy_decision"].isin([
            "STEP_UP",
            "OTP / CONTEXT CONFIRMATION",
            "OTP / REVIEW",
            "SMART WARNING"
        ]).mean(),
        "Review Rate": temp["policy_decision"].isin([
            "REVIEW",
            "DELAY + HUMAN REVIEW",
            "HUMAN REVIEW"
        ]).mean()
    })


# ---------------------------------------------------------
# Baseline 1: hard fraud threshold policy
# ---------------------------------------------------------
baseline_decisions = np.where(test_pred >= balanced_th, "BLOCK", "ALLOW")
summarize_policy("Hard Fraud Threshold", baseline_decisions)


# ---------------------------------------------------------
# Baseline 2: simple ALLOW / OTP / BLOCK triage policy
# ---------------------------------------------------------
simple_decisions = []

for p in test_pred:
    if p < 0.20:
        simple_decisions.append("ALLOW")
    elif p < 0.70:
        simple_decisions.append("OTP / REVIEW")
    else:
        simple_decisions.append("BLOCK")

summarize_policy("Simple Risk Triage", simple_decisions)


# ---------------------------------------------------------
# Rule-based SAFIR macro policy
# ---------------------------------------------------------
rule_macro_actions = pd.Series(
    safir_df["safir_action"].values
).apply(to_macro_action).values

summarize_policy("Rule-Based SAFIR Macro Policy", rule_macro_actions)


# ---------------------------------------------------------
# Learned SAFIR macro policy
# ---------------------------------------------------------
summarize_policy("Learned SAFIR Macro Policy", action_pred_label)


# ---------------------------------------------------------
# Low-Friction SAFIR V2 policy, only if available
# ---------------------------------------------------------
if "low_friction_actions" in globals():
    if len(low_friction_actions) == len(decision_df):
        summarize_policy("Low-Friction SAFIR V2 Policy", low_friction_actions)
    else:
        print("\nWarning: low_friction_actions length mismatch. Skipping Low-Friction SAFIR V2.")
else:
    print("\nWarning: low_friction_actions not found. Skipping Low-Friction SAFIR V2.")


safir_ablation_df = pd.DataFrame(safir_ablation)

best_safir_policy = safir_ablation_df.sort_values(
    "Total Harm",
    ascending=True
).iloc[0]

print("\n=== BEST SAFIR POLICY BY TOTAL HARM ===")
print(best_safir_policy.to_string())

print("\n=== SAFIR POLICY ABLATION ===")
print(safir_ablation_df.round(4).to_string(index=False))

safir_ablation_df.to_csv(
    os.path.join(OUTPUT_DIR, "safir_policy_ablation.csv"),
    index=False
)

# =========================================================
# SAFIR COST SENSITIVITY ANALYSIS
# Tests whether the best policy changes under different fraud-loss costs.
# =========================================================

print("\nRunning SAFIR cost sensitivity analysis...")

policy_decision_map = {
    "Hard Fraud Threshold": np.where(test_pred >= balanced_th, "BLOCK", "ALLOW"),
    "Simple Risk Triage": simple_decisions,
    "Rule-Based SAFIR Macro Policy": rule_macro_actions,
    "Learned SAFIR Macro Policy": action_pred_label
}

if "low_friction_actions" in globals() and len(low_friction_actions) == len(decision_df):
    policy_decision_map["Low-Friction SAFIR V2 Policy"] = low_friction_actions

cost_sensitivity_rows = []

for fn_cost in [5, 10, 20, 30, 50, 100]:

    for policy_name, decisions in policy_decision_map.items():
        temp = decision_df.copy()
        temp["policy_decision"] = decisions
        temp["policy_cost"] = temp["policy_decision"].map(ACTION_COST).fillna(1.0)

        fraud_loss = (
            (temp["true_label"] == 1) &
            (temp["policy_decision"].isin([
                "ALLOW",
                "STEP_UP",
                "OTP / CONTEXT CONFIRMATION",
                "OTP / REVIEW",
                "SMART WARNING"
            ]))
        ).sum() * fn_cost

        legitimate_friction = temp[temp["true_label"] == 0]["policy_cost"].sum()

        cost_sensitivity_rows.append({
            "FN Cost": fn_cost,
            "Policy": policy_name,
            "Fraud Loss Cost": fraud_loss,
            "Legitimate Friction Cost": legitimate_friction,
            "Total Harm": fraud_loss + legitimate_friction
        })

safir_cost_sensitivity_df = pd.DataFrame(cost_sensitivity_rows)

best_policy_by_cost = (
    safir_cost_sensitivity_df
    .sort_values(["FN Cost", "Total Harm"])
    .groupby("FN Cost")
    .head(1)
    .reset_index(drop=True)
)

print("\n================ SAFIR COST SENSITIVITY ================")
print(best_policy_by_cost.round(4).to_string(index=False))

safir_cost_sensitivity_df.to_csv(
    os.path.join(OUTPUT_DIR, "SAFIR_COST_SENSITIVITY_FULL.csv"),
    index=False
)

best_policy_by_cost.to_csv(
    os.path.join(OUTPUT_DIR, "SAFIR_COST_SENSITIVITY_BEST_POLICY.csv"),
    index=False
)

# =========================================================
# FIGURE 8: SAFIR POLICY HARM COMPARISON
# Shows fraud-loss cost and legitimate-user friction separately
# =========================================================

plt.figure(figsize=(12, 6))

x = np.arange(len(safir_ablation_df))

plt.bar(
    x,
    safir_ablation_df["Fraud Loss Cost"],
    label="Fraud Loss Cost"
)

plt.bar(
    x,
    safir_ablation_df["Legitimate Friction Cost"],
    bottom=safir_ablation_df["Fraud Loss Cost"],
    label="Legitimate Friction Cost"
)

plt.xticks(
    x,
    safir_ablation_df["Policy"],
    rotation=25,
    ha="right"
)

plt.ylabel("Total Harm Cost")
plt.title("SAFIR Policy Harm Decomposition")
plt.legend(frameon=True)
plt.grid(axis="y", alpha=0.25)

for i, total in enumerate(safir_ablation_df["Total Harm"]):
    plt.text(
        i,
        total + max(safir_ablation_df["Total Harm"]) * 0.02,
        f"{total:.1f}",
        ha="center",
        fontsize=9
    )

finalize_plot("FIGURE_8_safir_policy_harm.png")


# =========================================================
# SAFIR FINAL SUMMARY TABLE
# =========================================================

safir_summary_table = pd.DataFrame({
    "Metric": [
        "Total Test Transactions",
        "Predicted Fraud Count",
        "Predicted Legitimate Count",
        "False Positives",
        "False Negatives",
        "True Positives",
        "True Negatives",
        "Conformal Uncertain Cases",
        "Current SAFIR Harm",
        "Current SAFIR Fraud Loss Cost",
        "Current SAFIR Legitimate Friction Cost",
        "Best SAFIR Policy",
        "Best SAFIR Total Harm",
        "Best SAFIR Fraud Loss Cost",
        "Best SAFIR Legitimate Friction Cost"
    ],
    "Value": [
        len(decision_df),
        int(decision_df["predicted_label"].sum()),
        int((decision_df["predicted_label"] == 0).sum()),
        int(((decision_df["true_label"] == 0) & (decision_df["predicted_label"] == 1)).sum()),
        int(((decision_df["true_label"] == 1) & (decision_df["predicted_label"] == 0)).sum()),
        int(((decision_df["true_label"] == 1) & (decision_df["predicted_label"] == 1)).sum()),
        int(((decision_df["true_label"] == 0) & (decision_df["predicted_label"] == 0)).sum()),
        int(conformal_uncertain.sum()),
        round(total_safir_harm, 4),
        round(fraud_loss_cost, 4),
        round(legitimate_friction_cost, 4),
        best_safir_policy["Policy"],
        round(best_safir_policy["Total Harm"], 4),
        round(best_safir_policy["Fraud Loss Cost"], 4),
        round(best_safir_policy["Legitimate Friction Cost"], 4)
    ]
})

print("\n\n================ SAFIR FINAL SUMMARY TABLE ================")
print(safir_summary_table.to_string(index=False))

safir_summary_table.to_csv(
    os.path.join(OUTPUT_DIR, "SAFIR_FINAL_SUMMARY_TABLE.csv"),
    index=False
)


# =========================================================
# FIGURE 4: EXPLAINABILITY SUMMARY
# =========================================================

top_xgb = feat_imp.head(10).sort_values("importance")
top_meta = meta_importance_df.head(10).sort_values("importance")

fig, axes = plt.subplots(1, 2, figsize=(17, 6))

axes[0].barh(top_xgb["feature"], top_xgb["importance"])
axes[0].set_title("Top XGBoost Features")
axes[0].set_xlabel("Importance")
axes[0].grid(axis="x", alpha=0.3)

axes[1].barh(top_meta["feature"], top_meta["importance"])
axes[1].set_title("Top Meta-Model Features")
axes[1].set_xlabel("Importance")
axes[1].grid(axis="x", alpha=0.3)

plt.suptitle("Explainability Summary", fontsize=16)
finalize_plot("FIGURE_4_explainability_summary.png")


# =========================================================
# FIGURE 21: FEATURE-GROUP CONTRIBUTION
# Groups feature importance into research-level categories
# =========================================================
def assign_feature_group(feature):
    f = feature.lower()

    if f.startswith("pbml") or "user_prior" in f or "surprise" in f:
        return "User Past Behaviour Memory"

    if "amount" in f:
        return "Amount Behaviour"

    if "device" in f or "trust" in f:
        return "Device/Trust"

    if "merchant" in f:
        return "Merchant"

    if "time" in f or "hour" in f or "gap" in f or "velocity" in f:
        return "Temporal"

    if "cluster" in f:
        return "Unsupervised Anomaly"

    if "cross" in f or "travel" in f or "location" in f:
        return "Context/Location"

    if "beneficiary" in f:
        return "Beneficiary"

    if (
        "xgb" in f or
        "cat" in f or
        "fed" in f or
        "temporal" in f or
        "avg" in f or
        "conf" in f or
        "disagreement" in f
    ):
        return "Meta-Fusion"

    return "Other"

feature_group_df = feat_imp.copy()
feature_group_df["group"] = feature_group_df["feature"].apply(assign_feature_group)

group_importance = (
    feature_group_df
    .groupby("group")["importance"]
    .sum()
    .reset_index()
    .sort_values("importance", ascending=False)
)

plt.figure(figsize=(11, 6))

bars = plt.bar(
    group_importance["group"],
    group_importance["importance"]
)

plt.xticks(rotation=25, ha="right")
plt.ylabel("Total XGBoost Importance")
plt.title("Feature-Group Contribution to Fraud Detection")
plt.grid(axis="y", alpha=0.3)

for bar in bars:
    h = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        h + group_importance["importance"].max() * 0.01,
        f"{h:.3f}",
        ha="center",
        fontsize=9
    )

finalize_plot("FIGURE_21_feature_group_contribution.png")


# =========================================================
# FIGURE 5: DRIFT SUMMARY
# =========================================================

if "day_index" in df.columns:
    drift_summary = df.groupby("day_index").agg(
        fraud_rate=("Class", "mean"),
        avg_amount=("Amount", "mean"),
        avg_velocity=("txn_velocity", "mean")
    ).reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(
        drift_summary["day_index"],
        drift_summary["fraud_rate"],
        marker="o",
        markersize=3,
        label="Fraud Rate"
    )
    axes[0].set_title("Fraud Rate Drift")
    axes[0].set_xlabel("Day Index")
    axes[0].set_ylabel("Fraud Rate")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        drift_summary["day_index"],
        drift_summary["avg_amount"],
        marker="o",
        markersize=3,
        label="Average Amount"
    )
    axes[1].set_title("Average Amount Drift")
    axes[1].set_xlabel("Day Index")
    axes[1].set_ylabel("Average Amount")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(
        drift_summary["day_index"],
        drift_summary["avg_velocity"],
        marker="o",
        markersize=3,
        label="Average Velocity"
    )
    axes[2].set_title("Velocity Drift")
    axes[2].set_xlabel("Day Index")
    axes[2].set_ylabel("Average Transaction Velocity")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.suptitle("Temporal Drift Analysis", fontsize=16)
    finalize_plot("FIGURE_5_drift_summary.png")
# =========================================================
# ADDITIONAL VALIDATION GRAPHS FOR RESULTS SECTION
# Precision-Recall, ROC, metric bars, error bars, pie charts.
# Paste this inside "Generating clean dissertation figures" section
# before the final SAVE_FIGURES print block.
# =========================================================

print("\nCreating additional validation graphs...")

# ---------------------------------------------------------
# Helper: collect model probabilities safely
# ---------------------------------------------------------

full_test_curve_models = []

if "test_xgb" in globals():
    full_test_curve_models.append(("XGBoost", y_test, test_xgb))

if "test_cat" in globals():
    full_test_curve_models.append(("CatBoost", y_test, test_cat))

if "test_fed" in globals():
    full_test_curve_models.append(("Federated MLP", y_test, test_fed))

if "strict_prob" in globals():
    full_test_curve_models.append(("Strict No-Shortcut XGBoost", y_test, strict_prob))


aligned_curve_models = []

if "y_test_aligned" in globals():
    if "test_xgb_aligned" in globals():
        aligned_curve_models.append(("XGBoost Aligned", y_test_aligned, test_xgb_aligned))

    if "test_cat_aligned" in globals():
        aligned_curve_models.append(("CatBoost Aligned", y_test_aligned, test_cat_aligned))

    if "test_fed_aligned" in globals():
        aligned_curve_models.append(("Federated Aligned", y_test_aligned, test_fed_aligned))

    if "test_lstm" in globals():
        aligned_curve_models.append((f"{best_sequence_model_name} Temporal", y_test_aligned, test_lstm))

    if "test_pred" in globals():
        aligned_curve_models.append(("Meta / SAFIR Probability", y_test_aligned, test_pred))


# =========================================================
# FIGURE 31: PRECISION-RECALL CURVES
# Best graph for imbalanced fraud detection.
# =========================================================

fig, ax = plt.subplots(figsize=(12, 7))

pr_curve_rows = []

for model_name, y_true_curve, y_prob_curve in full_test_curve_models:
    precision_vals, recall_vals, thresholds_vals = precision_recall_curve(
        y_true_curve,
        y_prob_curve
    )

    ap = average_precision_score(y_true_curve, y_prob_curve)

    ax.plot(
        recall_vals,
        precision_vals,
        label=f"{model_name} | AP={ap:.3f}",
        linewidth=2.5
    )

    pr_curve_rows.append(pd.DataFrame({
        "model": model_name,
        "recall": recall_vals,
        "precision": precision_vals
    }))

for model_name, y_true_curve, y_prob_curve in aligned_curve_models:
    precision_vals, recall_vals, thresholds_vals = precision_recall_curve(
        y_true_curve,
        y_prob_curve
    )

    ap = average_precision_score(y_true_curve, y_prob_curve)

    ax.plot(
        recall_vals,
        precision_vals,
        linestyle="--",
        label=f"{model_name} | AP={ap:.3f}",
        linewidth=2.5
    )

    pr_curve_rows.append(pd.DataFrame({
        "model": model_name,
        "recall": recall_vals,
        "precision": precision_vals
    }))

# Fraud base-rate baseline
fraud_base_rate = np.mean(y_test)
ax.axhline(
    fraud_base_rate,
    linestyle=":",
    linewidth=2,
    label=f"Random baseline / fraud rate = {fraud_base_rate:.3f}"
)

style_axis(
    ax,
    title="Precision–Recall Curves Across Fraud Models",
    xlabel="Recall — frauds detected",
    ylabel="Precision — flagged transactions that are fraud",
    legend=True
)

ax.set_xlim(0, 1.01)
ax.set_ylim(0, 1.05)

if len(pr_curve_rows) > 0:
    pr_curve_df = pd.concat(pr_curve_rows, ignore_index=True)
    pr_curve_df.to_csv(
        os.path.join(OUTPUT_DIR, "PRECISION_RECALL_CURVE_POINTS.csv"),
        index=False
    )

finalize_plot("FIGURE_31_precision_recall_curves_models.png")


# =========================================================
# FIGURE 32: ROC CURVES
# Useful secondary validation graph.
# =========================================================

fig, ax = plt.subplots(figsize=(12, 7))

roc_curve_rows = []

for model_name, y_true_curve, y_prob_curve in full_test_curve_models:
    fpr_vals, tpr_vals, thresholds_vals = roc_curve(
        y_true_curve,
        y_prob_curve
    )

    auc_val = roc_auc_score(y_true_curve, y_prob_curve)

    ax.plot(
        fpr_vals,
        tpr_vals,
        label=f"{model_name} | AUC={auc_val:.3f}",
        linewidth=2.5
    )

    roc_curve_rows.append(pd.DataFrame({
        "model": model_name,
        "false_positive_rate": fpr_vals,
        "true_positive_rate": tpr_vals
    }))

for model_name, y_true_curve, y_prob_curve in aligned_curve_models:
    fpr_vals, tpr_vals, thresholds_vals = roc_curve(
        y_true_curve,
        y_prob_curve
    )

    auc_val = roc_auc_score(y_true_curve, y_prob_curve)

    ax.plot(
        fpr_vals,
        tpr_vals,
        linestyle="--",
        label=f"{model_name} | AUC={auc_val:.3f}",
        linewidth=2.5
    )

    roc_curve_rows.append(pd.DataFrame({
        "model": model_name,
        "false_positive_rate": fpr_vals,
        "true_positive_rate": tpr_vals
    }))

ax.plot(
    [0, 1],
    [0, 1],
    linestyle=":",
    linewidth=2,
    label="Random baseline"
)

style_axis(
    ax,
    title="ROC Curves Across Fraud Models",
    xlabel="False Positive Rate",
    ylabel="True Positive Rate / Recall",
    legend=True
)

ax.set_xlim(0, 1.01)
ax.set_ylim(0, 1.05)

if len(roc_curve_rows) > 0:
    roc_curve_df = pd.concat(roc_curve_rows, ignore_index=True)
    roc_curve_df.to_csv(
        os.path.join(OUTPUT_DIR, "ROC_CURVE_POINTS.csv"),
        index=False
    )

finalize_plot("FIGURE_32_roc_curves_models.png")

# =========================================================
# FIGURE 33: MODEL METRIC COMPARISON BAR CHART
# Shows Precision, Recall, F1, PR-AUC together.
# =========================================================

plot_results_df = pd.DataFrame(stage_results).drop_duplicates(
    subset=["Stage", "Threshold"],
    keep="last"
).reset_index(drop=True)

metric_model_names = [
    "Federated Fraud Model",
    "XGBoost Fraud Model",
    "CatBoost Fraud Model",
    "Strict No-Shortcut XGBoost",
    "Selected Temporal Fraud Model - Tuned Threshold",
    "Meta-Model Balanced Precision Mode",
    "Meta-Model Without Temporal Expert",
    "Validation-Selected Champion Model"
]

metric_plot_df = plot_results_df[
    plot_results_df["Stage"].isin(metric_model_names)
].copy()

metric_plot_df = metric_plot_df[
    ["Stage", "Precision", "Recall", "F1-score", "PR-AUC"]
].dropna()

metric_plot_df.to_csv(
    os.path.join(OUTPUT_DIR, "MODEL_METRIC_COMPARISON_FOR_PLOT.csv"),
    index=False
)

metric_plot_long = metric_plot_df.melt(
    id_vars="Stage",
    value_vars=["Precision", "Recall", "F1-score", "PR-AUC"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(14, 7))

x_labels = metric_plot_df["Stage"].tolist()
x = np.arange(len(x_labels))
width = 0.2

metrics = ["Precision", "Recall", "F1-score", "PR-AUC"]

for i, metric in enumerate(metrics):
    vals = metric_plot_df[metric].values
    plt.bar(
        x + (i - 1.5) * width,
        vals,
        width=width,
        label=metric
    )

plt.xticks(x, x_labels, rotation=30, ha="right")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.title("Model Performance Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)

finalize_plot("FIGURE_33_model_metric_comparison_bar.png")


# =========================================================
# FIGURE 34: MODEL ERROR COUNTS
# Compares false positives and false negatives.
# Important for fraud because FP = customer friction, FN = missed fraud.
# =========================================================

error_plot_df = plot_results_df[
    plot_results_df["Stage"].isin(metric_model_names)
].copy()

error_plot_df = error_plot_df[
    ["Stage", "FP", "FN"]
].dropna()

error_plot_df.to_csv(
    os.path.join(OUTPUT_DIR, "MODEL_ERROR_COUNTS_FOR_PLOT.csv"),
    index=False
)

fig, ax = plt.subplots(figsize=(15, 8))

x_labels = metric_plot_df["Stage"].tolist()
x = np.arange(len(x_labels))
width = 0.2

metrics = ["Precision", "Recall", "F1-score", "PR-AUC"]
colors = [
    PLOT_COLORS["blue"],
    PLOT_COLORS["green"],
    PLOT_COLORS["orange"],
    PLOT_COLORS["purple"]
]

for i, metric in enumerate(metrics):
    vals = metric_plot_df[metric].values
    ax.bar(
        x + (i - 1.5) * width,
        vals,
        width=width,
        label=metric,
        color=colors[i]
    )

ax.set_xticks(x)
ax.set_xticklabels(x_labels, rotation=30, ha="right")
ax.set_ylim(0, 1.08)

style_axis(
    ax,
    title="Model Performance Comparison",
    xlabel="Model",
    ylabel="Score",
    legend=True
)

add_bar_labels(ax, fmt="{:.2f}", fontsize=8)

finalize_plot("FIGURE_33_model_metric_comparison_bar.png")


# =========================================================
# FIGURE 35: CLASS DISTRIBUTION PIE CHART
# Shows fraud imbalance clearly.
# =========================================================

class_counts = y.value_counts().sort_index()
class_labels = ["Legitimate", "Fraud"]
class_values = [
    int(class_counts.get(0, 0)),
    int(class_counts.get(1, 0))
]

class_distribution_df = pd.DataFrame({
    "class": class_labels,
    "count": class_values,
    "percentage": np.array(class_values) / max(sum(class_values), 1)
})

class_distribution_df.to_csv(
    os.path.join(OUTPUT_DIR, "CLASS_DISTRIBUTION_SUMMARY.csv"),
    index=False
)

plt.figure(figsize=(7, 7))
plt.pie(
    class_values,
    labels=class_labels,
    autopct="%1.2f%%",
    startangle=90
)
plt.title("Dataset Class Distribution")
plt.axis("equal")

finalize_plot("FIGURE_35_class_distribution_pie.png")


# =========================================================
# FIGURE 36: SAFIR ACTION DISTRIBUTION PIE CHART
# Shows how many transactions are allowed, reviewed, stepped-up, or blocked.
# =========================================================

if "decision_df" in globals():
    action_counts = decision_df["decision"].value_counts()

    action_counts.to_csv(
        os.path.join(OUTPUT_DIR, "SAFIR_ACTION_DISTRIBUTION_COUNTS.csv")
    )

    plt.figure(figsize=(8, 8))
    plt.pie(
    action_counts.values,
        labels=action_counts.index.astype(str),
        autopct="%1.1f%%",
        startangle=90
    )
    plt.title("SAFIR Action Distribution")
    plt.axis("equal")

    finalize_plot("FIGURE_36_safir_action_distribution_pie.png")


# =========================================================
# FIGURE 37: PBML RISK QUANTILE VS FRAUD RATE
# Validates user-past-behaviour memory layer.
# =========================================================

if "pbml_quantile_summary" in globals():
    pbml_plot_df = pbml_quantile_summary.copy()
    pbml_plot_df["risk_group"] = [
        f"Q{i+1}" for i in range(len(pbml_plot_df))
    ]

    pbml_plot_df.to_csv(
        os.path.join(OUTPUT_DIR, "PBML_RISK_QUANTILE_PLOT_TABLE.csv"),
        index=False
    )

    plt.figure(figsize=(10, 6))
    plt.bar(
        pbml_plot_df["risk_group"],
        pbml_plot_df["fraud_rate"] * 100
    )
    plt.xlabel("PBML Risk Quantile")
    plt.ylabel("Fraud Rate (%)")
    plt.title("Fraud Rate Increases with User Behaviour Memory Risk")
    plt.grid(axis="y", alpha=0.3)

    for i, v in enumerate(pbml_plot_df["fraud_rate"] * 100):
        plt.text(
            i,
            v + 0.2,
            f"{v:.2f}%",
            ha="center",
            fontsize=9
        )

    finalize_plot("FIGURE_37_pbml_risk_quantile_fraud_rate.png")

print("Additional validation graphs completed.")

if SAVE_FIGURES:
    print(f"\nClean dissertation figures saved to: {GRAPH_DIR}")
else:
    print("\nClean dissertation figures displayed on screen.")


# =========================================================
# FINAL DISSERTATION RESULTS TABLE
# =========================================================

final_results_df = pd.DataFrame(stage_results)
final_results_df = final_results_df.drop_duplicates(
    subset=["Stage", "Threshold"],
    keep="last"
).reset_index(drop=True)

final_column_order = [
    "Stage",
    "Threshold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "PR-AUC",
    "Brier",
    "ECE",
    "TN",
    "FP",
    "FN",
    "TP",
    "Total",
    "Legitimate Support",
    "Fraud Support"
]

final_results_df = final_results_df[
    [c for c in final_column_order if c in final_results_df.columns]
]

metric_cols = [
    "Threshold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "PR-AUC",
    "Brier",
    "ECE"
]

for col in metric_cols:
    if col in final_results_df.columns:
        final_results_df[col] = final_results_df[col].astype(float).round(4)

print("\n\n================ FINAL DISSERTATION RESULTS TABLE ================")
print(final_results_df.to_string(index=False))

final_results_path = os.path.join(OUTPUT_DIR, "FINAL_DISSERTATION_RESULTS_TABLE.csv")

final_results_df.to_csv(
    final_results_path,
    index=False
)

print("\nFinal dissertation results table saved to:")
print(final_results_path)


# =========================================================
# MAIN MODEL COMPARISON TABLE FOR DISSERTATION
# =========================================================
main_model_names = [
    "Federated Fraud Model",
    "XGBoost Fraud Model",
    "CatBoost Fraud Model",
    "Strict No-Shortcut XGBoost",
    "Validation-Selected Champion Model",
    "Meta-Model Default Threshold",
    "Meta-Model Optimized Threshold",
    "Meta-Model Harm-Minimized Threshold",
    "Meta-Model Balanced Precision Mode",
    "Meta-Model Without Temporal Expert"
]
main_results_df = final_results_df[
    final_results_df["Stage"].isin(main_model_names)
].copy()

print("\n\n================ MAIN MODEL COMPARISON TABLE ================")
print(main_results_df.to_string(index=False))

main_results_path = os.path.join(OUTPUT_DIR, "MAIN_MODEL_COMPARISON_TABLE.csv")

main_results_df.to_csv(
    main_results_path,
    index=False
)

print("\nMain model comparison table saved to:")
print(main_results_path)


# =========================================================
# FINAL STAGE-WISE RESEARCH PIPELINE TABLE
# =========================================================

stage_order = [
    "Task A - Interaction Family Prediction",
    "Task B - Channel Prediction",
    "Federated Fraud Model",
    "XGBoost Fraud Model",
    "CatBoost Fraud Model",
    "Strict No-Shortcut XGBoost",
    selected_temporal_stage,
    selected_temporal_stage_tuned,
    "Validation-Selected Champion Model",
    "Meta-Model Default Threshold",
    "Meta-Model Optimized Threshold",
    "Meta-Model Harm-Minimized Threshold",
    "Meta-Model Balanced Precision Mode"
]

stage_wise_final_df = final_results_df[
    final_results_df["Stage"].isin(stage_order)
].copy()

stage_wise_final_df["Stage"] = pd.Categorical(
    stage_wise_final_df["Stage"],
    categories=stage_order,
    ordered=True
)

stage_wise_final_df = stage_wise_final_df.sort_values("Stage")

stage_wise_path = os.path.join(OUTPUT_DIR, "FINAL_STAGE_WISE_RESEARCH_TABLE.csv")

stage_wise_final_df.to_csv(stage_wise_path, index=False)

print("\n\n================ FINAL STAGE-WISE RESEARCH TABLE ================")
print(stage_wise_final_df.to_string(index=False))

print("\nFinal stage-wise research table saved to:")
print(stage_wise_path)
# =========================================================
# FINAL RESEARCH CONTRIBUTION TABLE
# Summarizes what each module contributes scientifically.
# =========================================================

research_contribution_table = pd.DataFrame({
    "Module": [
        "Time-based split",
        "Train-only relational features",
        "Federated learning",
        "XGBoost and CatBoost experts",
        "Temporal expert",
        "Meta-fusion",
        "Validation-selected champion",
        "Conformal uncertainty",
        "AML graph intelligence",
        "Deployment-safe AML graph diagnostic",
        "SAFIR intervention layer",
        "Scenario-level evaluation",
        "Cost sensitivity analysis",
        "Statistical significance testing"
    ],
    "Scientific Purpose": [
        "Simulates future fraud detection deployment",
        "Uses historical entity behaviour without direct ID leakage",
        "Simulates privacy-preserving multi-client fraud learning",
        "Provides strong tabular fraud detection baselines",
        "Captures user transaction history and behavioural shift",
        "Combines complementary expert models",
        "Selects final predictive model using validation evidence",
        "Identifies ambiguous predictions requiring caution",
        "Detects suspicious fraud-ring infrastructure",
        "Evaluates graph risk without test-label leakage",
        "Converts fraud score into explainable action",
        "Tests robustness across realistic fintech scenarios",
        "Tests policy performance under different fraud-cost assumptions",
        "Tests whether model differences are statistically meaningful"
    ],
    "Thesis Evidence File": [
        "FINAL_STAGE_WISE_RESEARCH_TABLE.csv",
        "FEATURE_ORIGIN_LEAKAGE_AUDIT.csv",
        "FINAL_DISSERTATION_RESULTS_TABLE.csv",
        "MAIN_MODEL_COMPARISON_TABLE.csv",
        "SEQUENCE_MODEL_COMPARISON.csv",
        "TEMPORAL_EXPERT_META_ABLATION.csv",
        "VALIDATION_SELECTED_CHAMPION_TABLE.csv",
        "CONFORMAL_UNCERTAINTY_DIAGNOSTIC.csv",
        "AML_GRAPH_NODE_RISK_TABLE_V2.csv",
        "DEPLOYMENT_SAFE_AML_GRAPH_RISK_METRICS.csv",
        "SAFIR_FINAL_SUMMARY_TABLE.csv",
        "SCENARIO_LEVEL_HARM_TABLE.csv",
        "SAFIR_COST_SENSITIVITY_BEST_POLICY.csv",
        "MCNEMAR_SIGNIFICANCE_TEST.csv"
    ]
})

print("\n================ FINAL RESEARCH CONTRIBUTION TABLE ================")
print(research_contribution_table.to_string(index=False))

research_contribution_table.to_csv(
    os.path.join(OUTPUT_DIR, "FINAL_RESEARCH_CONTRIBUTION_TABLE.csv"),
    index=False
)

# =========================================================
# EXECUTIVE SUMMARY TABLE
# =========================================================

meta_final_row = final_results_df[
    final_results_df["Stage"] == "Meta-Model Balanced Precision Mode"
].iloc[0]

best_final_row = final_results_df[
    final_results_df["Stage"] == "Validation-Selected Champion Model"
].iloc[0]

executive_summary = pd.DataFrame({
    "Item": [
        "Final Selected Model",
        "Research Framework Operating Model",
        "Decision Threshold",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC",
        "False Positives",
        "False Negatives",
        "True Positives",
        "True Negatives",
        "Conformal Uncertain Cases",
        "Current SAFIR Harm",
        "Best SAFIR Policy",
        "Best SAFIR Total Harm",
        "Best SAFIR Fraud Loss Cost",
        "Best SAFIR Legitimate Friction Cost"
    ],
    "Value": [
        champion_name,
        "Meta-Model Balanced Precision Mode + SAFIR",
        best_final_row["Threshold"],
        best_final_row["Precision"],
        best_final_row["Recall"],
        best_final_row["F1-score"],
        best_final_row["ROC-AUC"],
        best_final_row["PR-AUC"],
        int(best_final_row["FP"]),
        int(best_final_row["FN"]),
        int(best_final_row["TP"]),
        int(best_final_row["TN"]),
        int(conformal_uncertain.sum()),
        round(total_safir_harm, 4),
        best_safir_policy["Policy"],
        round(best_safir_policy["Total Harm"], 4),
        round(best_safir_policy["Fraud Loss Cost"], 4),
        round(best_safir_policy["Legitimate Friction Cost"], 4)
    ]
})

executive_summary_extra = pd.DataFrame({
    "Item": [
        "Meta-SAFIR Precision",
        "Meta-SAFIR Recall",
        "Meta-SAFIR F1-score",
        "Meta-SAFIR False Positives",
        "Meta-SAFIR False Negatives"
    ],
    "Value": [
        meta_final_row["Precision"],
        meta_final_row["Recall"],
        meta_final_row["F1-score"],
        int(meta_final_row["FP"]),
        int(meta_final_row["FN"])
    ]
})

executive_summary = pd.concat(
    [executive_summary, executive_summary_extra],
    ignore_index=True
)

executive_summary_path = os.path.join(OUTPUT_DIR, "EXECUTIVE_SUMMARY_TABLE.csv")

executive_summary.to_csv(
    executive_summary_path,
    index=False
)

print("\n\n================ EXECUTIVE SUMMARY ================")
print(executive_summary.to_string(index=False))

print("\nExecutive summary saved to:")
print(executive_summary_path)
