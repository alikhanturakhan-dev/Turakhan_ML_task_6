"""Create the four Task 6 deliverables from variant 3 only."""

import re
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC


SEED = 24072495
VARIANT = SEED % 4
DATA_DIR = f"data/variant_{VARIANT}"


def precision_at_10(y_true, scores):
    """Precision among the top ten percent of a validation fold."""
    count = int(np.ceil(0.10 * len(y_true)))
    top = np.argsort(np.asarray(scores), kind="stable")[-count:]
    return float(np.asarray(y_true)[top].mean())


def main():
    print(f"Student ID: {SEED}; variant: {VARIANT}")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Part A: do not use the ID or the export-date login field as predictors.
    churn_train = pd.read_csv(f"{DATA_DIR}/churn_train.csv")
    churn_test = pd.read_csv(f"{DATA_DIR}/churn_test.csv")
    target = churn_train["churned"].to_numpy()
    excluded = ["customer_id", "churned", "days_since_last_login"]
    feature_cols = [c for c in churn_train.columns if c not in excluded]
    X = churn_train[feature_cols]
    X_test = churn_test[feature_cols]
    categorical = ["city", "plan", "contract"]
    numeric = [c for c in feature_cols if c not in categorical]

    prep = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", StandardScaler(), numeric),
        ],
        sparse_threshold=0,
    )
    churn_model = GradientBoostingClassifier(
        n_estimators=250,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=20,
        subsample=0.8,
        random_state=SEED,
    )
    churn_pipe = make_pipeline(prep, churn_model)

    oof_scores = np.zeros(len(churn_train), dtype=float)
    fold_p10 = []
    for train_idx, valid_idx in cv.split(X, target):
        model = clone(churn_pipe).fit(X.iloc[train_idx], target[train_idx])
        fold_scores = model.predict_proba(X.iloc[valid_idx])[:, 1]
        oof_scores[valid_idx] = fold_scores
        fold_p10.append(precision_at_10(target[valid_idx], fold_scores))
    pooled_p10 = precision_at_10(target, oof_scores)
    print("Part A fold precision@10%:", np.round(fold_p10, 4).tolist())
    print(f"Part A mean ± std: {np.mean(fold_p10):.4f} ± {np.std(fold_p10):.4f}")
    print(f"Part A pooled out-of-fold precision@10%: {pooled_p10:.4f}")

    final_churn = clone(churn_pipe).fit(X, target)
    test_scores = final_churn.predict_proba(X_test)[:, 1]
    churn_out = pd.DataFrame({"customer_id": churn_test["customer_id"], "score": test_scores})
    churn_out.to_csv("churn_scores.csv", index=False)

    # Part B, request 1: IDs are keys, not customer behavior features.
    usage = pd.read_csv(f"{DATA_DIR}/usage.csv")
    usage_features = [
        "monthly_spend_tg",
        "data_gb",
        "voice_min",
        "roaming_days",
        "topups_per_month",
    ]
    usage_X = usage[usage_features]
    usage_scaler = StandardScaler()
    usage_scaled = usage_scaler.fit_transform(usage_X)

    k_rows = []
    k_models = {}
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(usage_scaled)
        sil = silhouette_score(
            usage_scaled, model.labels_, sample_size=1500, random_state=SEED
        )
        k_models[k] = model
        k_rows.append({"k": k, "inertia": model.inertia_, "silhouette": sil})
    k_table = pd.DataFrame(k_rows)
    chosen_k = int(k_table.loc[k_table["silhouette"].idxmax(), "k"])
    segment_labels = k_models[chosen_k].labels_
    print("Part B k comparison:")
    print(k_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("Chosen k:", chosen_k)

    segments = pd.DataFrame(
        {"customer_id": usage["customer_id"], "segment": segment_labels.astype(int)}
    )
    segments.to_csv("segments.csv", index=False)
    profile = usage.assign(segment=segment_labels).groupby("segment")[usage_features].median()
    print("Part B segment medians:")
    print(profile.round(2).to_string())
    print("Part B segment sizes:", pd.Series(segment_labels).value_counts().sort_index().to_dict())

    # Part B, request 2: rank records by a consensus of global and local outlier scores.
    anomaly_scaled = StandardScaler().fit_transform(usage_X)
    isolation = IsolationForest(
        n_estimators=500, contamination="auto", random_state=SEED, n_jobs=1
    ).fit(anomaly_scaled)
    isolation_score = -isolation.score_samples(anomaly_scaled)
    local = LocalOutlierFactor(n_neighbors=25, contamination="auto", n_jobs=1).fit(anomaly_scaled)
    local_score = -local.negative_outlier_factor_
    neighbors = NearestNeighbors(n_neighbors=11, n_jobs=1).fit(anomaly_scaled)
    distances, _ = neighbors.kneighbors(anomaly_scaled)
    neighbor_score = distances[:, -1]
    score_ranks = np.vstack(
        [
            pd.Series(s).rank(pct=True).to_numpy()
            for s in [isolation_score, local_score, neighbor_score]
        ]
    )
    anomaly_score = score_ranks.mean(axis=0)
    unusual_idx = np.argsort(anomaly_score, kind="stable")[-40:][::-1]
    unusual = usage.iloc[unusual_idx][["customer_id"]].reset_index(drop=True)
    unusual.to_csv("unusual.csv", index=False)
    print("Part B suspicious examples:", unusual["customer_id"].head(10).tolist())

    # Part C: remove the helpdesk-generated reference footer before vectorizing.
    messages_train = pd.read_csv(f"{DATA_DIR}/messages_train.csv")
    messages_test = pd.read_csv(f"{DATA_DIR}/messages_test.csv")
    footer = r"\s*Ref KZ-[A-Z]\d, desk [A-Z]\d\s*$"
    train_text = messages_train["text"].str.replace(footer, "", regex=True).to_numpy()
    test_text = messages_test["text"].str.replace(footer, "", regex=True).to_numpy()
    topics = messages_train["topic"].to_numpy()

    text_features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    strip_accents="unicode",
                    stop_words="english",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=50000,
                ),
            ),
        ]
    )
    text_model = make_pipeline(text_features, LinearSVC(C=0.5))
    oof_topics = np.empty(len(messages_train), dtype=object)
    for train_idx, valid_idx in cv.split(train_text, topics):
        model = clone(text_model).fit(train_text[train_idx], topics[train_idx])
        oof_topics[valid_idx] = model.predict(train_text[valid_idx])
    macro_f1 = f1_score(topics, oof_topics, average="macro")
    print(f"Part C 5-fold out-of-fold macro-F1: {macro_f1:.4f}")

    final_text_model = clone(text_model).fit(train_text, topics)
    topic_predictions = final_text_model.predict(test_text)
    topics_out = pd.DataFrame(
        {"message_id": messages_test["message_id"], "topic": topic_predictions}
    )
    topics_out.to_csv("topics.csv", index=False)

    # The report asks for words. Show the strongest positive word/ngram weights per topic.
    fitted_union = final_text_model.named_steps["featureunion"]
    svm = final_text_model.named_steps["linearsvc"]
    names = fitted_union.get_feature_names_out()
    word_names = names.astype(str)
    word_indices = np.flatnonzero(
        np.char.startswith(word_names, "word__") & (np.char.find(word_names, " ") == -1)
    )
    print("Part C strongest words and n-grams:")
    for row, label in enumerate(svm.classes_):
        order = word_indices[np.argsort(svm.coef_[row, word_indices])[-10:][::-1]]
        words = [str(names[i]).replace("word__", "", 1) for i in order]
        print(label + ":", ", ".join(words))

    # Final format checks so malformed files are caught before submission.
    assert len(churn_out) == len(churn_test) == 4000
    assert churn_out["customer_id"].is_unique
    assert len(segments) == len(usage) == 2000 and segments["customer_id"].is_unique
    assert len(unusual) == 40 and unusual["customer_id"].is_unique
    assert len(topics_out) == len(messages_test) == 1200
    assert topics_out["message_id"].is_unique
    assert set(topics_out["topic"]).issubset(set(topics))
    print("Created churn_scores.csv, segments.csv, unusual.csv, and topics.csv with valid row counts.")


if __name__ == "__main__":
    main()
