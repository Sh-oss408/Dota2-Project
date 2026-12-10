
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

folder = "data/"
model_folder = "models/"

os.makedirs(model_folder, exist_ok=True)

# 1. Load training data
df = pd.read_csv(folder + "dota2Train.csv")

X = df.drop("win", axis=1)
y = df["win"]

# 2. Create training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Define models and parameter choices
searches = {

    "Logistic Regression": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000))
        ]),
        {
            "model__C": [0.01, 0.1, 1, 10, 100]
        }
    ),

    "Random Forest": (
        RandomForestClassifier(
            random_state=42,
            n_jobs=1
        ),
        {
            "n_estimators": [100, 150, 200],
            "max_depth": [15, 20, 30, None],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", 0.7]
        }
    ),

    "Extra Trees": (
        ExtraTreesClassifier(
            random_state=42,
            n_jobs=1
        ),
        {
            "n_estimators": [100, 150, 200],
            "max_depth": [15, 20, 30, None],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", 0.7]
        }
    ),

    "Hist Gradient Boosting": (
        HistGradientBoostingClassifier(
            random_state=42
        ),
        {
            "max_iter": [100, 150, 200],
            "learning_rate": [0.05, 0.1, 0.15],
            "max_leaf_nodes": [15, 31, 63],
            "l2_regularization": [0, 1]
        }
    )
}

results = []

# 4. Search for better parameters
for name, (model, parameters) in searches.items():

    print("\nTuning:", name)

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=parameters,
        n_iter=4,
        scoring="accuracy",
        cv=3,
        random_state=42,
        n_jobs=2,
        verbose=1
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    # 5. Evaluate the best model on validation data
    predictions = best_model.predict(X_val)
    probabilities = best_model.predict_proba(X_val)[:, 1]

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(y_val, predictions, pos_label=1)
    recall = recall_score(y_val, predictions, pos_label=1)
    f1 = f1_score(y_val, predictions, pos_label=1)
    auc = roc_auc_score(y_val, probabilities)

    print("Best parameters:", search.best_params_)
    print("Best CV accuracy:", round(search.best_score_, 4))
    print("Validation accuracy:", round(accuracy * 100, 2), "%")

    results.append({
        "Model": name,
        "Best Parameters": str(search.best_params_),
        "CV Accuracy": search.best_score_,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    # 6. Save tuned model
    filename = (
        name.lower().replace(" ", "_") + "_tuned.pkl"
    )

    joblib.dump(best_model, model_folder + filename)

    print("Saved:", filename)

# 7. Save tuning comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n========== TUNED MODEL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

results_df.to_csv("tuning_results.csv", index=False)

print("\nTuning completed and results saved!")
