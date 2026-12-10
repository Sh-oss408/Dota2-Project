
import pandas as pd
import joblib
import os
import time

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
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
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# 1. Set project paths
folder = "data/"
model_folder = "models/"

os.makedirs(model_folder, exist_ok=True)

# 2. Load training dataset
df = pd.read_csv(folder + "dota2Train.csv")

# 3. Separate features and target
X = df.drop("win", axis=1)
y = df["win"]

# 4. Split data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", X_train.shape[0])
print("Validation records:", X_val.shape[0])

# 5. Define five models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.1,
        max_leaf_nodes=31,
        random_state=42
    )
}

# 6. Train and evaluate each model
results = []

for name, model in models.items():

    print("\nTraining:", name)

    start_time = time.time()

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)[:, 1]

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(y_val, predictions, pos_label=1, zero_division=0)
    recall = recall_score(y_val, predictions, pos_label=1, zero_division=0)
    f1 = f1_score(y_val, predictions, pos_label=1, zero_division=0)
    auc = roc_auc_score(y_val, probabilities)

    training_time = round(time.time() - start_time, 2)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc,
        "Training Time": training_time
    })

    # Save trained model
    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(model, model_folder + filename)

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(auc, 4))
    print("Training time:", training_time, "seconds")

    print("Confusion Matrix:")
    print(confusion_matrix(y_val, predictions))

    print("\nClassification Report:")
    print(classification_report(y_val, predictions))

    print("Saved:", filename)

# 7. Create comparison table
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

# 8. Save comparison results
results_df.to_csv(
    "model_comparison_5.csv",
    index=False
)

print("\nComparison saved successfully!")
print("All five models trained successfully!")
