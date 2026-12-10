
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# 1. Load test dataset
test_data = pd.read_csv("data/dota2Test.csv")

X_test = test_data.drop("win", axis=1)
y_test = test_data["win"]

# 2. Load our best tuned model
model = joblib.load("models/logistic_regression_tuned.pkl")

# 3. Make predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# 4. Evaluate the model
accuracy = accuracy_score(y_test, predictions)

print("\n========== FINAL TEST RESULTS ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nROC-AUC Score:")
print(round(roc_auc_score(y_test, probabilities), 4))

# 5. Save results
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions
})

results.to_csv("final_predictions.csv", index=False)

print("\nFinal predictions saved successfully!")
