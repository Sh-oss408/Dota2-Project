
import os
import mlflow

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Dota2 Model Experiments")


def log_model_run(name, accuracy, precision, recall, f1, roc_auc,
                  model_path=None, tuned=False):

    with mlflow.start_run(run_name=name):

        mlflow.log_param("model_name", name)
        mlflow.log_param("tuned", tuned)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", roc_auc)

        if model_path and os.path.exists(model_path):
            mlflow.log_artifact(model_path)

        print("Logged:", name)


# Original model comparison results
original_models = [
    ("Logistic Regression", 0.6073, 0.6136, 0.6864, 0.6480, 0.6438,
     "models/logistic_regression.pkl"),

    ("Decision Tree", 0.5190, 0.5436, 0.5385, 0.5411, 0.5179,
     "models/decision_tree.pkl"),

    ("Random Forest", 0.5811, 0.5772, 0.7645, 0.6577, 0.6151,
     "models/random_forest.pkl"),

    ("Extra Trees", 0.5813, 0.5762, 0.7741, 0.6606, 0.6148,
     "models/extra_trees.pkl"),

    ("Hist Gradient Boosting", 0.5942, 0.6015, 0.6789, 0.6379, 0.6297,
     "models/hist_gradient_boosting.pkl")
]

for model in original_models:
    log_model_run(*model[:6], model_path=model[6])


# Tuned model results
tuned_models = [
    ("Tuned Logistic Regression", 0.6073, 0.6136, 0.6864, 0.6480, 0.6438,
     "models/logistic_regression_tuned.pkl"),

    ("Tuned Hist Gradient Boosting", 0.5975, 0.6049, 0.6792, 0.6399, 0.6335,
     "models/hist_gradient_boosting_tuned.pkl"),

    ("Tuned Random Forest", 0.5863, 0.5901, 0.7013, 0.6409, 0.6227,
     "models/random_forest_tuned.pkl"),

    ("Tuned Extra Trees", 0.5848, 0.5896, 0.6953, 0.6381, 0.6197,
     "models/extra_trees_tuned.pkl")
]

for model in tuned_models:
    log_model_run(*model[:6], model_path=model[6], tuned=True)


# Final test evaluation
with mlflow.start_run(run_name="Final Test Evaluation"):

    mlflow.log_param("model", "Tuned Logistic Regression")
    mlflow.log_param("dataset", "dota2Test.csv")

    mlflow.log_metric("test_accuracy", 0.5990)
    mlflow.log_metric("test_roc_auc", 0.6341)

    if os.path.exists("models/logistic_regression_tuned.pkl"):
        mlflow.log_artifact("models/logistic_regression_tuned.pkl")

    if os.path.exists("final_predictions.csv"):
        mlflow.log_artifact("final_predictions.csv")

print("\nAll existing model results logged successfully!")
