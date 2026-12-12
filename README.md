@"
# Dota 2 Match Outcome Prediction

End-to-end machine learning pipeline and web/API serving layer for predicting Dota 2 match outcomes.

## Structure
- ml/ — Hero encoding check, model comparison, tuning, MLflow logging, and final evaluation
- models/ — Saved models (.pkl)
- data/ — dota2Train.csv and dota2Test.csv
- django_app/ — Django web application
- api/ — Prediction API (main.py)
- *.csv — Comparison, tuning, and final predictions

## Run Pipeline
python check_data.py
python ml/check_hero_encoding.py
python ml/train_compare.py
python ml/tune_models.py
python ml/log_results_mlflow.py
python ml/final_evaluation.py

## Run Django App
cd django_app
python manage.py runserver
"@ | Out-File -FilePath README.md -Encoding utf8