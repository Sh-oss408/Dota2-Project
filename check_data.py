import pandas as pd

train_path = "data/dota2Train.csv"
test_path = "data/dota2Test.csv"

train_data = pd.read_csv(train_path)
test_data = pd.read_csv(test_path)

print("TRAINING DATA")
print("Shape:", train_data.shape)
print("Missing values:", train_data.isnull().sum().sum())

print("\nTESTING DATA")
print("Shape:", test_data.shape)
print("Missing values:", test_data.isnull().sum().sum())

print("\nColumns match:",
      list(train_data.columns) == list(test_data.columns))

print("\nTarget distribution:")
print(train_data["win"].value_counts())

print("\nData loaded successfully!")