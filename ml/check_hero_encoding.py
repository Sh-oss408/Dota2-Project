
import pandas as pd

# Load training dataset
df = pd.read_csv("data/dota2Train.csv")

# Select hero columns
hero_columns = [
    col for col in df.columns
    if col.startswith("hero")
]

print("Total hero columns:", len(hero_columns))

# Check values in hero columns
print("\nHero value counts:")
print(df[hero_columns].stack().value_counts())

# Check number of heroes selected by each side
positive_count = (df[hero_columns] == 1).sum(axis=1)
negative_count = (df[hero_columns] == -1).sum(axis=1)

print("\nPositive heroes per match:")
print(positive_count.value_counts())

print("\nNegative heroes per match:")
print(negative_count.value_counts())

# Check whether all matches have five heroes per side
print("\nAll matches have 5 positive heroes:",
      (positive_count == 5).all())

print("All matches have 5 negative heroes:",
      (negative_count == 5).all())
