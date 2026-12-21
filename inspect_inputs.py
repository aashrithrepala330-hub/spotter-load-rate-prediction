import pandas as pd

files = {
    "Validation": "data/validation.csv",
    "Prediction Template": "data/validation-predictions-template.csv",
    "December": "data/december-chart-inputs.csv"
}

for name, path in files.items():
    df = pd.read_csv(path)

    print(f"\n========== {name.upper()} ==========")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nFirst 3 rows:")
    print(df.head(3))

    if "date" in df.columns:
        print("\nDate range:")
        print(df["date"].min(), "to", df["date"].max())

    if "load_id" in df.columns:
        print("\nUnique load IDs:", df["load_id"].nunique())