
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor

# 1. Load the original training data
train_df = pd.read_csv("data/train-test.csv")

# 2. Prepare training features
train_df["date"] = pd.to_datetime(train_df["date"])

X_train = train_df.drop(columns=["load_id", "posted_rate"])
y_train = train_df["posted_rate"]

# Handle invalid weights
X_train.loc[X_train["weight"] < 0, "weight"] = np.nan

# Extract date features
X_train["month"] = X_train["date"].dt.month
X_train["day"] = X_train["date"].dt.day
X_train = X_train.drop(columns=["date"])

# Identify feature types
numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

# 3. Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

# 4. Build the final model
model = HistGradientBoostingRegressor(
    max_iter=200,
    learning_rate=0.08,
    max_leaf_nodes=25,
    l2_regularization=1.0,
    random_state=42
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# 5. Train using all available training records
print("Training final Hist Gradient Boosting model...")

pipeline.fit(X_train, y_train)

print("Model training completed!")

# 6. Predict all validation records
validation_df = pd.read_csv("data/validation.csv")

X_validation = validation_df.drop(columns=["load_id"]).copy()

X_validation["date"] = pd.to_datetime(X_validation["date"])
X_validation.loc[
    X_validation["weight"] < 0, "weight"
] = np.nan

X_validation["month"] = X_validation["date"].dt.month
X_validation["day"] = X_validation["date"].dt.day
X_validation = X_validation.drop(columns=["date"])

validation_predictions = pipeline.predict(X_validation)

# 7. Fill the supplied validation template
template = pd.read_csv(
    "data/validation-predictions-template.csv"
)

predictions_df = pd.DataFrame({
    "load_id": validation_df["load_id"],
    "predicted_rate": validation_predictions
})

final_validation = template[["load_id"]].merge(
    predictions_df,
    on="load_id",
    how="left",
    validate="one_to_one"
)

if final_validation["predicted_rate"].isna().any():
    raise ValueError("Some validation predictions are missing!")

final_validation.to_csv(
    "validation_predictions.csv",
    index=False
)

print("Validation predictions saved!")
print("Validation rows:", len(final_validation))

# 8. Predict December chart inputs
december_df = pd.read_csv(
    "data/december-chart-inputs.csv"
)

X_december = december_df.drop(
    columns=["predicted_rate"],
    errors="ignore"
).copy()

X_december["date"] = pd.to_datetime(X_december["date"])

X_december.loc[
    X_december["weight"] < 0, "weight"
] = np.nan

X_december["month"] = X_december["date"].dt.month
X_december["day"] = X_december["date"].dt.day
X_december = X_december.drop(columns=["date"])

# Add features missing from the December input file
for column in X_train.columns:
    if column not in X_december.columns:
        X_december[column] = np.nan

X_december = X_december[X_train.columns]

december_predictions = pipeline.predict(X_december)

december_df["predicted_rate"] = december_predictions

december_df.to_csv(
    "data/december-chart-inputs.csv",
    index=False
)

print("December predictions saved!")
print("December rows:", len(december_df))

print("\nAll predictions completed successfully!")
