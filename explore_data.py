
import pandas as pd

df = pd.read_csv("data/train-test.csv")

df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.to_period("M").astype(str)

print("\n========== MONTHLY DATA SUMMARY ==========")

monthly = df.groupby("month").agg(
    total_loads=("posted_rate", "count"),
    average_rate=("posted_rate", "mean"),
    median_rate=("posted_rate", "median"),
    minimum_rate=("posted_rate", "min"),
    maximum_rate=("posted_rate", "max")
)

print(monthly.round(2))

print("\n========== EQUIPMENT RATE SUMMARY ==========")

equipment_summary = df.groupby("equipment")["posted_rate"].agg(
    ["count", "mean", "median", "min", "max"]
)

print(equipment_summary.round(2))

print("\n========== DISTANCE AND RATE RELATIONSHIP ==========")
print(df[["distance", "posted_rate"]].corr().round(3))

print("\n========== WEIGHT AND RATE RELATIONSHIP ==========")
print(df[["weight", "posted_rate"]].corr().round(3))
