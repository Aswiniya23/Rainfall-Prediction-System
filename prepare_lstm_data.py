import pandas as pd
import numpy as np

# Configuration
SEQUENCE_LENGTH = 7

FEATURES = [
    "RainToday",
    "Rainfall",
    "Sunshine",
    "Humidity9am",
    "Cloud3pm"
]

# Load original dataset
original = pd.read_csv("dataset/weatherAUS.csv")

original["Date"] = pd.to_datetime(original["Date"])

# Paper preprocessing
original = original.dropna().copy()

# Preserve Date and Location
original["_Date"] = original["Date"]
original["_Location"] = original["Location"]

# Extract Month
original["Month"] = original["Date"].dt.month

original = original.drop(columns=["Date"])

# Encode categorical columns
categorical_columns = original.select_dtypes(
    include=["str"]
).columns

for column in categorical_columns:
    original[column] = original[column].astype("category").cat.codes

# Load outlier-removed dataset
outlier_data = pd.read_csv(
    "dataset/weatherAUS_outlier_removed.csv"
)

# Recover Date and Location
data = outlier_data.merge(
    original[
        outlier_data.columns.tolist()
        + ["_Date", "_Location"]
    ],
    on=outlier_data.columns.tolist(),
    how="left",
    validate="one_to_one"
)

# Sort by Location and Date
data = data.sort_values(
    by=["_Location", "_Date"]
).reset_index(drop=True)

# Generate continuous segments
data["Date_Diff"] = (
    data.groupby("_Location")["_Date"]
    .diff()
    .dt.days
)

data["Segment"] = (
    data["Date_Diff"].gt(1)
    .groupby(data["_Location"])
    .cumsum()
)

# Create sequences
X_sequences = []
y_labels = []
metadata = []

for (location, segment_id), group in data.groupby(
    ["_Location", "Segment"]
):

    group = group.sort_values("_Date").reset_index(drop=True)

    if len(group) < SEQUENCE_LENGTH:
        continue

    for i in range(len(group) - SEQUENCE_LENGTH + 1):

        window = group.iloc[
            i:i + SEQUENCE_LENGTH
        ]

        X_sequences.append(
            window[FEATURES].values
        )

        # Target: RainTomorrow of the final input day
        y_labels.append(
            window.iloc[-1]["RainTomorrow"]
        )

        metadata.append({
    "Location": location,
    "Segment_ID": segment_id,
    "Start_Date": window.iloc[0]["_Date"],
    "End_Date": window.iloc[-1]["_Date"],
    "Target": window.iloc[-1]["RainTomorrow"]
})

# Convert to NumPy arrays
X = np.array(X_sequences, dtype=np.float32)
y = np.array(y_labels, dtype=np.int32)

# Save sequence dataset
np.savez_compressed(
    "dataset/lstm_sequences.npz",
    X=X,
    y=y
)

# Save metadata
metadata_df = pd.DataFrame(metadata)

metadata_df.to_csv(
    "dataset/lstm_sequence_metadata.csv",
    index=False
)

# Display results
print("\nLSTM SEQUENCE DATASET SUMMARY")
print("--------------------------------")

print("Sequence Length:", SEQUENCE_LENGTH)
print("Input Features:", FEATURES)

print("X Shape:", X.shape)
print("y Shape:", y.shape)

print("\nTarget Distribution:")
print(pd.Series(y).value_counts().sort_index())

print("\nLocation Count:", metadata_df["Location"].nunique())

print("\nSequence dataset saved successfully!")