import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Load sequence data
dataset = np.load("dataset/lstm_sequences.npz")

X = dataset["X"]
y = dataset["y"]

# Load sequence metadata
metadata = pd.read_csv(
    "dataset/lstm_sequence_metadata.csv"
)

# Check required metadata
if "Segment_ID" not in metadata.columns:
    raise ValueError(
        "Segment_ID missing. Update prepare_lstm_data.py first."
    )

# Create unique group for each location and segment
groups = (
    metadata["Location"].astype(str)
    + "_"
    + metadata["Segment_ID"].astype(str)
)

# Stratified group split
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X[train_idx]
X_test = X[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

# Check group leakage
train_groups = set(groups.iloc[train_idx])
test_groups = set(groups.iloc[test_idx])

overlap = train_groups.intersection(test_groups)

# Save datasets
np.savez_compressed(
    "dataset/lstm_train_test.npz",
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test
)

print("\nLSTM TRAIN TEST SPLIT")
print("----------------------------")

print("Training X:", X_train.shape)
print("Testing X:", X_test.shape)

print("\nTraining Target Distribution:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nTesting Target Distribution:")
print(pd.Series(y_test).value_counts().sort_index())

print("\nTraining Groups:", len(train_groups))
print("Testing Groups:", len(test_groups))
print("Overlapping Groups:", len(overlap))

print("\nLSTM TRAIN TEST SPLIT COMPLETED!")