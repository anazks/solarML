# =====================================
# IMPORT LIBRARIES
# =====================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


# =====================================
# LOAD EXCEL FILE (SKIP JUNK ROWS)
# =====================================

df = pd.read_excel(
    "data.xlsx",
    header=2   # skips title rows
)

print("\n--- Original Columns ---")
print(df.columns)


# =====================================
# CLEAN COLUMN NAMES
# =====================================

df.columns = df.columns.str.strip()

# Rename columns safely
df = df.rename(columns={
    df.columns[1]: "Date",
    df.columns[-1]: "Energy"
})

print("\n--- Cleaned Columns ---")
print(df.columns)


# =====================================
# REMOVE EMPTY ROWS
# =====================================

df = df.dropna(subset=["Date", "Energy"])

print("\n--- Clean Data Preview ---")
print(df.head())


# =====================================
# CONVERT DATE
# =====================================

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date"])


# =====================================
# CREATE DATE FEATURES
# =====================================

df["day"] = df["Date"].dt.day
df["month"] = df["Date"].dt.month
df["year"] = df["Date"].dt.year


# =====================================
# DEFINE INPUT & OUTPUT
# =====================================

X = df[["day", "month", "year"]]
y = df["Energy"]


# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =====================================
# TRAIN ML MODEL
# =====================================

model = LinearRegression()
model.fit(X_train, y_train)

print("\n✅ Model trained successfully")


# =====================================
# EVALUATE MODEL
# =====================================

y_pred = model.predict(X_test)

print("\n--- Model Accuracy ---")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


# =====================================
# FUTURE PREDICTION
# =====================================

future = pd.DataFrame({
    "day": [15],
    "month": [1],
    "year": [2026]
})

prediction = model.predict(future)

print("\n🔮 Predicted Energy:", prediction[0])


# =====================================
# VISUALIZATION
# =====================================

plt.figure()
plt.plot(y_test.values, label="Actual")
plt.plot(y_pred, label="Predicted")
plt.legend()
plt.title("Energy Consumption Prediction")
plt.show()
