import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")


# =========================
# 2. Data Cleaning
# =========================

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Drop missing values
df = df.dropna()

# Convert target variable (Churn)
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Drop unnecessary column
df = df.drop("customerID", axis=1)


# =========================
# 3. Feature Engineering
# =========================

# Convert categorical variables to numeric
df = pd.get_dummies(df, drop_first=True)


# =========================
# 4. Split Data
# =========================

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================
# 5. Train Model
# =========================

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)


# =========================
# 6. Default Predictions (Threshold = 0.5)
# =========================

y_pred = model.predict(X_test)

print("=== Default Model (Threshold = 0.5) ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# =========================
# 7. Improved Model (Threshold = 0.6)
# =========================

y_prob = model.predict_proba(X_test)[:, 1]
y_pred_custom = (y_prob > 0.6).astype(int)

print("\n=== Improved Model (Threshold = 0.6) ===")
print("\nClassification Report:\n", classification_report(y_test, y_pred_custom))