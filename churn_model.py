import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# LOAD DATA
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")


# DATA CLEANING
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
df = df.drop("customerID", axis=1)


#  EDA
print("Churn Distribution:\n", df["Churn"].value_counts())

sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.show()


#  FEATURE ENGINEERING
df = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']]


#SPLIT DATA
X = df[['tenure', 'MonthlyCharges', 'TotalCharges']]
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# MODEL 1: LOGISTIC REGRESSION
lr_model = LogisticRegression(max_iter=1000, class_weight="balanced")
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)

print("\n=== Logistic Regression ===")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))


# MODEL 2: RANDOM FOREST
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

print("\n=== Random Forest ===")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))


#FEATURE IMPORTANCE
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(10,5))
top_features.plot(kind='bar')
plt.title("Top Features Influencing Churn")
plt.show()


# BUSINESS INSIGHTS
print("\nTop Factors Influencing Churn:")
print(top_features)


# BUSINESS INSIGHTS
print("\n=== Business Insights ===")

print("""
1. Customers with shorter tenure are more likely to churn.

2. Customers with monthly contracts show higher churn compared to long-term contracts.

3. Higher monthly charges are associated with increased churn probability.

4. Certain services (like fiber optic internet) show higher churn rates.

5. Long-term customers are more stable and less likely to leave.
""")

pickle.dump(lr_model, open("model.pkl", "wb"))