import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
import pickle
import os

# ================= LOAD =================
CSV_PATH = "indian_restaurants_100k.csv"
df = pd.read_csv(CSV_PATH)

print(f"Data Loaded! Shape: {df.shape}")

# ================= CLEAN =================
df.columns = df.columns.str.strip()
df = df.drop_duplicates()

num_cols = [
    'avg_cost_for_two', 'votes', 'monthly_revenue',
    'num_employees', 'num_complaints', 'competitor_count',
    'avg_delivery_time', 'marketing_budget', 'seating_capacity',
    'years_in_business', 'aggregate_rating'
]

for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col] = df[col].fillna(df[col].median())

cat_cols = ['city', 'cuisine', 'risk_level']
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

bin_cols = ['has_online_delivery', 'has_table_booking', 'is_open_weekend', 'is_chain_restaurant']
for col in bin_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

print("Data Cleaned!")

# ================= ENCODE =================
le_city = LabelEncoder()
le_cuisine = LabelEncoder()
le_risk = LabelEncoder()

df['city_enc'] = le_city.fit_transform(df['city'])
df['cuisine_enc'] = le_cuisine.fit_transform(df['cuisine'])
df['risk_enc'] = le_risk.fit_transform(df['risk_level'])

print("Encoding Done!")

# ================= RATING =================
features_rating = [
    'city_enc', 'cuisine_enc', 'avg_cost_for_two',
    'has_online_delivery', 'has_table_booking',
    'price_range', 'votes', 'is_chain_restaurant'
]

X = df[features_rating]
y = df['aggregate_rating']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Models
rf_rating = RandomForestRegressor(n_estimators=100, random_state=42)
dt_rating = DecisionTreeRegressor(random_state=42)  

rf_rating.fit(X_train, y_train)
dt_rating.fit(X_train, y_train)

# Metrics
rf_r2_train = r2_score(y_train, rf_rating.predict(X_train))
rf_r2_test  = r2_score(y_test, rf_rating.predict(X_test))

dt_r2_train = r2_score(y_train, dt_rating.predict(X_train))
dt_r2_test  = r2_score(y_test, dt_rating.predict(X_test))

rf_mae = mean_absolute_error(y_test, rf_rating.predict(X_test))
dt_mae = mean_absolute_error(y_test, dt_rating.predict(X_test))

print("\n📊 ===== RATING MODEL =====")
print(f"Random Forest  → Train R2: {rf_r2_train:.3f} | Test R2: {rf_r2_test:.3f} | MAE: {rf_mae:.3f}")
print(f"Decision Tree  → Train R2: {dt_r2_train:.3f} | Test R2: {dt_r2_test:.3f} | MAE: {dt_mae:.3f}")

# ================= RISK =================
features_risk = [
    'monthly_revenue', 'num_employees', 'num_complaints',
    'competitor_count', 'avg_delivery_time', 'is_open_weekend',
    'marketing_budget', 'seating_capacity', 'years_in_business',
    'is_chain_restaurant'
]

X = df[features_risk]
y = df['risk_enc']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_risk = RandomForestClassifier(n_estimators=100, random_state=42)
dt_risk = DecisionTreeClassifier(random_state=42)  # overfit

rf_risk.fit(X_train, y_train)
dt_risk.fit(X_train, y_train)

rf_acc_train = accuracy_score(y_train, rf_risk.predict(X_train))
rf_acc_test  = accuracy_score(y_test, rf_risk.predict(X_test))

dt_acc_train = accuracy_score(y_train, dt_risk.predict(X_train))
dt_acc_test  = accuracy_score(y_test, dt_risk.predict(X_test))

print("\n📊 ===== RISK MODEL =====")
print(f"Random Forest  → Train Acc: {rf_acc_train:.3f} | Test Acc: {rf_acc_test:.3f}")
print(f"Decision Tree  → Train Acc: {dt_acc_train:.3f} | Test Acc: {dt_acc_test:.3f}")

# ================= SAVE =================
models = {
    "rf_rating": rf_rating,
    "dt_rating": dt_rating,
    "rf_risk": rf_risk,
    "dt_risk": dt_risk
}

meta = {
    "le_city": le_city,
    "le_cuisine": le_cuisine,
    "le_risk": le_risk,
    "metrics": {
        "rf_rating_train": round(rf_r2_train, 3),
        "rf_rating_test": round(rf_r2_test, 3),
        "dt_rating_train": round(dt_r2_train, 3),
        "dt_rating_test": round(dt_r2_test, 3),

        "rf_risk_train": round(rf_acc_train, 3),
        "rf_risk_test": round(rf_acc_test, 3),
        "dt_risk_train": round(dt_acc_train, 3),
        "dt_risk_test": round(dt_acc_test, 3)
    }
}

with open("models.pkl", "wb") as f:
    pickle.dump(models, f)

with open("meta.pkl", "wb") as f:
    pickle.dump(meta, f)

print("\n✅ Models Saved Successfully!")

