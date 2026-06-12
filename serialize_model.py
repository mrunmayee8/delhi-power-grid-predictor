import os
import json
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

# Define paths
csv_path = "powerdemand_5min_2021_to_2024_with weather.csv"
model_dir = "model"

print("Step 1: Loading the dataset...")
df_raw = pd.read_csv(csv_path)

# Ensure datetime is in datetime format
df_raw['datetime'] = pd.to_datetime(df_raw['datetime'])

# Handle missing values like in the notebook
df_cleaned = df_raw.copy()
df_cleaned['wdir'] = df_cleaned['wdir'].fillna(df_cleaned['wdir'].median())
df_cleaned['moving_avg_3'] = df_cleaned['moving_avg_3'].ffill()

# Winsorize target to handle outliers
from scipy.stats.mstats import winsorize
df_cleaned['Power demand'] = winsorize(df_cleaned['Power demand'], limits=[0.01, 0.01])

# Check duplicate rows
df_cleaned = df_cleaned.drop_duplicates()

# Feature Engineering
df_cleaned['day_of_week'] = df_cleaned['datetime'].dt.dayofweek
df_cleaned['hour_of_day'] = df_cleaned['datetime'].dt.hour
df_cleaned['month'] = df_cleaned['datetime'].dt.month
df_cleaned['hour_sin'] = np.sin(2 * np.pi * df_cleaned['hour_of_day'] / 24)
df_cleaned['hour_cos'] = np.cos(2 * np.pi * df_cleaned['hour_of_day'] / 24)
df_cleaned['day_sin'] = np.sin(2 * np.pi * df_cleaned['day_of_week'] / 7)
df_cleaned['day_cos'] = np.cos(2 * np.pi * df_cleaned['day_of_week'] / 7)

# Drop 'temp_bin' if it exists to avoid duplication
if 'temp_bin' in df_cleaned.columns:
    df_cleaned = df_cleaned.drop(columns=['temp_bin'])

# Define Weather & Time features (X) and target (y)
# We drop 'moving_avg_3' because it's a lag feature, making it impossible to forecast days in advance.
cols_to_drop = ['Power demand', 'datetime', 'Unnamed: 0', 'moving_avg_3']
X = df_cleaned.drop(columns=cols_to_drop)
y = df_cleaned['Power demand']

# Save feature list to ensure correct column order at inference time
feature_names = list(X.columns)
os.makedirs(model_dir, exist_ok=True)
with open(os.path.join(model_dir, "feature_names.json"), "w") as f:
    json.dump(feature_names, f)

print(f"Features used for training: {feature_names}")

# Split the data into Train (40%), Validation (40%), and Test (20%)
# We train the final production model on the training split to match the notebook's scalers
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=df_cleaned['hour_of_day']
)

temp_indices = X_temp.index
hour_of_day_temp = df_cleaned.loc[temp_indices, 'hour_of_day']

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=hour_of_day_temp
)

print("Step 2: Fitting imputer and scalers strictly on training data...")
# Initialize imputer
imputer = SimpleImputer(strategy='median')
X_train_imputed = imputer.fit_transform(X_train)

# Fit RobustScalers
numerical_features = ['temp', 'dwpt', 'rhum', 'wdir', 'wspd', 'pres']
numerical_indices = [X.columns.get_loc(col) for col in numerical_features]

feature_scaler = RobustScaler()
target_scaler = RobustScaler()

# Scale numerical columns
X_train_scaled = X_train_imputed.copy()
X_train_scaled[:, numerical_indices] = feature_scaler.fit_transform(X_train_imputed[:, numerical_indices])

# Scale target
y_train_scaled = target_scaler.fit_transform(y_train.values.reshape(-1, 1)).flatten()

print("Step 3: Training the Random Forest Regressor (Weather & Time Only)...")
# Prune trees to keep the model file size small (<15MB) for GitHub and Vercel serverless functions
rf_model = RandomForestRegressor(n_estimators=50, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train_scaled)

print("Step 4: Serializing and saving models and parameters...")
joblib.dump(rf_model, os.path.join(model_dir, "rf_model.joblib"))
joblib.dump(feature_scaler, os.path.join(model_dir, "feature_scaler.joblib"))
joblib.dump(target_scaler, os.path.join(model_dir, "target_scaler.joblib"))
joblib.dump(imputer, os.path.join(model_dir, "imputer.joblib"))

print("SUCCESS: All models and scalers are trained and serialized in the 'model/' directory!")
