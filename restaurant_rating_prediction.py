"""
Cognifyz Technologies - ML Internship
Task: Predict Restaurant Ratings
Author: [Your Name]
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------------------------------------------------
# STEP 1: LOAD & EXPLORE
# ---------------------------------------------------------
df = pd.read_csv('Dataset_.csv')
print("Shape:", df.shape)
print(df.isnull().sum()[df.isnull().sum() > 0])
print(df['Aggregate rating'].describe())

# ---------------------------------------------------------
# STEP 2: HANDLE MISSING VALUES / CLEAN
# ---------------------------------------------------------
# Rating of 0 means "not yet rated", not a real quality signal -> drop
df = df[df['Aggregate rating'] > 0].copy()

# Drop non-predictive identifier/text columns
df = df.drop(columns=['Restaurant ID', 'Restaurant Name', 'Address',
                       'Locality Verbose', 'Rating color', 'Rating text',
                       'Locality'])  # Locality dropped: too high-cardinality (1175 uniques), causes overfitting

# Fill the few missing Cuisines values with the most frequent cuisine
df['Cuisines'] = df['Cuisines'].fillna(df['Cuisines'].mode()[0])

# ---------------------------------------------------------
# STEP 3: ENCODE CATEGORICAL VARIABLES
# ---------------------------------------------------------
binary_cols = ['Has Table booking', 'Has Online delivery', 'Is delivering now', 'Switch to order menu']
for col in binary_cols:
    df[col] = df[col].map({'Yes': 1, 'No': 0})

for col in ['City', 'Cuisines', 'Currency']:
    df[col] = LabelEncoder().fit_transform(df[col])

# ---------------------------------------------------------
# STEP 4: TRAIN/TEST SPLIT
# ---------------------------------------------------------
X = df.drop(columns=['Aggregate rating'])
y = df['Aggregate rating']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------------------------------------
# STEP 5 & 6: TRAIN MODELS AND EVALUATE
# ---------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42)
}

print(f"\n{'Model':20s} | {'MSE':>8s} | {'MAE':>8s} | {'R2':>8s}")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"{name:20s} | {mse:8.4f} | {mae:8.4f} | {r2:8.4f}")

# ---------------------------------------------------------
# STEP 7: INTERPRET - FEATURE IMPORTANCE (best model: Random Forest)
# ---------------------------------------------------------
best_model = models["Random Forest"]
importances = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature Importances:\n", importances)

importances.sort_values().plot(kind='barh', figsize=(9, 6), color='#2E86AB',
                                 title='Feature Importance - Random Forest')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.show()
