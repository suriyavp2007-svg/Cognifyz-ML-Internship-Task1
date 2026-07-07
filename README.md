# Cognifyz Technologies - ML Internship
## Task: Predict Restaurant Ratings

### 🎯 Objective
Build a machine learning model to predict the aggregate rating of a restaurant based on other features in the dataset.

### 📊 Dataset
The dataset contains 9,551 restaurant records with 21 features including location, cuisine type, price range, votes, and service options (table booking, online delivery, etc.).

### 🛠️ Approach

**1. Data Preprocessing**
- Removed 2,148 rows with `Aggregate rating = 0` (these represent unrated restaurants, not genuinely low-rated ones)
- Dropped non-predictive identifier columns (Restaurant ID, Name, Address, etc.)
- Dropped `Locality` (1,175 unique values — too fine-grained, risk of overfitting)
- Filled 9 missing `Cuisines` values with the mode

**2. Feature Encoding**
- Binary Yes/No columns (Has Table booking, Has Online delivery, etc.) → mapped to 1/0
- High-cardinality categorical columns (City, Cuisines, Currency) → Label Encoded

**3. Train/Test Split**
- 80% training (5,922 rows) / 20% testing (1,481 rows)

**4. Models Trained**
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor (200 estimators)

### 📈 Results

| Model | MSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 0.182 | 0.338 | 0.410 |
| Decision Tree | 0.219 | 0.342 | 0.293 |
| **Random Forest** | **0.109** | **0.245** | **0.648** |

**Random Forest** was selected as the best-performing model, explaining ~65% of the variance in restaurant ratings with an average prediction error of ±0.25 rating points.

### 🔍 Feature Importance

![Feature Importance](feature_importance.png)

Key findings:
- **Votes** is by far the strongest predictor (~49% importance) — more votes correlates with established, well-reviewed restaurants
- **Location (Longitude/Latitude)** together contribute ~25%, reflecting regional dining trends
- **Cuisines** and **Average Cost for two** also meaningfully influence ratings
- Service-flag features (online ordering, table booking, delivery) had minimal predictive power

### 📁 Repository Contents
- `restaurant_rating_prediction.ipynb` — full notebook with code, outputs, and explanations
- `restaurant_rating_prediction.py` — standalone script version
- `feature_importance.png` — feature importance visualization
- `requirements.txt` — Python dependencies

### ⚙️ How to Run
```bash
pip install -r requirements.txt
python restaurant_rating_prediction.py
```

### 🧰 Tech Stack
Python, pandas, scikit-learn, matplotlib

---
*Completed as part of the Machine Learning Internship at Cognifyz Technologies.*
