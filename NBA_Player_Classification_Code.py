# -----------------------------
# NBA Player Performance Classification
# Aryan Ravi Swami & Amit Sanjeev 
#Import required libraries
# -----------------------------

import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning tools
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# Load NBA datasets (2021–2024)
# -----------------------------

df_2021 = pd.read_csv(
    r"C:/Users/aryan/OneDrive/Desktop/ML Project_Spring/Dataset/2021-2022 NBA Player Stats - Regular.csv",
    sep=";",
    encoding="latin1"
)

df_2022 = pd.read_csv(
    r"C:/Users/aryan/OneDrive/Desktop/ML Project_Spring/Dataset/2022-2023 NBA Player Stats - Regular.csv",
    sep=";",
    encoding="latin1"
)

df_2023 = pd.read_csv(
    r"C:/Users/aryan/OneDrive/Desktop/ML Project_Spring/Dataset/2023-2024 NBA Player Stats - Regular.csv",
    sep=";",
    encoding="latin1"
)

# Combine all seasons into one dataset
df = pd.concat([df_2021, df_2022, df_2023], ignore_index=True)

print("Combined dataset shape:", df.shape)

# View column names
print(df.columns)

# Preview first rows
df.head()

# Remove rows where minutes played per game is 0
df = df[df['MP'] > 0]

# Numeric columns we care about
numeric_cols = [
    'MP', 'FGA', '3PA', 'AST', 'TRB', 'TOV', 'PTS'
]

# Convert to numeric
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop rows with missing values in these columns
df = df.dropna(subset=numeric_cols)

print("Dataset shape after cleaning:", df.shape)

# Create binary target variable
df['high_scorer'] = (df['PTS'] >= 20).astype(int)

# Check class distribution
print(df['high_scorer'].value_counts())

# Feature columns (input variables)
features = [
    'MP',    # Minutes played
    'FGA',   # Field goal attempts
    '3PA',   # 3-point attempts
    'AST',   # Assists
    'TRB',   # Total rebounds
    'TOV'    # Turnovers
]

# Target column
target = 'high_scorer'

# Create X and y
X = df[features]
y = df[target]

print("X shape:", X.shape)
print("y shape:", y.shape)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# Initialize scaler
scaler = StandardScaler()

# Fit on training data and transform both
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize model
log_reg = LogisticRegression(max_iter=1000)

# Train model
log_reg.fit(X_train_scaled, y_train)

# Predictions
y_pred_lr = log_reg.predict(X_test_scaled)

# Evaluation
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_lr))

cm_lr = confusion_matrix(y_test, y_pred_lr)

sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Initialize KNN model
knn = KNeighborsClassifier(n_neighbors=5)

# Train model
knn.fit(X_train_scaled, y_train)

# Predictions
y_pred_knn = knn.predict(X_test_scaled)

# Evaluation
print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_knn))

cm_knn = confusion_matrix(y_test, y_pred_knn)

sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Greens')
plt.title("Confusion Matrix - KNN")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Feature importance from Logistic Regression
feature_importance = pd.DataFrame({
    'Feature': features,
    'Coefficient': log_reg.coef_[0]
}).sort_values(by='Coefficient', ascending=False)

print(feature_importance)
