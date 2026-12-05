import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# 1. LOAD DATA
# ==========================================
print("Libraries loaded successfully!")

# Robustly find the data file
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / 'data' / 'raw_data.csv'
print(f"Looking for data at: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
print("\n--- Original Data Head ---")
print(df.head())

# ==========================================
# 2. CLEAN & ENCODE (Numerical Features Only)
# ==========================================
# Drop useless columns for prediction
df_clean = df.drop(columns=['OrderID', 'CustomerID', 'TrackingNumber', 'Address', 'Date'])

# Separate Features (X) and Target (y)
# OPTION 1 FIX: Only select features that actually correlate with the product
X = df_clean[['Quantity', 'UnitPrice', 'ItemsInCart', 'TotalPrice']]
y = df_clean['Product']

# Encode Target (Product) into numbers
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)
print(f"\nTarget Classes: {le_target.classes_}")

# Since X is now purely numerical, we skip One-Hot Encoding entirely!
X_encoded = X.copy()

# FORCE ALL COLUMNS TO NUMERIC (safety net)
X_encoded = X_encoded.apply(pd.to_numeric, errors='coerce')

# Impute any remaining NaN values with the median
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X_encoded)
X_encoded = pd.DataFrame(X_imputed, columns=X_encoded.columns)

print(f"Number of Features: {X_encoded.shape[1]}")
print(f"Any NaN left? {X_encoded.isnull().sum().sum()}")

# ==========================================
# 3. FEATURE SCALING
# ==========================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_encoded)

# ==========================================
# 4. TRAIN-TEST SPLIT
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, 
    y_encoded, 
    test_size=0.20, 
    random_state=42,
    stratify=y_encoded
)

print(f"\nTraining set: {len(X_train)} samples")
print(f"Testing set: {len(X_test)} samples")
print("\n✅ Data Pipeline Complete!")

# ==========================================
# 5. THE ALGORITHM: K-NEAREST NEIGHBORS
# ==========================================
print("\n--- Training KNN Model (K=5) ---")

# 1. Instantiate
knn = KNeighborsClassifier(n_neighbors=5)

# 2. Fit
knn.fit(X_train, y_train)

# 3. Predict
y_pred = knn.predict(X_test)

# Output Validation
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=le_target.classes_, zero_division=0))

# ==========================================
# 6. TUNING THE ENGINE: THE ELBOW METHOD
# ==========================================
print("\n--- Calculating Error Rate for K=1 to 20 ---")

error_rate = []

# Test K values from 1 to 20
for i in range(1, 21):
    knn_i = KNeighborsClassifier(n_neighbors=i)
    knn_i.fit(X_train, y_train)
    pred_i = knn_i.predict(X_test)
    # Error rate = 1 - accuracy
    error_rate.append(np.mean(pred_i != y_test))

# Plotting the Elbow Curve
plt.figure(figsize=(10, 6))
plt.plot(range(1, 21), error_rate, color='blue', linestyle='dashed', marker='o',
         markerfacecolor='red', markersize=8)
plt.title('Error Rate vs. K Value (The Elbow Method)')
plt.xlabel('K Value')
plt.ylabel('Error Rate')
plt.grid(True)
print("Opening Elbow Method graph... (Close the graph window to finish the script)")
plt.show()