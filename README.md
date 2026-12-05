# DecodeLabs - Project 2: Data Classification Using AI

## 📌 Overview
This project implements the **K-Nearest Neighbors (KNN)** classification algorithm to predict e-commerce product categories (Chair, Desk, Laptop, etc.) based on order data.

## 📊 The "Accuracy Mirage" & Feature Selection
During the development process, we observed the **Accuracy Mirage** warned about in the training module. 
- **Experiment 1:** Trained on all features (including Payment Method and Referral Source). Result: **5.26% Accuracy**. The model suffered from "noise."
- **Experiment 2 (Final):** Isolated purely numerical features (`Quantity`, `UnitPrice`, `ItemsInCart`, `TotalPrice`). Result: **26.32% Accuracy** (a 5x improvement).

## 📈 The Elbow Method
Using the Elbow Method (Error Rate vs. K Value), we identified the optimal K value:
- The lowest error rate occurs at **K=2** and **K=3** (Error Rate ~0.73).
- Using K=5 resulted in an accuracy of 26.32%.

## 🧠 Skills Demonstrated
- Data Handling (Pandas, handling missing values via Imputer)
- Supervised Learning (KNN)
- Feature Scaling (StandardScaler)
- Model Evaluation (Classification Report, Accuracy, Confusion Matrix concepts)
- Data Visualization (Matplotlib Elbow Curve)

## 🚀 How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the model: `python src/classification_model.py`