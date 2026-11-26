# # ==========================================
# # Step 1: Import Required Libraries
# # ==========================================
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns

# from sklearn.datasets import load_iris
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler, label_binarize
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import (
#     accuracy_score, 
#     precision_score, 
#     recall_score, 
#     f1_score, 
#     confusion_matrix, 
#     classification_report,
#     roc_curve, 
#     auc
# )

# # Suppress warnings for clean output
# import warnings
# warnings.filterwarnings('ignore')

# # Inline plotting configuration
# %matplotlib inline
# sns.set_theme(style="whitegrid")

# # ==========================================
# # Step 2: Load, Visualize, and Explore the Dataset
# # ==========================================
# print("--- Step 2: Exploring Dataset ---")
# iris = load_iris()
# df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
# df['target'] = iris.target
# df['species'] = df['target'].map({0: iris.target_names[0], 
#                                    1: iris.target_names[1], 
#                                    2: iris.target_names[2]})

# print(df.head())
# print("\nDataset Summary Statistics:")
# print(df.describe())

# # Exploratory Visualizations
# plt.figure(figsize=(10, 6))
# sns.pairplot(df, hue='species', palette='viridis')
# plt.suptitle("Pairplot of Iris Features", y=1.02)
# plt.show()

# # Correlation Heatmap
# plt.figure(figsize=(8, 6))
# sns.heatmap(df.iloc[:, :-2].corr(), annot=True, cmap='coolwarm', fmt=".2f")
# plt.title("Feature Correlation Heatmap")
# plt.show()

# # ==========================================
# # Step 3: Clean the Data (Check for Nulls & Encoding)
# # ==========================================
# print("\n--- Step 3: Data Cleaning ---")
# print("Number of null values in the dataset:", df.isnull().sum().sum())
# # Note: The target is already numerically encoded (0, 1, 2). 
# # If categorical text columns existed, we would encode them here.

# # ==========================================
# # Step 4: Deal with Outliers (Boxplot Analysis)
# # ==========================================
# print("\n--- Step 4: Checking for Outliers ---")
# plt.figure(figsize=(10, 5))
# sns.boxplot(data=df.iloc[:, :-2])
# plt.title("Boxplot of Iris Features to Detect Outliers")
# plt.show()

# # ==========================================
# # Step 5: Define Variables and Train-Test Split
# # ==========================================
# print("\n--- Step 5: Train-Test Split ---")
# X = df.iloc[:, :-2]  # Features
# y = df['target']     # Target variable

# # Splitting data into 80% training and 20% testing sets
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# # Feature Scaling for optimal Logistic Regression convergence
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# # ==========================================
# # Step 6: Fit the Logistic Regression Model
# # ==========================================
# print("\n--- Step 6: Model Training ---")
# model = LogisticRegression(max_iter=200)
# model.fit(X_train_scaled, y_train)

# print("Model Intercepts (b0):", model.intercept_)
# print("Model Coefficients (b1): \n", model.coef_)

# # ==========================================
# # Step 7: Make Predictions on Test Data
# # ==========================================
# print("\n--- Step 7: Making Predictions ---")
# y_pred = model.predict(X_test_scaled)
# y_prob = model.predict_proba(X_test_scaled)

# # ==========================================
# # Step 8: Evaluate Model Performance (Metrics)
# # ==========================================
# print("\n--- Step 8: Model Evaluation Metrics ---")
# accuracy = accuracy_score(y_test, y_pred)
# precision = precision_score(y_test, y_pred, average='weighted')
# recall = recall_score(y_test, y_pred, average='weighted')
# f1 = f1_score(y_test, y_pred, average='weighted')

# print(f"Accuracy  : {accuracy:.4f}")
# print(f"Precision : {precision:.4f}")
# print(f"Recall    : {recall:.4f}")
# print(f"F1-Score  : {f1:.4f}")

# print("\nClassification Report:")
# print(classification_report(y_test, y_pred, target_names=iris.target_names))

# # Confusion Matrix Visualization
# conf_matrix = confusion_matrix(y_test, y_pred)
# plt.figure(figsize=(7, 5))
# sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
#             xticklabels=iris.target_names, yticklabels=iris.target_names)
# plt.xlabel("Predicted Label")
# plt.ylabel("Actual Label")
# plt.title("Confusion Matrix for Iris Classification")
# plt.show()

# # ==========================================
# # Step 9: ROC Curve Visualization (Multi-class)
# # ==========================================
# print("\n--- Step 9: ROC Curve Generation ---")
# # Binarize labels for multi-class ROC curve plotting
# y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
# n_classes = y_test_bin.shape[1]

# plt.figure(figsize=(8, 6))
# colors = ['orange', 'green', 'blue']
# for i in range(n_classes):
#     fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
#     roc_auc = auc(fpr, tpr)
#     plt.plot(fpr, tpr, color=colors[i], lw=2,
#              label=f'ROC curve of class {iris.target_names[i]} (area = {roc_auc:.2f})')

# plt.plot([0, 1], [0, 1], 'k--', lw=2)
# plt.xlim([0.0, 1.0])
# plt.ylim([0.0, 1.05])
# plt.xlabel('False Positive Rate')
# plt.ylabel('True Positive Rate')
# plt.title('Receiver Operating Characteristic (ROC) - Multi-class')
# plt.legend(loc="lower right")
# plt.show()