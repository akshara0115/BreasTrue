import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix

df = pd.read_csv("C:/Users/akshara/Downloads/datasets/brest cancer.csv")
df = df.drop(columns=['id', 'Unnamed: 32'], errors='ignore')
le = LabelEncoder()
df['diagnosis'] = le.fit_transform(df['diagnosis'])
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
models = {
    "Logistic Regression": LogisticRegression(max_iter=10000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(probability=True, kernel='rbf', random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}
results = []
scoring = ['accuracy', 'precision', 'recall', 'f1']
for name, model in models.items():
    cv_results = cross_validate(model, X, y, cv=5, scoring=scoring)
    results.append({
        "Model": name,
        "Accuracy": cv_results['test_accuracy'].mean(),
        "Recall": cv_results['test_recall'].mean(),
        "Precision": cv_results['test_precision'].mean(),
        "F1 Score": cv_results['test_f1'].mean()
    })

comparison_df = pd.DataFrame(results).sort_values(by="Recall", ascending=False)
print(comparison_df)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, (name, model) in enumerate(models.items()):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu', ax=axes[i], cbar=False)
    axes[i].set_title(f"Confusion Matrix: {name}")
    axes[i].set_xlabel("Predicted Label")
    axes[i].set_ylabel("True Label")
    axes[i].set_xticklabels(['Benign', 'Malignant'])
    axes[i].set_yticklabels(['Benign', 'Malignant'])

plt.tight_layout()
plt.show()
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rfe = RFE(estimator=rf, n_features_to_select=5, step=1)
rfe.fit(X, y)
top_5 = X.columns[rfe.support_].tolist()
print(f"Top 5 Features: {top_5}")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
pca_df['diagnosis'] = y.values
pca_df['Label'] = pca_df['diagnosis'].map({1: 'Malignant', 0: 'Benign'})
plt.figure(figsize=(10, 7))
sns.scatterplot(
    data=pca_df, x='PC1', y='PC2', hue='Label', 
    palette={'Malignant': '#e74c3c', 'Benign': '#2ecc71'},
    alpha=0.7, s=60
)
plt.title('PCA: 30 Features Compressed into 2D')
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.1%})')
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.1%})')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
top_5 = ['concave points_mean', 'radius_worst', 'perimeter_worst', 'area_worst', 'concave points_worst']
X_subset = df[top_5]
scaler_lite = StandardScaler()
X_scaled_lite = scaler_lite.fit_transform(X_subset)
model_lite = LogisticRegression(class_weight={0: 1, 1: 10}, random_state=42)
model_lite.fit(X_scaled_lite, y)
joblib.dump(model_lite, 'cancer_model.pkl')
joblib.dump(scaler_lite, 'scaler.pkl')
print("Deployment files (cancer_model.pkl & scaler.pkl) are ready!")
