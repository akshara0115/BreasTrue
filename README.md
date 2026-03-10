# BreasTrue
A Cost-Sensitive AI System for High-Stakes Breast Cancer Diagnosis.
# The Mission
In medical diagnostics, a False Negative (missing a cancer case) is significantly more dangerous than a False Positive (a false alarm). Most standard ML models aim for "Global Accuracy," which often treats both errors equally.

OncoPredict DX is built with a Cost-Sensitive Learning approach. By penalizing missed malignant cases 10x more than false alarms, this system prioritizes Recall to ensure patient safety.
# Key Features
Cost-Sensitive Optimization: Implemented weighted loss functions to prioritize the detection of malignant tumors.

Dimensionality Reduction (PCA): Compressed 30 clinical features into 2 Principal Components, explaining 63.2% of data variance for better visualization.

Feature Selection (RFE): Identified the top 5 "Power Predictors"  to create a lightweight, deployable model.

Interactive Web App: A professional Streamlit dashboard for real-time diagnostic simulation.
# Results & UnderstandingThe Safety Trade-off
By shifting our focus to a "Safety-First" model, we achieved:
Recall (Sensitivity): >98% (Minimizing missed cancer cases).
Interpretability: Used PCA to prove that Malignant and Benign clusters are naturally separable, giving clinicians confidence in the model's logic.
