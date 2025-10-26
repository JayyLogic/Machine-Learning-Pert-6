# rf_modeling.py
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
import joblib
import numpy as np

# ================================
# Langkah 1: Load Data
# ================================
df = pd.read_csv("processed_kelulusan.csv")
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# ================================
# Langkah 2: Split Data (Train/Val/Test)
# ================================
try:
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    print("Split sukses:", X_train.shape, X_val.shape, X_test.shape)
except ValueError:
    # fallback kalau data kecil
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    X_val, y_val = X_test, y_test  # val = test (darurat)
    print("Data kecil, pakai train/test saja:", X_train.shape, X_test.shape)

# ================================
# Langkah 3: Pipeline (Preprocessing + Model)
# ================================
num_cols = X_train.select_dtypes(include="number").columns
pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler())
    ]), num_cols)
], remainder='drop')

rf = RandomForestClassifier(
    n_estimators=300,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42
)

pipe = Pipeline([
    ("pre", pre),
    ("clf", rf)
])

pipe.fit(X_train, y_train)

# ================================
# Langkah 4: Validasi Silang (aman untuk dataset kecil)
# ================================
min_class = y_train.value_counts().min()
if min_class >= 5:
    n_splits = 5
elif min_class >= 3:
    n_splits = 3
else:
    n_splits = 2

skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="f1_macro")
print(f"CV F1 macro (train, {n_splits}-fold):", scores.mean(), "+/-", scores.std())

# ================================
# Langkah 5: GridSearch Tuning
# ================================
param = {
    "clf__max_depth": [None, 10, 20],
    "clf__min_samples_split": [2, 5]
}
gs = GridSearchCV(pipe, param_grid=param, cv=skf, scoring="f1_macro", n_jobs=-1)
gs.fit(X_train, y_train)
print("Best params:", gs.best_params_)
best_model = gs.best_estimator_

# ================================
# Langkah 6: Evaluasi di Test Set
# ================================
y_pred = best_model.predict(X_test)
print("F1 (test):", f1_score(y_test, y_pred, average="macro"))
print("Classification report:\n", classification_report(y_test, y_pred, digits=3))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ROC Curve
if hasattr(best_model, "predict_proba"):
    y_prob = best_model.predict_proba(X_test)[:, 1]
    try:
        auc = roc_auc_score(y_test, y_prob)
        print("ROC-AUC (test):", auc)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.figure()
        plt.plot(fpr, tpr)
        plt.xlabel("FPR"); plt.ylabel("TPR")
        plt.title("ROC Curve (Test)")
        plt.show()
    except:
        pass

# ================================
# Langkah 7: Feature Importance
# ================================
try:
    importances = best_model.named_steps["clf"].feature_importances_
    feat_names = best_model.named_steps["pre"].get_feature_names_out()
    top = sorted(zip(feat_names, importances), key=lambda x: x[1], reverse=True)
    print("Top features:")
    for name, val in top:
        print(f"{name}: {val:.4f}")
except Exception as e:
    print("Feature importance error:", e)

# ================================
# Langkah 8: Simpan Model
# ================================
joblib.dump(best_model, "rf_model.pkl")
print("Model disimpan sebagai rf_model.pkl")

# ================================
# Langkah 9: Cek Inference
# ================================
mdl = joblib.load("rf_model.pkl")
sample = pd.DataFrame([{
    "IPK": 3.4,
    "Jumlah_Absensi": 4,
    "Waktu_Belajar_Jam": 7,
    "Rasio_Absensi": 4/14,
    "IPK_x_Study": 3.4*7
}])
print("Prediksi sample:", int(mdl.predict(sample)[0]))