import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("cleaned_full_dataset.csv")

X = df.drop(columns=["loan_approval_status"])
y = df["loan_approval_status"]   # 1 = approved, 0 = rejected

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_smote, y_train_smote)

# save model & metadata for Flask
pickle.dump(rf_model, open("credit_model.pkl", "wb"))
pickle.dump(X_train_smote.values, open("lime_train.pkl", "wb"))
pickle.dump(X_train_smote.columns.tolist(), open("columns.pkl", "wb"))
pickle.dump(sorted(list(set(y_train_smote))), open("class_names.pkl", "wb"))