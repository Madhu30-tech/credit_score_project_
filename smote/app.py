import numpy as np
import pandas as pd
import pickle
import shap
import sqlite3
import hashlib

from flask import Flask, request, render_template, redirect, url_for, session, flash
from lime.lime_tabular import LimeTabularExplainer

app = Flask(__name__)
app.secret_key = "secret123"

# ==========================
# LOAD MODEL + COLUMNS
# ==========================
model = pickle.load(open("credit_model.pkl", "rb"))
feature_columns = pickle.load(open("columns.pkl", "rb"))

print("Feature columns:", feature_columns)

# ==========================
# FEATURE DEFAULTS
# ==========================
FEATURE_DEFAULTS = {
    'applicant_id': 0.0,
    'gender': 0.0,
    'age': 30.0,
    'dependents': 0.0,
    'annual_income': 50000.0,
    'monthly_expenses': 10000.0,
    'credit_score': 650.0,
    'existing_loans': 0.0,
    'total_existing_loan_amount': 0.0,
    'outstanding_debt': 0.0,
    'loan_history': 1.0,
    'loan_amount_requested': 200000.0,
    'loan_term': 36.0,
    'interest_rate': 10.0,
    'loan_type': 0.0,
    'co-applicant': 0.0,
    'bank_account_history': 5.0,
    'transaction_frequency': 10.0,
    'default_risk': 1.0,
    'marital_status_married': 0.0,
    'marital_status_single': 1.0,
    'education_high_school': 0.0,
    'education_postgraduate': 0.0,
    'employment_status_self-employed': 0.0,
    'employment_status_unemployed': 0.0,
    'occupation_type_freelancer': 0.0,
    'occupation_type_professional': 0.0,
    'occupation_type_salaried': 1.0,
    'residential_status_own': 0.0,
    'residential_status_rent': 1.0,
    'city/town_suburban': 0.0,
    'city/town_urban': 1.0,
    'loan_purpose_home': 0.0,
    'loan_purpose_personal': 1.0,
    'loan_purpose_vehicle': 0.0,
}

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# ==========================
# LIME BACKGROUND DATA
# ==========================
num_rows = 100
num_features = len(feature_columns)

lime_data = np.zeros((num_rows, num_features))

for col, val in FEATURE_DEFAULTS.items():
    if col in feature_columns:
        idx = feature_columns.index(col)
        lime_data[:, idx] = val

key_features = {
    "age": (20, 60),
    "annual_income": (20000, 150000),
    "monthly_expenses": (5000, 50000),
    "credit_score": (300, 850),
    "existing_loans": (0, 5),
    "loan_amount_requested": (50000, 1000000),
    "loan_term": (12, 60),
    "bank_account_history": (1, 15)
}

for feat, (low, high) in key_features.items():
    if feat in feature_columns:
        idx = feature_columns.index(feat)
        lime_data[:, idx] = np.random.randint(low, high + 1, num_rows)

# ==========================
# SHAP + LIME
# ==========================
shap_explainer = shap.TreeExplainer(model)

lime_explainer = LimeTabularExplainer(
    lime_data,
    feature_names=feature_columns,
    mode="classification"
)

# ==========================
# DB INIT
# ==========================
def init_db():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ==========================
# LOGIN / REGISTER
# ==========================
@app.route("/", methods=["GET", "POST"])
def login():
    mode = request.args.get("mode", "login")

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Username and password are required.")
            return render_template("index.html", mode=mode)

        hashed = hash_password(password)
        conn = sqlite3.connect("users.db")
        c = conn.cursor()

        if mode == "register":
            try:
                c.execute("INSERT INTO users VALUES (NULL, ?, ?)", (username, hashed))
                conn.commit()
                flash("Registered successfully. Please log in.")
                return redirect(url_for("login"))
            except:
                flash("Username already exists.")
        else:
            c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, hashed))
            user = c.fetchone()
            if user:
                session["user"] = username
                conn.close()
                return redirect(url_for("home"))
            else:
                flash("Invalid credentials.")

        conn.close()

    return render_template("index.html", mode=mode)

# ==========================
# HOME
# ==========================
@app.route("/home")
def home():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("application.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# ==========================
# MESSAGE FUNCTION
# ==========================
def get_message(feature, value, user_data):
    income = user_data.get("annual_income", 1) or 1
    expense = user_data.get("monthly_expenses", 0)

    if feature == "credit_score":
        return "Low credit score is a major risk factor." if value < 600 else "Good credit score."
    elif feature == "monthly_expenses":
        return "High expenses relative to income." if expense > 0.5 * income else "Expenses are under control."
    elif feature == "annual_income":
        return "Low income reduces approval chance." if value < 30000 else "Stable income."
    elif feature == "loan_amount_requested":
        return "Requested loan is high relative to income." if value > 0.6 * income * 12 else "Loan amount is reasonable."
    elif feature == "existing_loans":
        return "Too many existing loans." if value >= 3 else "Existing loans are manageable."
    elif feature == "loan_term":
        return "Long loan duration increases risk." if value > 60 else "Loan term is acceptable."
    elif feature == "bank_account_history":
        return "Bank account history is too short." if value < 4 else "Banking history is sufficient."
    return f"{feature} is influencing the decision."

# ==========================
# SAFE FLOAT
# ==========================
def get_float(field):
    value = request.form.get(field)
    try:
        return float(value) if value else None
    except:
        return None

# ==========================
# PREDICT
# ==========================
@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return redirect(url_for("login"))

    # Map form field names to model feature names
    raw_input = {
        'age':                        get_float('age'),
        'annual_income':              get_float('income'),
        'monthly_expenses':           get_float('expense'),
        'existing_loans':             get_float('existing_loans'),
        'outstanding_debt':           get_float('debt'),
        'total_existing_loan_amount': get_float('total_existing_loan'),
        'loan_amount_requested':      get_float('loan_amount'),
        'loan_term':                  get_float('loan_term'),
        'bank_account_history':       get_float('bank_history'),
        'co-applicant':               get_float('co_applicant'),
        'loan_type':                  get_float('loan_type'),
        'gender':                     get_float('gender'),
    }

    # Marital status
    marital = request.form.get('marital', '0')
    raw_input['marital_status_married'] = 1.0 if marital == '1' else 0.0
    raw_input['marital_status_single']  = 1.0 if marital == '0' else 0.0

    # House ownership
    house = request.form.get('house', '0')
    raw_input['residential_status_own']  = 1.0 if house == '1' else 0.0
    raw_input['residential_status_rent'] = 1.0 if house == '0' else 0.0

    # Residential type
    residential = request.form.get('residential', '1')
    raw_input['city/town_urban']    = 1.0 if residential == '1' else 0.0
    raw_input['city/town_suburban'] = 0.0

    # Loan purpose
    loan_purpose = request.form.get('loan_purpose', '4')
    raw_input['loan_purpose_home']     = 1.0 if loan_purpose == '1' else 0.0
    raw_input['loan_purpose_vehicle']  = 1.0 if loan_purpose == '2' else 0.0
    raw_input['loan_purpose_personal'] = 1.0 if loan_purpose == '4' else 0.0

    # Education
    education = request.form.get('education', '2')
    raw_input['education_high_school']  = 1.0 if education == '1' else 0.0
    raw_input['education_postgraduate'] = 0.0

    # Only keep fields that were actually filled
    user_data = {k: v for k, v in raw_input.items() if v is not None}

    print("User Input:", user_data)

    # Start from realistic defaults, overlay form values on top
    data = FEATURE_DEFAULTS.copy()
    data.update(user_data)

    df = pd.DataFrame([data])[feature_columns]

    print("Full feature row sent to model:")
    print(df.to_string())

    # MODEL
    prob = model.predict_proba(df)[0][1]
    prediction = model.predict(df)[0]

    print(f"prob={prob:.4f}  prediction={prediction}")

    credit_score = int(300 + prob * 550)
    result = "Loan Approved" if prediction == 1 else "Loan Rejected"

    # ==========================
    # SHAP
    # ==========================
    shap_values = shap_explainer.shap_values(df)

    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    else:
        shap_vals = shap_values

    shap_vals = np.array(shap_vals).flatten()
    shap_lines = []
    max_len = min(len(shap_vals), len(feature_columns))
    sorted_idx = np.argsort(np.abs(shap_vals))[:max_len][::-1]

    for i in sorted_idx:
        if i >= len(feature_columns):
            continue
        feature = feature_columns[i]
        if feature in user_data:
            msg = get_message(feature, user_data[feature], user_data)
            if msg not in shap_lines:
                shap_lines.append("• " + msg)
        if len(shap_lines) == 5:
            break

    # ==========================
    # LIME
    # ==========================
    lime_lines = []

    try:
        explanation = lime_explainer.explain_instance(
            df.values[0],
            model.predict_proba,
            num_features=min(10, len(feature_columns))
        )

        for feat_expr, _ in explanation.as_list():
            fname = None
            for col in feature_columns:
                if col in feat_expr:
                    fname = col
                    break

            if fname and fname in user_data:
                msg = get_message(fname, user_data[fname], user_data)
                if msg not in lime_lines:
                    lime_lines.append("• " + msg)

            if len(lime_lines) == 5:
                break

    except Exception as e:
        print("LIME Error:", e)
        lime_lines.append("• Explanation not available.")

    return render_template(
        "result.html",
        credit_score=credit_score,
        result=result,
        shap_lines=shap_lines,
        lime_lines=lime_lines
    )

# ==========================
# RUN
# ==========================
if __name__ == "__main__":
    app.run(debug=True)