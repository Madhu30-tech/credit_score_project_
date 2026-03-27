import pandas as pd
import pickle

model = pickle.load(open("credit_model.pkl", "rb"))
feature_columns = pickle.load(open("columns.pkl", "rb"))

# Example: row 1 from your CSV
candidate = pd.DataFrame([{
    'applicant_id': 0.0, 'gender':0.0, 'age':40.0, 'dependents':2.0,
    'annual_income':1000000.0, 'monthly_expenses':25330.0, 'credit_score':600.0,
    'existing_loans':5.0, 'total_existing_loan_amount':2000000.0, 'outstanding_debt':1982256.0,
    'loan_history':0.0, 'loan_amount_requested':4000000.0, 'loan_term':209.0,
    'interest_rate':4.0, 'loan_type':0.0, 'co-applicant':1.0, 'bank_account_history':8.0,
    'transaction_frequency':20.0, 'default_risk':5.0, 'loan_approval_status':1,
    'marital_status_married':1.0, 'marital_status_single':0.0, 'education_high_school':0.0,
    'education_postgraduate':0.0, 'employment_status_self-employed':0.0,
    'employment_status_unemployed':0.0, 'occupation_type_freelancer':0.0,
    'occupation_type_professional':0.0, 'occupation_type_salaried':0.0,
    'residential_status_own':1.0, 'residential_status_rent':0.0,
    'city/town_suburban':0.0, 'city/town_urban':1.0,
    'loan_purpose_home':1.0, 'loan_purpose_personal':0.0, 'loan_purpose_vehicle':0.0
}])[feature_columns]

prob = model.predict_proba(candidate)[0][1]
prediction = model.predict(candidate)[0]

credit_score = int(700 + prob * 150) if prediction == 1 else int(300 + prob * 399)

print("Predicted:", "Approved" if prediction == 1 else "Rejected")
print("Credit Score:", credit_score)