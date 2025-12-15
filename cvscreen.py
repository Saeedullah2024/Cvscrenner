import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import fitz  

def pdf_to_text(pdf_path):
    text = ""
    doc = fitz.open(pdf_path)

    for page in doc:
        text += page.get_text()

    doc.close()
    return text.lower() #text in lower format
pdf_path = r"E:/resumes/ayan_cv.pdf"
cv_text = pdf_to_text(pdf_path)

job_requirements = {
    "skills": ["python", "machine learning", "sql", "data analysis"],
    "min_experience": 2  
}

# Labeled CV files for training
# 1 = Suitable, 0 = Not Suitable
cv_files = [
    r"E:/resumes/ayan_cv.pdf",
    r"E:/resumes/Bilal_cv.pdf",
    r"E:/resumes/hamza_cv.pdf",
    r"E:/resumes/sarah_cv.pdf",
    r"E:/resumes/zainab_cv.pdf"
]

labels = [1, 0, 0, 1, 1]  # manually label your CVs

#------------FEATURE SELECTION---------------
import re

def extract_features(cv_text, job):
    features = {}
    
    # Years of experience
    exp_matches = re.findall(r'(\d+)\+?\s*years', cv_text.lower())
    years_exp = max([int(x) for x in exp_matches], default=0)
    features['experience'] = years_exp
    features['experience_match'] = min(years_exp / job['min_experience'], 1.0)
    
    # Education level
    edu_level = 0
    if "phd" in cv_text.lower(): edu_level = 3
    elif "master" in cv_text.lower() or "msc" in cv_text.lower(): edu_level = 2
    elif "bachelor" in cv_text.lower() or "bs" in cv_text.lower(): edu_level = 1
    features['education_level'] = edu_level
    features['education_match'] = 1 if edu_level >= 1 else 0
    
    # Skill match
    matched_skills = sum(skill.lower() in cv_text.lower() for skill in job['skills'])
    features['skill_match_ratio'] = matched_skills / len(job['skills'])
    
    return features

def build_dataset(cv_files, labels, job):
    rows = []
    for cv_path, label in zip(cv_files, labels):
        text = pdf_to_text(cv_path)   # PDF → text
        feats = extract_features(text, job)
        feats['label'] = label
        rows.append(feats)
    return pd.DataFrame(rows)

df = build_dataset(cv_files, labels, job_requirements)
print(df)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# Split features and labels
X = df.drop('label', axis=1)
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),        # scales numeric features
    ('rf', RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight='balanced'
    ))
])

# Train model
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(pipeline, 'cv_scanner_model.pkl')

import joblib
import pandas as pd

def predict_cv(cv_path, job, model_path='cv_scanner_model.pkl'):
    
    model = joblib.load(model_path)
    text = pdf_to_text(cv_path)# Extract numeric features
    features = extract_features(text, job)# Convert to DataFrame
    df = pd.DataFrame([features]) # Predict probability
    prob = model.predict_proba(df)[0][1]# Decision
    decision = "SELECTED" if prob >= 0.6 else "REJECTED"
    return prob, decision


score, decision = predict_cv(r"E:\resumes\saeedcvtest.pdf", job_requirements)
print(f"CV Score: {score:.2f} → {decision}")






