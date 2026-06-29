import pandas as pd
import numpy as np
import joblib
from category_encoders import one_hot
from sklearn.ensemble import RandomForestClassifier

def main():
    print("Loading datasets...")
    df_left = pd.read_csv("data/employee_who_left.csv")
    df_emp = pd.read_csv("data/existing_employee.csv")
    
    df_left["target"] = 1
    df_emp["target"] = 0
    
    print("Concatenating and cleaning data...")
    final_df = pd.concat([df_left, df_emp], ignore_index=True)
    final_df = final_df.drop(columns=["Emp ID"], errors="ignore")
    
    # Shuffle dataframe
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    categorical_cols = ["salary", "dept"]
    
    print("Fitting OneHotEncoder...")
    ohe = one_hot.OneHotEncoder(use_cat_names=True, cols=categorical_cols)
    data_hot_encoded = ohe.fit_transform(final_df[categorical_cols])
    data_other_cols = final_df.drop(columns=categorical_cols)
    
    X = pd.concat([data_hot_encoded, data_other_cols], axis=1).drop(columns=["target"])
    y = final_df["target"]
    
    print("Training RandomForest Classifier...")
    rf_model = RandomForestClassifier(random_state=42)
    rf_model.fit(X.values, y)
    
    print("Saving models to models/ directory...")
    joblib.dump(ohe, "models/clean_ohe.pkl")
    joblib.dump(rf_model, "models/emp_rf.pkl")
    print("Models retrained and saved successfully!")

if __name__ == "__main__":
    main()
