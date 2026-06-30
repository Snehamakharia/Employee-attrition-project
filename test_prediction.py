import sys
import pandas as pd
import joblib
from category_encoders import one_hot

def test_pipeline():
    print("Starting tests...")
    
    # 1. Load models
    print("Loading models...")
    try:
        ce_ohe = joblib.load("models/clean_ohe.pkl")
        model = joblib.load("models/emp_rf.pkl")
    except Exception as e:
        print(f"FAILED to load models: {e}")
        sys.exit(1)
        
    # 2. Mock a test input matching sample data
    print("Mocking sample input data...")
    test_dict = {
        "satisfaction_level": 0.50,
        "last_evaluation": 0.60,
        "number_project": 3,
        "average_montly_hours": 200,
        "time_spend_company": 3,
        "Work_accident": 0,
        "promotion_last_5years": 0,
        "dept": "sales",
        "salary": "low"
    }
    
    df_test = pd.DataFrame([test_dict])
    
    # 3. Test OHE transformation
    print("Testing One-Hot Encoder...")
    try:
        loaded_dummies = ce_ohe.transform(df_test[["salary", "dept"]])
        df_other = df_test.drop(columns=["salary", "dept"])
        pred_df = pd.concat([loaded_dummies, df_other], axis=1)
    except Exception as e:
        print(f"FAILED to encode features: {e}")
        sys.exit(1)
        
    # 4. Test prediction
    print("Testing Model Predict...")
    try:
        pred_res = model.predict(pred_df.values)
        pred_prob = model.predict_proba(pred_df.values)
        
        print(f"Prediction result: {pred_res[0]}")
        print(f"Attrition probability: {pred_prob[0][1]:.4f}")
        assert pred_res[0] in [0, 1], "Prediction should be 0 or 1"
        assert 0.0 <= pred_prob[0][1] <= 1.0, "Probability should be between 0 and 1"
    except AssertionError as e:
        print(f"Assertion failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Prediction failed: {e}")
        sys.exit(1)
        
    print("ALL TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    test_pipeline()
