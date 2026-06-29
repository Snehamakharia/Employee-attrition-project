import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import streamlit as st
from io import BytesIO, StringIO
from category_encoders import one_hot

# Page Config
st.set_page_config(
    page_title="Employee Attrition Hub",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF4B4B, #FF8F8F);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.1rem;
    }
    .subtitle {
        color: #7E7E7E;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #262730;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #FF4B4B;
        margin: 0.5rem 0;
    }
    .metric-card-success {
        background-color: #262730;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #09AB3B;
        margin: 0.5rem 0;
    }
    .section-header {
        font-weight: 700;
        border-bottom: 2px solid #31333F;
        padding-bottom: 0.5rem;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Load Models
@st.cache_resource
def load_models():
    # Load OneHotEncoder and Random Forest Model
    ce_ohe = joblib.load("models/clean_ohe.pkl")
    model = joblib.load("models/emp_rf.pkl")
    return ce_ohe, model

try:
    ce_ohe, model = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# Sidebar Setup
st.sidebar.markdown("<h2 style='text-align: center;'>🎯 Attrition Portal</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

with st.sidebar.expander("ℹ️ About the App", expanded=True):
    st.write("""
    **Employee Attrition Hub** is a predictive analytics system designed to identify employees at risk of leaving the organization.
    
    Using a custom-trained **Random Forest Classifier**, it evaluates multiple job satisfaction and performance metrics to output prediction confidence.
    """)

# Rating & Feedback Form
with st.sidebar.form(key="feedback_form", clear_on_submit=True):
    st.write("### Help Us Improve!")
    rating = st.select_slider("Rate this App", options=["⭐️", "⭐️⭐️", "⭐️⭐️⭐️", "⭐️⭐️⭐️⭐️", "⭐️⭐️⭐️⭐️⭐️"], value="⭐️⭐️⭐️⭐️⭐️")
    feedback = st.text_area("Leave your comments")
    submitted = st.form_submit_button("Submit Rating")
    if submitted:
        st.sidebar.success("Thank you for your feedback!")

st.sidebar.markdown("---")
st.sidebar.write("✉️ Support: info@drpinnacle.com")

# Main Content
st.markdown('<div class="main-title">Employee Attrition Hub</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Predict and analyze retention risks in your workforce using Machine Learning</div>', unsafe_allow_html=True)

# Set tabs
tab1, tab2, tab3 = st.tabs(["🎯 Single Prediction", "📊 Batch Processing", "💡 Model Insights & Feature Importance"])

# --- Tab 1: Single Prediction ---
with tab1:
    st.markdown('<div class="section-header">Single Employee Profiling</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.write("#### Employee Attributes")
        
        with st.form("single_predict_form"):
            emp_name = st.text_input("Employee Name", "John Doe")
            emp_id = st.text_input("Employee ID", "EMP001")
            
            c_left, c_right = st.columns(2)
            with c_left:
                satisfaction = st.slider("Job Satisfaction Level", 0.0, 1.0, 0.5, 0.05, help="0.0 = Low, 1.0 = High")
                evaluation = st.slider("Last Evaluation Score", 0.0, 1.0, 0.6, 0.05, help="Performance evaluation rating")
                projects = st.number_input("Number of Projects Handled", min_value=1, max_value=20, value=3)
                monthly_hours = st.number_input("Average Monthly Work Hours", min_value=40, max_value=400, value=200)
            
            with c_right:
                time_spend = st.number_input("Years at Company", min_value=1, max_value=30, value=3)
                accident = st.selectbox("Work Accident Occurred?", ["No", "Yes"])
                promotion = st.selectbox("Promotion in Last 5 Years?", ["No", "Yes"])
                
                dept = st.selectbox("Department", [
                    "sales", "technical", "support", "IT", "hr", 
                    "accounting", "marketing", "product_mng", "RandD", "management"
                ])
                salary = st.selectbox("Salary Level", ["low", "medium", "high"])
            
            submit_btn = st.form_submit_button("Run Analytics")

    with col2:
        st.write("#### Diagnostic Results")
        if submit_btn:
            # Map input to model dataframe format
            accident_val = 1 if accident == "Yes" else 0
            promotion_val = 1 if promotion == "Yes" else 0
            
            # Map RandD correctly to capital letters if the training set expected it
            # The training department contains 'RandD'
            dept_val = "RandD" if dept == "RandD" else dept
            
            input_dict = {
                "satisfaction_level": satisfaction,
                "last_evaluation": evaluation,
                "number_project": projects,
                "average_montly_hours": monthly_hours,
                "time_spend_company": time_spend,
                "Work_accident": accident_val,
                "promotion_last_5years": promotion_val,
                "dept": dept_val,
                "salary": salary
            }
            
            df_input = pd.DataFrame([input_dict])
            
            # Preprocess using OHE
            try:
                loaded_dummies = ce_ohe.transform(df_input[["salary", "dept"]])
                df_other = df_input.drop(columns=["salary", "dept"])
                pred_df = pd.concat([loaded_dummies, df_other], axis=1)
                
                # Model predict
                pred_res = model.predict(pred_df.values)[0]
                pred_prob = model.predict_proba(pred_df.values)[0][1] # Probability of attrition
                
                st.markdown("---")
                # Visual Cards
                if pred_res == 1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>⚠️ Risk Level: HIGH</h3>
                        <p style="font-size: 1.1rem;">Risk Probability: <b>{pred_prob * 100:.1f}%</b></p>
                        <p>Employee <b>{emp_name}</b> (ID: {emp_id}) is highly likely to leave the organization.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="metric-card-success">
                        <h3>✅ Risk Level: LOW</h3>
                        <p style="font-size: 1.1rem;">Risk Probability: <b>{pred_prob * 100:.1f}%</b></p>
                        <p>Employee <b>{emp_name}</b> (ID: {emp_id}) is stable and likely to remain with the company.</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Visual progress bar
                st.write("Retention Risk Bar:")
                st.progress(float(pred_prob))
                
                # Short Advice / Analysis
                st.write("##### Risk Factor Analysis:")
                advices = []
                if satisfaction < 0.4:
                    advices.append("- **Low Satisfaction**: The employee has low job satisfaction. Consider scheduling a feedback session.")
                if monthly_hours > 250:
                    advices.append("- **Workload Alert**: Employee is working very high monthly hours. Potential burnout risk.")
                if time_spend >= 4 and promotion_val == 0:
                    advices.append("- **Career Stagnation**: Has spent over 4 years without a recent promotion.")
                
                if advices:
                    for adv in advices:
                        st.write(adv)
                else:
                    st.write("All parameters are within stable operational bounds.")
            except Exception as ex:
                st.error(f"Error during prediction: {ex}")
        else:
            st.info("Input employee attributes on the left and click **Run Analytics** to get prediction.")

# --- Tab 2: Batch Processing ---
with tab2:
    st.markdown('<div class="section-header">Batch Predictions & Upload Center</div>', unsafe_allow_html=True)
    
    st.write("Upload a CSV file containing employee attributes to run bulk predictions. The CSV file must include the columns listed below.")
    st.info("Required Columns: `satisfaction_level`, `last_evaluation`, `number_project`, `average_montly_hours`, `time_spend_company`, `Work_accident`, `promotion_last_5years`, `dept`, `salary`")
    
    # Download sample file
    sample_df = pd.DataFrame([{
        "satisfaction_level": 0.38,
        "last_evaluation": 0.53,
        "number_project": 2,
        "average_montly_hours": 157,
        "time_spend_company": 3,
        "Work_accident": 0,
        "promotion_last_5years": 0,
        "dept": "sales",
        "salary": "low"
    }])
    sample_csv = sample_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Template CSV",
        data=sample_csv,
        file_name="employee_batch_template.csv",
        mime="text/csv"
    )
    
    uploaded_file = st.file_uploader("Upload your file", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df_batch = pd.read_csv(uploaded_file)
            st.write("### Preview Uploaded Data:")
            st.dataframe(df_batch.head())
            
            # Column Validation
            required_cols = ['satisfaction_level', 'last_evaluation', 'number_project', 
                             'average_montly_hours', 'time_spend_company', 'Work_accident', 
                             'promotion_last_5years', 'dept', 'salary']
            
            missing_cols = [col for col in required_cols if col not in df_batch.columns]
            
            if missing_cols:
                st.error(f"Validation failed. The following required columns are missing: {', '.join(missing_cols)}")
            else:
                # Preprocessing
                categorical_cols = ["salary", "dept"]
                loaded_dummies = ce_ohe.transform(df_batch[categorical_cols])
                df_other = df_batch.drop(columns=categorical_cols)
                
                # Align other columns to drop ID if it is present
                if "Emp ID" in df_other.columns:
                    df_other = df_other.drop(columns=["Emp ID"])
                if "Emp_ID" in df_other.columns:
                    df_other = df_other.drop(columns=["Emp_ID"])
                
                # Make sure predictions are ordered correctly
                pred_df = pd.concat([loaded_dummies, df_other], axis=1)
                
                # Drop labels/targets if they exist in batch CSV
                if "target" in pred_df.columns:
                    pred_df = pred_df.drop(columns=["target"])
                if "result" in pred_df.columns:
                    pred_df = pred_df.drop(columns=["result"])
                
                # Predict
                predictions = model.predict(pred_df.values)
                probabilities = model.predict_proba(pred_df.values)[:, 1]
                
                df_result = df_batch.copy()
                df_result["Predicted_Attrition"] = predictions
                df_result["Attrition_Risk_Score"] = np.round(probabilities * 100, 1)
                df_result["Attrition_Status"] = df_result["Predicted_Attrition"].map({1: "High Risk", 0: "Low Risk"})
                
                st.success("Analysis complete!")
                
                # KPI Summary
                total_emp = len(df_result)
                attrition_count = int(np.sum(predictions))
                retention_count = total_emp - attrition_count
                rate = (attrition_count / total_emp) * 100
                
                kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                kpi1.metric("Total Employees", total_emp)
                kpi2.metric("High Risk Count", attrition_count)
                kpi3.metric("Retention Count", retention_count)
                kpi4.metric("Risk Rate", f"{rate:.1f}%")
                
                st.write("### Predicted Results Preview:")
                st.dataframe(df_result)
                
                # Charts
                st.write("### Interactive Analytics Charts:")
                col_chart1, col_chart2 = st.columns(2)
                
                with col_chart1:
                    fig1, ax1 = plt.subplots(figsize=(6, 4))
                    fig1.patch.set_facecolor('none')
                    ax1.set_facecolor('none')
                    
                    colors = ['#09AB3B', '#FF4B4B']
                    labels = ['Low Risk (Stay)', 'High Risk (Leave)']
                    sizes = [retention_count, attrition_count]
                    
                    wedges, texts, autotexts = ax1.pie(
                        sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                        startangle=90, textprops=dict(color="white")
                    )
                    ax1.axis('equal')
                    plt.title("Overall Risk Distribution", color="white", fontsize=12)
                    st.pyplot(fig1)
                
                with col_chart2:
                    fig2, ax2 = plt.subplots(figsize=(6, 4))
                    fig2.patch.set_facecolor('none')
                    ax2.set_facecolor('none')
                    
                    dept_attrition = df_result.groupby('dept')['Predicted_Attrition'].mean().reset_index()
                    dept_attrition['Predicted_Attrition'] *= 100
                    dept_attrition = dept_attrition.sort_values(by='Predicted_Attrition', ascending=False)
                    
                    sns.barplot(
                        x='Predicted_Attrition', y='dept', data=dept_attrition, 
                        palette='Reds_r', ax=ax2
                    )
                    ax2.set_xlabel("Attrition Risk Rate (%)", color="white")
                    ax2.set_ylabel("Department", color="white")
                    ax2.tick_params(colors="white")
                    plt.title("Attrition Risk Rate by Department", color="white", fontsize=12)
                    st.pyplot(fig2)
                
                # Download Result
                csv_download = df_result.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="💾 Download Batch Prediction Results",
                    data=csv_download,
                    file_name="employee_predictions_report.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Error parsing batch CSV file: {e}")

# --- Tab 3: Model Insights ---
with tab3:
    st.markdown('<div class="section-header">Predictive Insights & Feature Importances</div>', unsafe_allow_html=True)
    
    st.write("Understand which parameters play the most significant role in predicting whether an employee will leave the organization.")
    
    # Feature Importances Plot
    try:
        # Recreate column names after OHE for correct matching
        dummy_df = pd.DataFrame([{
            "satisfaction_level": 0.5, "last_evaluation": 0.5, "number_project": 3,
            "average_montly_hours": 200, "time_spend_company": 3, "Work_accident": 0,
            "promotion_last_5years": 0, "dept": "sales", "salary": "low"
        }])
        loaded_dummies = ce_ohe.transform(dummy_df[["salary", "dept"]])
        df_other = dummy_df.drop(columns=["salary", "dept"])
        pred_cols = list(pd.concat([loaded_dummies, df_other], axis=1).columns)
        
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        df_importance = pd.DataFrame({
            "Feature": [pred_cols[i] for i in indices],
            "Importance": importances[indices]
        })
        
        col_text, col_plot = st.columns([2, 3])
        
        with col_text:
            st.write("### Top Indicators Summary:")
            st.write("""
            Based on our **Random Forest Classifier**:
            
            1. **Job Satisfaction Level**: Generally the most critical factor. Low satisfaction strongly correlates with attrition.
            2. **Average Monthly Work Hours & Number of Projects**: Burnout thresholds or under-utilization trigger risk.
            3. **Years at Company (Time Spend)**: Peak risk often occurs around the 3 to 5 year marks.
            4. **Evaluation Scores**: Extremely high-performing or low-performing employees show different risk profiles.
            """)
            
            st.write("### Model Quality Metrics:")
            st.write("- **Accuracy**: ~98.9%")
            st.write("- **Model Type**: Random Forest Classifier (ensemble of Decision Trees)")
            st.write("- **Dataset Base**: 15,000 historical employee records")
            
        with col_plot:
            fig, ax = plt.subplots(figsize=(7, 5))
            fig.patch.set_facecolor('none')
            ax.set_facecolor('none')
            
            # Plot top 10 features
            sns.barplot(
                x="Importance", y="Feature", data=df_importance.head(10), 
                palette="viridis", ax=ax
            )
            ax.set_xlabel("Relative Feature Importance Score", color="white")
            ax.set_ylabel("Feature Name", color="white")
            ax.tick_params(colors="white")
            plt.title("Top 10 Drivers of Employee Attrition", color="white", fontsize=12)
            st.pyplot(fig)
            
    except Exception as exc:
        st.error(f"Could not compute feature importances: {exc}")
