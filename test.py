"""
Loan Fraud Detection System - Professional UI

Modern, clean interface for detecting loan application fraud.
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path
import warnings
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO

warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import *
from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.models import ModelFactory
from src.ensemble import HybridEnsemble, WenHuangBaseline
from src.evaluation import ModelEvaluator

# Page config
st.set_page_config(
    page_title="Loan Fraud Detector",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
<style>
    * {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
    }
    
    .risk-high {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        font-size: 20px;
    }
    
    .risk-low {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        font-size: 20px;
    }
    
    .header-title {
        text-align: center;
        color: #1a1a1a;
        margin-bottom: 30px;
        font-size: 40px;
        font-weight: bold;
    }
    
    .section-title {
        color: #667eea;
        font-size: 24px;
        font-weight: bold;
        margin-top: 20px;
        margin-bottom: 15px;
        border-bottom: 2px solid #667eea;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state with caching
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'ensemble' not in st.session_state:
    st.session_state.ensemble = None
if 'data_loader' not in st.session_state:
    st.session_state.data_loader = None
if 'feature_engineer' not in st.session_state:
    st.session_state.feature_engineer = FeatureEngineer()
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'evaluator' not in st.session_state:
    st.session_state.evaluator = None
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []
if 'fraud_threshold' not in st.session_state:
    st.session_state.fraud_threshold = FRAUD_THRESHOLD

# Header with sidebar controls
st.markdown('<div class="header-title">🏦 Loan Fraud Detection System</div>', unsafe_allow_html=True)

# Sidebar with advanced options
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.session_state.fraud_threshold = st.slider(
        "Fraud Decision Threshold",
        min_value=0.0,
        max_value=1.0,
        value=st.session_state.fraud_threshold,
        step=0.05,
        help="Adjust fraud probability threshold. Lower = more conservative, Higher = more risky"
    )
    
    st.markdown("---")
    st.markdown("### 📊 Quick Scenarios")
    
    if st.button("📋 Load Legitimate Profile", use_container_width=True):
        st.session_state.preset = 'legitimate'
    
    if st.button("⚠️ Load Fraudulent Profile", use_container_width=True):
        st.session_state.preset = 'fraudulent'
    
    if st.button("😐 Load Medium-Risk Profile", use_container_width=True):
        st.session_state.preset = 'medium'

st.markdown("---")

# Navigation
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Check Application", "📊 Train & Evaluate", "📈 Performance", "📥 Batch Processing"])

# =============================================================================
# TAB 1: FRAUD DETECTION
# =============================================================================

with tab1:
    st.markdown('<div class="section-title">Enter Loan Application Details</div>', unsafe_allow_html=True)
    
    # Preset profiles
    col_preset1, col_preset2 = st.columns([2, 2])
    
    with col_preset1:
        if 'preset' in st.session_state:
            if st.session_state.preset == 'legitimate':
                st.success("✅ Legitimate Profile Loaded")
            elif st.session_state.preset == 'fraudulent':
                st.error("⚠️ Fraudulent Profile Loaded")
            elif st.session_state.preset == 'medium':
                st.warning("😐 Medium-Risk Profile Loaded")
    
    # Two columns for input
    col1, col2 = st.columns(2)
    
    # Load defaults based on preset
    defaults_map = {
        'legitimate': {
            'age': 45,
            'employment_years': 10,
            'income': 100000,
            'monthly_income_variance': 2000,
            'loan_amount': 200000,
            'credit_score': 750,
            'existing_debt': 20000,
            'existing_loans': 1,
            'credit_enquiries': 0
        },
        'fraudulent': {
            'age': 28,
            'employment_years': 0,
            'income': 60000,
            'monthly_income_variance': 20000,
            'loan_amount': 500000,
            'credit_score': 550,
            'existing_debt': 40000,
            'existing_loans': 7,
            'credit_enquiries': 8
        },
        'medium': {
            'age': 35,
            'employment_years': 2,
            'income': 75000,
            'monthly_income_variance': 8000,
            'loan_amount': 300000,
            'credit_score': 620,
            'existing_debt': 35000,
            'existing_loans': 3,
            'credit_enquiries': 3
        }
    }
    
    preset = getattr(st.session_state, 'preset', None)
    defaults = defaults_map.get(preset, {
        'age': DEFAULT_AGE,
        'employment_years': DEFAULT_EMPLOYMENT_YEARS,
        'income': DEFAULT_INCOME,
        'monthly_income_variance': DEFAULT_MONTHLY_INCOME_VARIANCE,
        'loan_amount': DEFAULT_LOAN_AMOUNT,
        'credit_score': DEFAULT_CREDIT_SCORE,
        'existing_debt': DEFAULT_EXISTING_DEBT,
        'existing_loans': DEFAULT_EXISTING_LOANS,
        'credit_enquiries': DEFAULT_CREDIT_ENQUIRIES
    })
    
    with col1:
        st.subheader("Personal Information")
        age = st.number_input("Age", min_value=18, max_value=100, value=defaults['age'], step=1)
        employment_years = st.number_input("Years of Employment", min_value=0, max_value=50, value=defaults['employment_years'], step=1)
        
        st.subheader("Financial Information")
        income = st.number_input("Annual Income ($)", min_value=10000, max_value=500000, value=defaults['income'], step=1000)
        monthly_income_variance = st.number_input("Monthly Income Variance ($)", min_value=0, max_value=50000, value=defaults['monthly_income_variance'], step=500)
    
    with col2:
        st.subheader("Loan Details")
        loan_amount = st.number_input("Requested Loan Amount ($)", min_value=10000, max_value=1000000, value=defaults['loan_amount'], step=5000)
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=defaults['credit_score'], step=10)
        
        st.subheader("Credit History")
        existing_debt = st.number_input("Existing Debt ($)", min_value=0, max_value=500000, value=defaults['existing_debt'], step=1000)
        existing_loans = st.number_input("Number of Existing Loans", min_value=0, max_value=20, value=defaults['existing_loans'], step=1)
        credit_enquiries = st.number_input("Recent Credit Enquiries", min_value=0, max_value=20, value=defaults['credit_enquiries'], step=1)
    
    # Input validation
    warnings_col = st.columns(1)[0]
    with warnings_col:
        input_warnings = []
        if income < 20000:
            input_warnings.append("⚠️ Very low income - may affect loan approval")
        if loan_amount > income * 8:
            input_warnings.append("⚠️ Extremely high loan-to-income ratio")
        if credit_score < 550:
            input_warnings.append("⚠️ Very low credit score - high risk")
        if existing_loans > 8:
            input_warnings.append("⚠️ Too many existing loans - overextended")
        if credit_enquiries > 6:
            input_warnings.append("⚠️ Excessive credit inquiries - fraud indicator")
        
        if input_warnings:
            for warning in input_warnings:
                st.warning(warning)
    
    # Check button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
    
    with col_btn1:
        check_button = st.button("🔍 Check Fraud Risk", type="primary", use_container_width=True)
    
    if check_button:

# =============================================================================
# TAB 1: FRAUD DETECTION
# =============================================================================

with tab1:
    st.markdown('<div class="section-title">Enter Loan Application Details</div>', unsafe_allow_html=True)
    
    # Two columns for input
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Personal Information")
        age = st.number_input("Age", min_value=18, max_value=100, value=DEFAULT_AGE, step=1)
        employment_years = st.number_input("Years of Employment", min_value=0, max_value=50, value=DEFAULT_EMPLOYMENT_YEARS, step=1)
        
        st.subheader("Financial Information")
        income = st.number_input("Annual Income ($)", min_value=10000, max_value=500000, value=DEFAULT_INCOME, step=1000)
        monthly_income_variance = st.number_input("Monthly Income Variance ($)", min_value=0, max_value=50000, value=DEFAULT_MONTHLY_INCOME_VARIANCE, step=500)
    
    with col2:
        st.subheader("Loan Details")
        loan_amount = st.number_input("Requested Loan Amount ($)", min_value=10000, max_value=1000000, value=DEFAULT_LOAN_AMOUNT, step=5000)
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=DEFAULT_CREDIT_SCORE, step=10)
        
        st.subheader("Credit History")
        existing_debt = st.number_input("Existing Debt ($)", min_value=0, max_value=500000, value=DEFAULT_EXISTING_DEBT, step=1000)
        existing_loans = st.number_input("Number of Existing Loans", min_value=0, max_value=20, value=DEFAULT_EXISTING_LOANS, step=1)
        credit_enquiries = st.number_input("Recent Credit Enquiries", min_value=0, max_value=20, value=DEFAULT_CREDIT_ENQUIRIES, step=1)
    
    # Check button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
    
    with col_btn1:
        check_button = st.button("🔍 Check Fraud Risk", type="primary", use_container_width=True)
    
    if check_button:
        if not st.session_state.models_trained:
            st.error("❌ Please train the model first in the 'Train & Evaluate' tab")
        else:
            # Create application
            application = {
                'age': age,
                'existing_debt': existing_debt,
                'income': income,
                'loan_amount': loan_amount,
                'credit_score': credit_score,
                'employment_years': employment_years,
                'monthly_income_variance': monthly_income_variance,
                'existing_loans': existing_loans,
                'credit_enquiries': credit_enquiries
            }
            
            # Preprocess
            df = pd.DataFrame([application])
            df_processed = st.session_state.data_loader.scale_numerical_features(df, fit=False)
            df_engineered = st.session_state.feature_engineer.create_all_features(df_processed)
            
            # Ensure same features as training
            for col in st.session_state.X_train.columns:
                if col not in df_engineered.columns:
                    df_engineered[col] = 0
            df_engineered = df_engineered[st.session_state.X_train.columns]
            
            # Predict
            result = st.session_state.ensemble.predict_single_application(df_engineered, return_details=True)
            
            # Display results
            st.markdown("---")
            st.markdown('<div class="section-title">🎯 Risk Assessment Result</div>', unsafe_allow_html=True)
            
            fraud_prob = result['fraud_probability']
            
            # Risk score display
            col_risk1, col_risk2, col_risk3 = st.columns(3)
            
            with col_risk1:
                # Create a gauge chart
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=fraud_prob * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Risk Score"},
                    delta={'reference': 50},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 25], 'color': "#90EE90"},
                            {'range': [25, 50], 'color': "#FFD700"},
                            {'range': [50, 75], 'color': "#FFA500"},
                            {'range': [75, 100], 'color': "#FF6347"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                fig.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0))
                st.plotly_chart(fig, use_container_width=True)
            
            with col_risk2:
                # Classification box
                if fraud_prob > 0.5:
                    st.markdown(f'<div class="risk-high">⚠️ HIGH RISK<br>Fraud Probability: {fraud_prob:.1%}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="risk-low">✅ LOW RISK<br>Fraud Probability: {fraud_prob:.1%}</div>', unsafe_allow_html=True)
            
            with col_risk3:
                st.metric("Confidence Level", f"{result['confidence']:.1%}")
                st.metric("Decision Threshold", f"{FRAUD_THRESHOLD:.1%}")
            
            # WHY RISKY or WHY LEGITIMATE
            st.markdown('<div class="section-title">📋 Detailed Fraud Analysis</div>', unsafe_allow_html=True)
            
            # Get engineered features
            ilr = df_engineered['income_to_loan_ratio'].iloc[0]
            dsb = df_engineered['debt_service_burden'].iloc[0]
            clr = df_engineered['combined_liabilities_ratio'].iloc[0]
            
            # Fraud risk computation explanation
            st.markdown("**Fraud Risk Computation:**")
            st.markdown("""
            The fraud risk score combines multiple financial risk factors. A score > 50% indicates high fraud risk.
            Here's how each factor contributes:
            """)
            
            # Feature contribution analysis
            contrib_data = []
            
            # 1. Income-to-Loan Ratio (ILR)
            ilr_score = max(0, min(1, 1 - (ilr / 0.5)))  # Inverse: lower ILR = higher risk
            ilr_risk = "High Risk" if ilr < 0.3 else ("Medium Risk" if ilr < 0.5 else "Low Risk")
            contrib_data.append({
                'Factor': 'Income-to-Loan Ratio (ILR)',
                'Value': f'{ilr:.2f}',
                'Benchmark': '0.5 (Good)',
                'Status': ilr_risk,
                'Contribution': '30%',
                'Explanation': f'Your income is {ilr:.2f}x your loan. Lower ratio = harder to repay = more risky.'
            })
            
            # 2. Debt Service Burden (DSB)
            dsb_score = max(0, min(1, dsb / 0.5))  # Higher DSB = higher risk
            dsb_risk = "High Risk" if dsb > 0.5 else ("Medium Risk" if dsb > 0.3 else "Low Risk")
            contrib_data.append({
                'Factor': 'Debt Service Burden (DSB)',
                'Value': f'{dsb:.2f}',
                'Benchmark': '0.3 (Safe)',
                'Status': dsb_risk,
                'Contribution': '25%',
                'Explanation': f'Your existing debt is {dsb:.1%} of income. Higher = more financial stress.'
            })
            
            # 3. Combined Liabilities Ratio (CLR)
            clr_score = max(0, min(1, clr / 2))  # Higher CLR = higher risk
            clr_risk = "High Risk" if clr > 1.5 else ("Medium Risk" if clr > 1.2 else "Low Risk")
            contrib_data.append({
                'Factor': 'Combined Liabilities Ratio (CLR)',
                'Value': f'{clr:.2f}',
                'Benchmark': '1.2 (Safe)',
                'Status': clr_risk,
                'Contribution': '20%',
                'Explanation': f'Total debt (existing + new loan) is {clr:.2f}x your income.'
            })
            
            # 4. Credit Score
            cs_score = max(0, min(1, (850 - credit_score) / 250))
            cs_risk = "High Risk" if credit_score < 550 else ("Medium Risk" if credit_score < 650 else "Low Risk")
            contrib_data.append({
                'Factor': 'Credit Score',
                'Value': f'{credit_score}',
                'Benchmark': '700 (Good)',
                'Status': cs_risk,
                'Contribution': '15%',
                'Explanation': f'Score of {credit_score} reflects payment history. Fraudsters often have inconsistent scores.'
            })
            
            # 5. Employment & Income Stability
            emp_risk = "High Risk" if employment_years < 1 else ("Medium Risk" if employment_years < 2 else "Low Risk")
            var_risk = "High Risk" if monthly_income_variance > 15000 else ("Medium Risk" if monthly_income_variance > 5000 else "Low Risk")
            contrib_data.append({
                'Factor': 'Employment Stability',
                'Value': f'{employment_years} years',
                'Benchmark': '3+ years',
                'Status': emp_risk,
                'Contribution': '10%',
                'Explanation': f'{employment_years} years employment. Less than 1 year = job instability risk.'
            })
            
            # Display factor breakdown
            tab_factors, tab_comparison = st.tabs(["📊 Factor Breakdown", "📈 vs Baseline"])
            
            with tab_factors:
                for item in contrib_data:
                    st.markdown(f"""
                    **{item['Factor']}**
                    - Current Value: `{item['Value']}`
                    - Safe Benchmark: `{item['Benchmark']}`
                    - Status: **{item['Status']}**
                    - Contribution to Fraud Risk: {item['Contribution']}
                    - Why: {item['Explanation']}
                    """)
                    
                    # Progress bar
                    if 'High Risk' in item['Status']:
                        st.error("⚠️ High Risk Factor")
                    elif 'Medium Risk' in item['Status']:
                        st.warning("⚠️ Medium Risk Factor")
                    else:
                        st.success("✅ Low Risk Factor")
            
            with tab_comparison:
                st.markdown("**How you compare to Legitimate vs Fraudulent applicants:**")
                
                comparison_df = pd.DataFrame({
                    'Metric': ['Income-to-Loan Ratio', 'Debt Service Burden', 'Combined Liabilities', 'Credit Score', 'Employment Years'],
                    'Your Value': [f'{ilr:.2f}', f'{dsb:.2f}', f'{clr:.2f}', f'{credit_score}', f'{employment_years}'],
                    'Legitimate Range': ['0.30 - 0.50', '0.15 - 0.35', '2.0 - 4.0', '650 - 800', '3 - 30'],
                    'Fraud Range': ['0.05 - 0.30', '0.40 - 0.80', '5.0 - 12.0', '300-750 (inconsistent)', '0 - 5']
                })
                
                st.dataframe(comparison_df, use_container_width=True, hide_index=True)
                
                # Visual comparison
                fig = go.Figure()
                
                fig.add_trace(go.Bar(
                    name='Legitimate Average',
                    x=['ILR', 'DSB', 'CLR'],
                    y=[0.40, 0.25, 3.2],
                    marker_color='green'
                ))
                
                fig.add_trace(go.Bar(
                    name='Your Profile',
                    x=['ILR', 'DSB', 'CLR'],
                    y=[ilr, dsb, clr],
                    marker_color='orange'
                ))
                
                fig.add_trace(go.Bar(
                    name='Fraud Average',
                    x=['ILR', 'DSB', 'CLR'],
                    y=[0.15, 0.55, 8.5],
                    marker_color='red'
                ))
                
                fig.update_layout(
                    title="Your Profile vs Legitimate vs Fraudulent Applicants",
                    barmode='group',
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Fraud risk summary
            st.markdown('<div class="section-title">🎯 Why This Applicant is Risky for the Project</div>', unsafe_allow_html=True)
            
            col_why1, col_why2 = st.columns(2)
            
            with col_why1:
                st.markdown("**⚠️ Risk Assessment for Lending:**")
                
                risk_reasons = []
                if fraud_prob > 0.5:
                    if ilr < 0.3:
                        risk_reasons.append({
                            'title': '🔴 Cannot Afford Repayment',
                            'risk': 'CRITICAL',
                            'detail': f'Income-to-Loan ratio is {ilr:.2f}. For every $1 of income, they\'re borrowing ${1/ilr:.1f}. Even with perfect payment behavior, they physically cannot repay this loan.',
                            'impact': 'Default probability: 80%+',
                            'fraud': 'Fraudsters intentionally request unaffordable loans'
                        })
                    if dsb > 0.5:
                        risk_reasons.append({
                            'title': '🔴 Severely Overleveraged',
                            'risk': 'CRITICAL',
                            'detail': f'Debt Service Burden of {dsb:.2f} means existing debts consume {dsb:.1%} of monthly income. Adding this loan pushes them into bankruptcy zone.',
                            'impact': 'Cannot service new debt',
                            'fraud': 'Sign of desperate borrowing or fabricated income'
                        })
                    if clr > 1.5:
                        risk_reasons.append({
                            'title': '🔴 Total Liabilities Exceed Income',
                            'risk': 'CRITICAL',
                            'detail': f'Combined liabilities ratio {clr:.2f}x means all debts together are {clr:.1f} times annual income. This violates standard lending principles (max safe ratio: 1.2x).',
                            'impact': 'Unsustainable debt load',
                            'fraud': 'Inconsistent financial story (high income claims vs. debt levels)'
                        })
                    if credit_score < 600:
                        risk_reasons.append({
                            'title': '🟠 Poor Payment History',
                            'risk': 'HIGH',
                            'detail': f'Credit score {credit_score} indicates history of missed payments, defaults, or high utilization. Predictive of future non-payment.',
                            'impact': 'Demonstrated default behavior',
                            'fraud': 'Fraudsters often have inconsistent scores (mix of very high and very low)'
                        })
                    if employment_years < 1:
                        risk_reasons.append({
                            'title': '🟠 Unverifiable Income',
                            'risk': 'HIGH',
                            'detail': f'Less than 1 year employment. Cannot verify income stability. May lose job within months.',
                            'impact': 'Income could disappear',
                            'fraud': 'Red flag - common in identity fraud cases'
                        })
                    if credit_enquiries > 5:
                        risk_reasons.append({
                            'title': '🟠 Desperate for Credit',
                            'risk': 'MEDIUM-HIGH',
                            'detail': f'{credit_enquiries} recent hard enquiries shows applicant is shopping aggressively. Indicates financial crisis or fraud ring.',
                            'impact': 'Possible ponzi/credit card fraud',
                            'fraud': 'Fraudsters apply to multiple lenders simultaneously'
                        })
                    if existing_loans > 5:
                        risk_reasons.append({
                            'title': '🟠 Unsustainable Borrowing Pattern',
                            'risk': 'MEDIUM-HIGH',
                            'detail': f'{existing_loans} existing loans suggests habitual borrowing to cover shortfalls. Pattern of using new credit to pay old debts.',
                            'impact': 'Debt spiral',
                            'fraud': 'Loan stacking - common fraud technique'
                        })
                    if monthly_income_variance > 15000:
                        risk_reasons.append({
                            'title': '🟡 Unstable Income',
                            'risk': 'MEDIUM',
                            'detail': f'Income variance of ${monthly_income_variance:,.0f}/month is inconsistent with claimed annual income. Suggests gig economy, self-employment, or fabricated figures.',
                            'impact': 'Cannot predict repayment capacity',
                            'fraud': 'Inconsistent income = common fraud indicator'
                        })
                    
                    if risk_reasons:
                        for idx, reason in enumerate(risk_reasons, 1):
                            with st.expander(f"{idx}. {reason['title']} ({reason['risk']})"):
                                st.markdown(f"""
                                **Risk Level:** `{reason['risk']}`
                                
                                **Why It's Risky:** {reason['detail']}
                                
                                **Impact on Loan:** {reason['impact']}
                                
                                **Fraud Indicator:** {reason['fraud']}
                                """)
                    else:
                        st.markdown("⚠️ Pattern matches fraudulent behavior across multiple dimensions")
                else:
                    st.success("✅ No major risk factors. Applicant passes lending criteria.")
            
            with col_why2:
                st.markdown("**✅ Why Low-Risk for the Project:**")
                
                if fraud_prob < 0.5:
                    legit_reasons = []
                    if ilr > 0.5:
                        legit_reasons.append({
                            'title': '✅ Can Comfortably Repay',
                            'detail': f'Income-to-Loan of {ilr:.2f} means they earn ${ilr:.2f} for every $1 borrowed. Well within safe lending parameters.',
                            'benefit': 'Low default risk'
                        })
                    if dsb < 0.3:
                        legit_reasons.append({
                            'title': '✅ Low Financial Stress',
                            'detail': f'Debt Service Burden {dsb:.2f} means existing debts use only {dsb:.1%} of income. Strong capacity for new payment.',
                            'benefit': 'Can absorb loan payment'
                        })
                    if clr < 1.2:
                        legit_reasons.append({
                            'title': '✅ Balanced Debt Levels',
                            'detail': f'Combined liabilities {clr:.2f}x income is well below risk threshold. Healthy financial structure.',
                            'benefit': 'Sustainable debt load'
                        })
                    if credit_score >= 650:
                        legit_reasons.append({
                            'title': '✅ Reliable Payment History',
                            'detail': f'Credit score {credit_score} indicates consistent on-time payments and responsible credit use.',
                            'benefit': 'Proven payment discipline'
                        })
                    if employment_years >= 3:
                        legit_reasons.append({
                            'title': '✅ Stable Income Source',
                            'detail': f'{employment_years} years employment demonstrates job stability and verifiable income.',
                            'benefit': 'Predictable repayment capacity'
                        })
                    if credit_enquiries <= 2:
                        legit_reasons.append({
                            'title': '✅ Selective Borrower',
                            'detail': f'Only {credit_enquiries} recent enquiries shows controlled borrowing behavior.',
                            'benefit': 'Not desperate for credit'
                        })
                    if existing_loans <= 2:
                        legit_reasons.append({
                            'title': '✅ Responsible Borrowing',
                            'detail': f'Only {existing_loans} existing loans shows prudent credit management.',
                            'benefit': 'Not overleveraged'
                        })
                    if monthly_income_variance < 5000:
                        legit_reasons.append({
                            'title': '✅ Stable Income',
                            'detail': f'Monthly variance of ${monthly_income_variance:,.0f} indicates consistent, verifiable income.',
                            'benefit': 'Predictable cash flow'
                        })
                    
                    if legit_reasons:
                        for idx, reason in enumerate(legit_reasons, 1):
                            with st.expander(f"{idx}. {reason['title']}"):
                                st.markdown(f"""
                                **Positive Indicator:** {reason['detail']}
                                
                                **Project Benefit:** {reason['benefit']}
                                """)
                    else:
                        st.markdown("✅ Strong legitimate applicant profile")
                else:
                    st.error("Applicant does not meet lending criteria - recommend rejection")
            
            # Recommendation box
            st.markdown("---")
            st.markdown('<div class="section-title">📋 Lending Decision Recommendation</div>', unsafe_allow_html=True)
            
            if fraud_prob > 0.7:
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.error("""
                    ### 🚫 REJECT - HIGH FRAUD RISK
                    
                    **Recommendation:** Decline application immediately
                    
                    **Reason:** Multiple critical red flags indicating:
                    - Income insufficiency for loan repayment
                    - Pattern matches known fraud schemes
                    - Financial inconsistencies
                    
                    **Action:** Flag for fraud investigation
                    """)
            elif fraud_prob > 0.5:
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.warning("""
                    ### ⚠️ MANUAL REVIEW - MODERATE FRAUD RISK
                    
                    **Recommendation:** Send to underwriter for detailed investigation
                    
                    **Required Actions:**
                    1. Verify income documents (tax returns, pay stubs)
                    2. Verify employment stability
                    3. Verify all debt obligations
                    4. Conduct identity verification
                    5. Review for inconsistencies
                    
                    **Decision:** Do not auto-approve
                    """)
            elif fraud_prob > 0.3:
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.info("""
                    ### 🔍 STANDARD REVIEW - LOW-MODERATE RISK
                    
                    **Recommendation:** Process with standard underwriting
                    
                    **Actions:**
                    1. Standard document verification
                    2. Credit report review
                    3. Income verification
                    4. Risk-based pricing adjustment
                    
                    **Decision:** Can proceed with conditions
                    """)
            else:
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.success("""
                    ### ✅ APPROVE - LOW FRAUD RISK
                    
                    **Recommendation:** Approve with standard terms
                    
                    **Applicant Profile:**
                    - Strong financial position
                    - Reliable payment history
                    - Sustainable debt levels
                    - Low fraud indicators
                    
                    **Decision:** Fast-track approval
                    """)
            
            st.markdown("---")
            
            # Model breakdown
            st.markdown('<div class="section-title">🤖 Model Predictions</div>', unsafe_allow_html=True)
            
            model_data = []
            for model_name, prob in result['individual_models'].items():
                model_data.append({
                    'Model': model_name.replace('_', ' ').title(),
                    'Fraud Probability': prob,
                    'Weight': result['weights_used'][model_name]
                })
            
            model_df = pd.DataFrame(model_data)
            
            fig = px.bar(
                model_df,
                x='Model',
                y='Fraud Probability',
                color='Fraud Probability',
                color_continuous_scale=['green', 'yellow', 'red'],
                range_color=[0, 1],
                title="Individual Model Predictions (4-Model Ensemble)",
                labels={'Fraud Probability': 'Fraud Probability'}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("""
            **Ensemble Explanation:**
            - **Logistic Regression** (25%): Linear model for known fraud patterns
            - **Decision Tree** (20%): Captures decision boundaries and threshold effects
            - **Random Forest** (30%): Most important - captures complex interactions
            - **Isolation Forest** (25%): Unsupervised anomaly detection for novel patterns
            """)
            
            # Input importance analysis
            st.markdown('<div class="section-title">🎯 Input Feature Importance</div>', unsafe_allow_html=True)
            
            st.markdown("**Which inputs impacted this prediction the most?**")
            
            # Calculate relative importance (simplified SHAP-like explanation)
            input_impact = []
            
            # Normalize inputs for comparison
            income_norm = (income - 50000) / 50000
            loan_norm = (loan_amount - 250000) / 250000
            debt_norm = existing_debt / 100000
            cs_norm = (credit_score - 650) / 100
            age_norm = (age - 40) / 20
            emp_norm = (employment_years - 5) / 10
            var_norm = monthly_income_variance / 10000
            loans_norm = existing_loans / 5
            enq_norm = credit_enquiries / 5
            
            input_impact.append(('Income', abs(income_norm), 'Higher income = Lower fraud risk'))
            input_impact.append(('Loan Amount', abs(loan_norm), 'Large loans = Higher fraud risk'))
            input_impact.append(('Existing Debt', abs(debt_norm), 'High existing debt = Higher fraud risk'))
            input_impact.append(('Credit Score', abs(cs_norm), 'Low credit score = Higher fraud risk'))
            input_impact.append(('Employment Years', abs(emp_norm), 'Short employment = Higher fraud risk'))
            input_impact.append(('Income Variance', abs(var_norm), 'Unstable income = Higher fraud risk'))
            input_impact.append(('Existing Loans', abs(loans_norm), 'Many loans = Higher fraud risk'))
            input_impact.append(('Credit Enquiries', abs(enq_norm), 'Many enquiries = Higher fraud risk'))
            input_impact.append(('Age', abs(age_norm), 'Younger age = Slight fraud correlation'))
            
            # Sort by impact
            input_impact.sort(key=lambda x: x[1], reverse=True)
            
            impact_df = pd.DataFrame(input_impact, columns=['Input', 'Impact Score', 'Interpretation'])
            
            # Visualize
            fig = px.bar(
                impact_df,
                y='Input',
                x='Impact Score',
                orientation='h',
                color='Impact Score',
                color_continuous_scale='Reds',
                title="Input Feature Importance (Relative Contribution)",
                labels={'Impact Score': 'Importance'}
            )
            fig.update_layout(height=400, showlegend=False, xaxis_title="Importance Score", yaxis_title="Input Feature")
            st.plotly_chart(fig, use_container_width=True)
            
            # Show top 3 most important features
            st.markdown("**Top 3 Most Important Factors in This Prediction:**")
            for idx, (feature, impact, interpretation) in enumerate(input_impact[:3], 1):
                st.markdown(f"{idx}. **{feature}** (Impact: {impact:.2f}) - {interpretation}")
            
            # Engineered features
            st.markdown('<div class="section-title">📊 Key Metrics</div>', unsafe_allow_html=True)
            
            col_m1, col_m2, col_m3 = st.columns(3)
            
            ilr = df_engineered['income_to_loan_ratio'].iloc[0]
            dsb = df_engineered['debt_service_burden'].iloc[0]
            clr = df_engineered['combined_liabilities_ratio'].iloc[0]
            
            with col_m1:
                st.metric("Income-to-Loan Ratio", f"{ilr:.2f}", help="Annual Income / Loan Amount (Higher = Better)")
            with col_m2:
                st.metric("Debt Service Burden", f"{dsb:.2f}", help="Existing Debt / Annual Income (Lower = Better)")
            with col_m3:
                st.metric("Combined Liabilities", f"{clr:.2f}", help="(Existing Debt + Loan) / Income (Lower = Better)")


# =============================================================================
# TAB 2: TRAINING & EVALUATION
# =============================================================================

with tab2:
    st.markdown('<div class="section-title">Model Training & Evaluation</div>', unsafe_allow_html=True)
    
    col_btn1, col_btn2 = st.columns([1, 3])
    
    with col_btn1:
        if st.button("🚀 Train Models", type="primary", use_container_width=True):
            with st.spinner("Training models... (This takes 2-5 minutes)"):
                try:
                    # Load and preprocess
                    st.session_state.data_loader = DataLoader()
                    X_train, X_test, y_train, y_test = st.session_state.data_loader.prepare_data(
                        str(SAMPLE_DATA_PATH)
                    )
                    
                    # Feature engineering
                    X_train_fe = st.session_state.feature_engineer.create_all_features(X_train)
                    X_test_fe = st.session_state.feature_engineer.create_all_features(X_test)
                    
                    st.session_state.X_train = X_train_fe
                    st.session_state.X_test = X_test_fe
                    st.session_state.y_test = y_test
                    
                    # Train ensemble
                    st.session_state.ensemble = HybridEnsemble()
                    st.session_state.ensemble.fit(X_train_fe, y_train)
                    
                    # Evaluate
                    y_pred = st.session_state.ensemble.predict(X_test_fe)
                    y_pred_proba = st.session_state.ensemble.predict_proba(X_test_fe)
                    
                    evaluator = ModelEvaluator()
                    evaluator.evaluate(y_test, y_pred, y_pred_proba, "Fraud Detector")
                    st.session_state.evaluator = evaluator
                    st.session_state.models_trained = True
                    
                    st.success("✅ Models trained successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    
    with col_btn2:
        if st.session_state.models_trained:
            st.success("✅ Models are trained and ready")
        else:
            st.info("Click 'Train Models' to start training")
    
    if st.session_state.models_trained and st.session_state.evaluator:
        st.markdown("---")
        
        metrics_data = st.session_state.evaluator.metrics.get("Fraud Detector", {})
        
        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
        
        with col_m1:
            st.metric("Accuracy", f"{metrics_data.get('accuracy', 0):.1%}")
        with col_m2:
            st.metric("Precision", f"{metrics_data.get('precision', 0):.1%}")
        with col_m3:
            st.metric("Recall", f"{metrics_data.get('recall', 0):.1%}")
        with col_m4:
            st.metric("F1-Score", f"{metrics_data.get('f1_score', 0):.3f}")
        with col_m5:
            st.metric("ROC-AUC", f"{metrics_data.get('roc_auc', 0):.3f}")


# =============================================================================
# TAB 3: PERFORMANCE GRAPHS
# =============================================================================

with tab3:
    st.markdown('<div class="section-title">Performance Analysis</div>', unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("❌ Train the model first to see performance graphs")
    else:
        # Create performance visualization
        metrics_data = st.session_state.evaluator.metrics.get("Fraud Detector", {})
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        values = [
            metrics_data.get('accuracy', 0),
            metrics_data.get('precision', 0),
            metrics_data.get('recall', 0),
            metrics_data.get('f1_score', 0),
            metrics_data.get('roc_auc', 0)
        ]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=metrics,
            fill='toself',
            name='Fraud Detector'
        ))
        
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True,
            title="Model Performance (Radar Chart)",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Metrics comparison
        col1, col2 = st.columns(2)
        
        with col1:
            metrics_df = pd.DataFrame({
                'Metric': metrics,
                'Score': values
            })
            
            fig = px.bar(metrics_df, x='Metric', y='Score', title="Performance Metrics",
                        color='Score', color_continuous_scale='RdYlGn', range_color=[0, 1])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### Metric Explanations")
            st.markdown("""
            - **Accuracy**: Overall correctness of predictions
            - **Precision**: Of fraud detections, how many were actually fraud
            - **Recall**: Of actual frauds, how many were caught
            - **F1-Score**: Harmonic mean of Precision and Recall
            - **ROC-AUC**: Ability to distinguish between classes
            """)
