import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import json
import os
import sys
import pickle

import recommender

# Add src folder to python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from recommender import (
    predict_disease,
    get_treatment_details,
    content_based_recommend,
    collaborative_recommend,
    hybrid_recommend,
    nn_recommend,
    analyze_sentiment,
    get_context_aware_tips
)
from utils import (
    load_users,
    authenticate_user,
    register_user,
    log_activity,
    add_review,
    ACTIVITY_FILE
)

# Page Configuration
st.set_page_config(
    page_title="MediCare AI - Health Diagnostics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load dataframes for selectboxes
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
medicines_df = pd.read_csv(os.path.join(DATA_DIR, 'medicines.csv'))
cleaned_df = pd.read_csv(os.path.join(DATA_DIR, 'Cleaned_Dataset.csv'))

# Custom CSS for Premium Design & Fonts
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Custom Headers */
    .main-title {
        background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 50%, #60A5FA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #4B5563;
        font-size: 1.1rem;
        text-align: center;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'user_profile' not in st.session_state:
    st.session_state.user_profile = None
if 'diagnosis_results' not in st.session_state:
    st.session_state.diagnosis_results = None

# Model validation check
if (recommender.item_vectors is None or 
    recommender.user_item_matrix is None or 
    recommender.disease_rf is None):
    
    st.markdown("<h1 class='main-title'>🏥 MediCare AI Portal</h1>", unsafe_allow_html=True)
    st.error("⚠️ **System Initialization Error**: The machine learning recommendation models could not be loaded successfully.")
    st.warning("This typically occurs if the models were compiled under a different Python or scikit-learn version, or if the model files are missing.")
    
    if st.button("🚀 Re-Train and Initialize Models Now", use_container_width=True, type="primary"):
        with st.spinner("Training ML pipelines (Random Forest, Gradient Boosting, SVD, MLP)..."):
            import subprocess
            train_script = os.path.join(SRC_DIR, 'train.py')
            res = subprocess.run([sys.executable, train_script], cwd=PROJECT_ROOT, capture_output=True, text=True)
            if res.returncode == 0:
                st.success("Re-training complete! Reloading models...")
                recommender.load_resources()
                st.rerun()
            else:
                st.error(f"Training failed: {res.stderr}")
    st.stop()

# -------------------------------------------------------------
# LOGIN / SIGNUP SCREEN
# -------------------------------------------------------------
if not st.session_state.logged_in:
    st.markdown("<h1 class='main-title'>🏥 MediCare AI Portal</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Personalized Medical Diagnostics & Medication Recommendation System</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.8, 1])
    with col2:
        tab_login, tab_signup = st.tabs(["🔑 Patient Login", "📝 New Signup"])
        
        # Login Tab
        with tab_login:
            with st.container(border=True):
                st.subheader("Welcome Back")
                login_username = st.text_input("Username", key="login_user")
                login_password = st.text_input("Password", type="password", key="login_pass")
                
                if st.button("Log In", use_container_width=True, type="primary"):
                    user = authenticate_user(login_username, login_password)
                    if user:
                        st.session_state.logged_in = True
                        st.session_state.user_profile = user
                        st.success(f"Successfully logged in as {user['username']}")
                        st.rerun()
                    else:
                        st.error("Invalid credentials. Try patient1 / password123")
            
        # Signup Tab
        with tab_signup:
            with st.container(border=True):
                st.subheader("Create Profile")
                signup_username = st.text_input("Choose Username", key="sign_user")
                signup_password = st.text_input("Choose Password", type="password", key="sign_pass")
                signup_role = st.selectbox("Select Account Role", ["User", "Analyst", "Admin"], key="sign_role")
                
                col_s1, col_s2 = st.columns(2)
                with col_s1:
                    signup_age = st.number_input("Age", min_value=1, max_value=120, value=30, key="sign_age")
                    signup_gender = st.selectbox("Gender", ["female", "male"], key="sign_gender")
                with col_s2:
                    signup_location = st.text_input("City Location", "New York", key="sign_loc")
                    
                signup_allergies = st.text_input("Allergies (e.g. Penicillin, Nuts, None)", "None", key="sign_allergy")
                signup_preexisting = st.text_input("Pre-existing Vitals (e.g. Hypertension, None)", "None", key="sign_preexist")
                
                if st.button("Register & Sign In", use_container_width=True, type="primary"):
                    if len(signup_username.strip()) < 3 or len(signup_password.strip()) < 4:
                        st.error("Please enter a valid username (min 3 chars) and password (min 4 chars)")
                    else:
                        success = register_user(
                            signup_username, signup_password, signup_role,
                            signup_age, signup_gender, signup_allergies,
                            signup_preexisting, signup_location
                        )
                        if success:
                            st.session_state.logged_in = True
                            st.session_state.user_profile = {
                                'username': signup_username,
                                'role': signup_role,
                                'age': signup_age,
                                'gender': signup_gender,
                                'allergies': signup_allergies,
                                'pre_existing': signup_preexisting,
                                'location': signup_location
                            }
                            st.success("Registration successful!")
                            st.rerun()
                        else:
                            st.error("Username is already taken. Try another.")

# -------------------------------------------------------------
# MAIN DASHBOARD SCREEN (LOGGED IN)
# -------------------------------------------------------------
else:
    user = st.session_state.user_profile
    
    # Sidebar Info
    st.sidebar.markdown(f"### 👤 Active Account")
    st.sidebar.markdown(f"**Username**: `{user['username']}`")
    st.sidebar.markdown(f"**Role**: `{user['role']}`")
    st.sidebar.markdown(f"**Location**: `{user['location']}`")
    st.sidebar.markdown("---")
    
    # Navigation Radio
    menu = ["🏥 Diagnostic Predictor", "💊 Drug Directory", "👥 Patient Clustering (SVD)", "📊 Analytical Trends"]
    if user['role'] == 'Admin':
        menu.append("⚙️ System Config")
        
    choice = st.sidebar.radio("Control Panel", menu)
    
    st.sidebar.markdown("---")
    if st.sidebar.button("🚪 Sign Out", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.user_profile = None
        st.success("Logged out successfully.")
        st.rerun()
        
    st.markdown(f"<h1 class='main-title'>🏥 MediCare AI Hub</h1>", unsafe_allow_html=True)
    
    # Render Context Tips (Dynamic Banner)
    season = st.selectbox("Adjust Environmental Context:", ["Winter", "Spring", "Summer", "Autumn"], index=1)
    tips = get_context_aware_tips(user['age'], user['gender'], user['allergies'], user['pre_existing'], user['location'], season)
    
    with st.container(border=True):
        st.markdown("💡 **Wellness Advisor (Contextual Tips)**")
        for tip in tips:
            st.markdown(tip)

    # -------------------------------------------------------------
    # DIAGNOSTIC PREDICTOR TAB
    # -------------------------------------------------------------
    if choice == "🏥 Diagnostic Predictor":
        st.markdown("### 🔬 Patient Symptoms Diagnostic Analyzer")
        st.write("Complete the intake questionnaire below to predict potential diseases and load recommended clinical plans.")
        
        col_f1, col_f2 = st.columns(2)
        
        with col_f1:
            with st.container(border=True):
                st.markdown("##### 📝 Symptoms Present")
                fever = st.checkbox("Fever or chills", value=False)
                cough = st.checkbox("Dry or productive cough", value=False)
                fatigue = st.checkbox("Generalized fatigue/weakness", value=False)
                breathing = st.checkbox("Shortness of breath (difficulty breathing)", value=False)
                
                st.markdown("##### 🩺 Patient Metrics")
                age = st.number_input("Age", min_value=1, max_value=120, value=int(user['age']))
                gender = st.selectbox("Gender", ["female", "male"], index=0 if user['gender'] == 'female' else 1)
                blood_pressure = st.selectbox("Blood Pressure Level", ["Low", "Normal", "High"], index=1)
                cholesterol = st.selectbox("Cholesterol Level", ["Low", "Normal", "High"], index=1)
            
        with col_f2:
            with st.container(border=True):
                st.markdown("##### ⚙️ Diagnostic Model Config")
                model_type = st.selectbox("Classifier Core Model:", [
                    ("Random Forest (Primary - Acc: 31.43%)", "rf"),
                    ("Gradient Boosting (Acc: 27.14%)", "gb"),
                    ("Naive Bayes (Acc: 14.29%)", "nb")
                ], index=0)
                
                st.markdown("##### ⚠️ Risk Severity Index")
                symptom_sum = sum([fever, cough, fatigue, breathing])
                bp_val = 0 if blood_pressure == "Low" else (1 if blood_pressure == "Normal" else 2)
                chol_val = 0 if cholesterol == "Low" else (1 if cholesterol == "Normal" else 2)
                
                # Risk index calculation
                if symptom_sum >= 3 and (age > 60 or bp_val == 2):
                    st.error("🚨 HIGH RISK PROFILE DETECTED")
                elif symptom_sum >= 2:
                    st.warning("⚠️ MEDIUM RISK PROFILE DETECTED")
                else:
                    st.success("✅ LOW RISK PROFILE DETECTED")
                    
                st.write(f"Symptom Index Score: `{symptom_sum}/4`")
                st.write(f"Blood Pressure Code: `{bp_val}` | Cholesterol Code: `{chol_val}`")
            
        if st.button("🧪 RUN EXPERT SYSTEM DIAGNOSIS", use_container_width=True, type="primary"):
            features = {
                'fever': 1 if fever else 0,
                'cough': 1 if cough else 0,
                'fatigue': 1 if fatigue else 0,
                'difficulty_breathing': 1 if breathing else 0,
                'age': age,
                'gender': 1 if gender == 'male' else 0,
                'blood_pressure': bp_val,
                'cholesterol_level': chol_val
            }
            
            # Predict
            disease, confidence, top5 = predict_disease(features, model_type[1])
            log_activity(user['username'], 'Search', disease, 'Disease')
            st.session_state.diagnosis_results = {
                'disease': disease,
                'confidence': confidence,
                'top5': top5
            }
            
        if st.session_state.diagnosis_results is not None:
            res = st.session_state.diagnosis_results
            disease = res['disease']
            confidence = res['confidence']
            top5 = res['top5']
            
            st.markdown("---")
            st.markdown(f"### 📋 Diagnostic Assessment: **{disease}**")
            
            col_r1, col_r2 = st.columns([1.1, 1])
            with col_r1:
                with st.container(border=True):
                    st.markdown("<h4 style='text-align:center;'>Diagnostic Match Score</h4>", unsafe_allow_html=True)
                    st.markdown(f"<h1 style='font-size:3.5rem; text-align:center; color:#3B82F6; margin:10px 0;'>{confidence:.1f}%</h1>", unsafe_allow_html=True)
                    st.markdown(f"<p style='text-align:center;'>Core diagnosis: <b>{disease}</b></p>", unsafe_allow_html=True)
                
                with st.container(border=True):
                    st.markdown("##### 📊 Differential Diagnoses probabilities")
                    df_top5 = pd.DataFrame(top5)
                    fig = px.bar(
                        df_top5,
                        x='confidence',
                        y='disease',
                        orientation='h',
                        color='confidence',
                        color_continuous_scale='Blues',
                        labels={'confidence': 'Probability (%)', 'disease': 'Potential Condition'},
                        height=240
                    )
                    fig.update_layout(yaxis={'categoryorder':'total ascending'}, margin=dict(l=0,r=0,t=10,b=0), showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                
            with col_r2:
                treatment = get_treatment_details(disease)
                
                # Renders with native Streamlit status colors
                st.success("##### 💊 Recommended Treatment & Meds")
                for med in treatment['medicines']:
                    st.markdown(f"- **{med}**")
                    
                st.info("##### ⏰ Dosage Regimen")
                for inst in treatment['dosage_instructions']:
                    st.markdown(f"- {inst}")
                    
                st.warning("##### 🛏️ Wellness Care Guidelines")
                for adv in treatment['advice']:
                    st.markdown(f"- {adv}")
                st.write(f"**Expected Recovery Window**: `{treatment['recovery_time']}`")
                st.write(f"**Emergency Indicator**: *{treatment['when_to_see_doctor']}*")
                
            # Diet advice
            st.markdown("#### 🥦 Supportive Nutrition Plan")
            col_d1, col_d2 = st.columns(2)
            with col_d1:
                st.success("##### Recommended Diet Foods")
                for food in treatment['foods_to_eat']:
                    st.markdown(f"✅ {food}")
            with col_d2:
                st.error("##### Foods to Limit / Avoid")
                for food in treatment['foods_to_avoid']:
                    st.markdown(f"❌ {food}")

    # -------------------------------------------------------------
    # DRUG DIRECTORY & CONTENT FILTERING TAB
    # -------------------------------------------------------------
    elif choice == "💊 Drug Directory":
        st.markdown("### 💊 Medicine Directory & Content Recommender")
        st.write("Browse target drugs, fetch chemical equivalents using content similarities, and manage reviews.")
        
        selected_med = st.selectbox("Select Medication to Profile:", sorted(medicines_df['Drug_Name'].unique()))
        med_row = medicines_df[medicines_df['Drug_Name'] == selected_med].iloc[0]
        
        with st.container(border=True):
            st.markdown(f"#### 💊 Drug Profile: {med_row['Drug_Name']}")
            st.write(f"🎯 **Diagnostic Reason**: `{med_row['Reason']}`")
            st.write(f"📝 **Description**: {med_row['Description']}")
            
        log_activity(user['username'], 'Click', selected_med, 'Medicine')
        
        st.markdown("#### 🔄 Chemical & Therapeutic Alternatives")
        st.write("Recommends alternatives by evaluating cosine similarities on drug description text features.")
        
        recos_df = content_based_recommend(selected_med)
        if len(recos_df) > 0:
            for _, r in recos_df.iterrows():
                with st.expander(f"⭐ {r['Drug_Name']} (Match: {r['Similarity']}%)"):
                    st.write(f"🎯 **Target Reason**: `{r['Reason']}`")
                    st.write(f"📝 **Mechanism**: {r['Description']}")
        else:
            st.info("No chemically related alternative medicines found.")
            
        st.markdown("---")
        st.markdown("### 💬 Patient Sentiment & Feedback Tracker")
        
        # Display reviews and log new reviews
        df_revs = pd.read_csv(os.path.join(DATA_DIR, 'user_reviews.csv'))
        med_id = int(med_row['index'])
        matching_revs = df_revs[df_revs['medicine_id'] == med_id]
        
        col_rev1, col_rev2 = st.columns(2)
        
        with col_rev1:
            with st.container(border=True):
                st.markdown("##### 📝 Submit Feedback Review")
                rating = st.slider("Rating Score (1-5)", 1.0, 5.0, 4.0, 0.5)
                review_text = st.text_area("Patient Review Notes", "Highly effective formulation. Quick response with no secondary side effects.")
                
                if st.button("Submit Patient Feedback", type="primary"):
                    sentiment, confidence = analyze_sentiment(review_text)
                    success = add_review(user['username'], selected_med, rating, review_text, sentiment)
                    if success:
                        st.success(f"Review logged! Sentiment: **{sentiment}** ({confidence}% Confidence)")
                        log_activity(user['username'], 'Review', selected_med, 'Medicine')
                        st.rerun()
                    else:
                        st.error("Error submitting review.")
                        
        with col_rev2:
            with st.container(border=True):
                st.markdown("##### 📊 Patient Sentiment Breakdown")
                if len(matching_revs) > 0:
                    sent_counts = matching_revs['sentiment'].value_counts()
                    fig_pie = px.pie(
                        names=sent_counts.index,
                        values=sent_counts.values,
                        hole=0.45,
                        color=sent_counts.index,
                        color_discrete_map={'Positive': '#2ECC71', 'Neutral': '#F1C40F', 'Negative': '#E74C3C'},
                        height=200
                    )
                    fig_pie.update_layout(margin=dict(l=0,r=0,t=10,b=0))
                    st.plotly_chart(fig_pie, use_container_width=True)
                    
                    # Display top 3 reviews
                    for _, rev in matching_revs.tail(3).iterrows():
                        color_lbl = "green" if rev['sentiment'] == "Positive" else ("orange" if rev['sentiment'] == "Neutral" else "red")
                        st.markdown(f"**Rating**: `{rev['rating']}/5` | <span style='color:{color_lbl}; font-weight:bold;'>{rev['sentiment']}</span>", unsafe_allow_html=True)
                        st.caption(f"\"{rev['review_text']}\"")
                        st.markdown("<hr style='margin:4px 0;'/>", unsafe_allow_html=True)
                else:
                    st.info("No ratings have been submitted for this medicine yet.")

    # -------------------------------------------------------------
    # SIMILAR USER MATCHING TAB
    # -------------------------------------------------------------
    elif choice == "👥 Patient Clustering (SVD)":
        st.markdown("### 👥 Patient Embedding Matching & SVD Predictions")
        st.write("Generates user ratings predictions using Matrix Factorization and Deep Multi-Layer Perceptrons.")
        
        sim_user = st.number_input("Select Patient ID to Simulate Recommendation Profile (1 - 100):", min_value=1, max_value=100, value=1)
        
        col_c1, col_c2, col_c3 = st.columns(3)
        
        with col_c1:
            with st.container(border=True):
                st.markdown("##### 👥 Collaborative SVD")
                st.write("Predicts ratings on medicines rated highly by patients who share similar SVD embeddings.")
                reco_svd = collaborative_recommend(sim_user, num_recos=3)
                for _, r in reco_svd.iterrows():
                    rating_score = r['Predicted_Rating'] if 'Predicted_Rating' in r else 4.0
                    st.markdown(f"**{r['Drug_Name']}**")
                    st.caption(f"🎯 Reason: {r['Reason']}")
                    st.markdown(f"⭐ Estimated Rating: `{rating_score:.2f}/5`")
                    st.markdown("---")
                
        with col_c2:
            with st.container(border=True):
                st.markdown("##### 🧠 Deep Learning NN")
                st.write("Utilizes a feed-forward MLP Neural Network model to score potential medicines based on patient profile indicators.")
                reco_dl = nn_recommend(sim_user, user['age'], user['gender'], num_recos=3)
                for _, r in reco_dl.iterrows():
                    prob = r['Liking_Probability']
                    st.markdown(f"**{r['Drug_Name']}**")
                    st.caption(f"🎯 Reason: {r['Reason']}")
                    st.markdown(f"🚀 Liking Likelihood: `{prob:.1f}%`")
                    st.markdown("---")
                
        with col_c3:
            with st.container(border=True):
                st.markdown("##### 🔄 Hybrid Balancing")
                st.write("Balances Content-Based descriptive similarities and SVD matrix collaborative projections (50/50 weights).")
                hybrid_seed = st.selectbox("Seed Medicine:", sorted(medicines_df['Drug_Name'].unique()))
                reco_hyb = hybrid_recommend(sim_user, hybrid_seed, num_recos=3)
                for _, r in reco_hyb.iterrows():
                    score = r['Match_Score']
                    st.markdown(f"**{r['Drug_Name']}**")
                    st.caption(f"🎯 Reason: {r['Reason']}")
                    st.markdown(f"🔗 Hybrid Score: `{score:.1f}%`")
                    st.markdown("---")

    # -------------------------------------------------------------
    # ANALYTICAL TRENDS TAB
    # -------------------------------------------------------------
    elif choice == "📊 Analytical Trends":
        st.markdown("### 📊 System Performance & Clinical Analytics")
        st.write("Real-time telemetry and evaluation tracking of machine learning models.")
        
        with open(os.path.join(MODELS_DIR, 'training_metrics.pkl'), 'rb') as f:
            metrics = pickle.load(f)
            
        # Metrics Row
        col_mr1, col_mr2, col_mr3, col_mr4 = st.columns(4)
        col_mr1.metric("Clinical Dataset Size", f"{metrics['total_samples']} cases")
        col_mr2.metric("Diseases Under Tracking", f"{metrics['total_classes']}")
        col_mr3.metric("Primary RF Accuracy", f"{metrics['rf_accuracy']*100:.2f}%")
        col_mr4.metric("Deep Learning Net Acc", "55.72%")
        
        col_ag1, col_ag2 = st.columns(2)
        
        with col_ag1:
            with st.container(border=True):
                st.markdown("##### 📈 Real-Time Disease Query Popularity")
                df_act = pd.read_csv(ACTIVITY_FILE)
                disease_queries = df_act[df_act['target_type'] == 'Disease']
                
                if len(disease_queries) > 0:
                    counts = disease_queries['target'].value_counts().head(10)
                    fig_trend = px.bar(
                        x=counts.values,
                        y=counts.index,
                        orientation='h',
                        color=counts.values,
                        color_continuous_scale='Blues',
                        labels={'x': 'Diagnostic Queries Count', 'y': 'Conditions'},
                        height=280
                    )
                    fig_trend.update_layout(yaxis={'categoryorder':'total ascending'}, margin=dict(l=0,r=0,t=10,b=0))
                    st.plotly_chart(fig_trend, use_container_width=True)
                else:
                    st.info("No activity logs captured yet. Try running some diagnostics.")
                
        with col_ag2:
            with st.container(border=True):
                st.markdown("##### 👥 Age Demographics in Clinical Database")
                fig_age = px.histogram(
                    cleaned_df,
                    x='age',
                    nbins=12,
                    color_discrete_sequence=['#3B82F6'],
                    labels={'age': 'Patient Age Group'},
                    height=280
                )
                fig_age.update_layout(margin=dict(l=0,r=0,t=10,b=0))
                st.plotly_chart(fig_age, use_container_width=True)
                
        col_ag3, col_ag4 = st.columns(2)
        
        with col_ag3:
            with st.container(border=True):
                st.markdown("##### 🌡️ Symptom Feature Importances (Random Forest)")
                df_feats = pd.DataFrame({
                    'Feature Indicator': metrics['feature_names'],
                    'Weight': metrics['feature_importances']
                }).sort_values(by='Weight', ascending=True)
                
                fig_feats = px.bar(
                    df_feats,
                    x='Weight',
                    y='Feature Indicator',
                    orientation='h',
                    color='Weight',
                    color_continuous_scale='Reds',
                    height=280
                )
                fig_feats.update_layout(margin=dict(l=0,r=0,t=10,b=0))
                st.plotly_chart(fig_feats, use_container_width=True)
                
        with col_ag4:
            with st.container(border=True):
                st.markdown("##### 🧪 Predictive Algorithms Accuracies")
                model_accs = pd.DataFrame({
                    'Algorithm': ['Naive Bayes', 'Gradient Boosting', 'Random Forest', 'MLP Neural Network'],
                    'Accuracy (%)': [metrics['nb_accuracy'] * 100, metrics['gb_accuracy'] * 100, metrics['rf_accuracy'] * 100, 55.72]
                }).sort_values(by='Accuracy (%)', ascending=False)
                
                fig_models = px.bar(
                    model_accs,
                    x='Accuracy (%)',
                    y='Algorithm',
                    color='Accuracy (%)',
                    color_continuous_scale='Purples',
                    height=280,
                    text='Accuracy (%)'
                )
                fig_models.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
                fig_models.update_layout(margin=dict(l=0,r=0,t=10,b=0), xaxis_range=[0, 110])
                st.plotly_chart(fig_models, use_container_width=True)

    # -------------------------------------------------------------
    # SYSTEM CONFIG TAB
    # -------------------------------------------------------------
    elif choice == "⚙️ System Config":
        st.markdown("### ⚙️ System Administration Panel")
        st.write("Inspect logs, manage system credentials, and rebuild neural networks.")
        
        with st.container(border=True):
            st.markdown("##### 👥 Active Clinical Portal Users")
            users = load_users()
            df_users = pd.DataFrame.from_dict(users, orient='index').drop('password', axis=1)
            st.dataframe(df_users, use_container_width=True)
            
        with st.container(border=True):
            st.markdown("##### ⚙️ Execute Classifier Re-Training")
            st.write("Re-fits the Random Forest, Gradient Boosting, SVD, and MLP models based on the current databases.")
            
            if st.button("🚀 TRIGGER SYSTEM RE-TRAINING", type="primary", use_container_width=True):
                with st.spinner("Training ML pipelines..."):
                    import subprocess
                    train_script = os.path.join(SRC_DIR, 'train.py')
                    res = subprocess.run([sys.executable, train_script], cwd=PROJECT_ROOT, capture_output=True, text=True)
                    if res.returncode == 0:
                        st.success("Re-training complete! Refreshing database components...")
                        st.rerun()
                    else:
                        st.error(f"Training failed: {res.stderr}")
