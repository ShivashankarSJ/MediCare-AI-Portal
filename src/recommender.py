import pandas as pd
import numpy as np
import pickle
import json
import os

# Base paths
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

# Define globals to prevent NameError if loading fails
disease_encoder = None
disease_rf = None
disease_gb = None
disease_nb = None
tfidf_vectorizer = None
item_vectors = None
svd_model = None
user_embeddings = None
item_embeddings = None
user_item_matrix = None
nn_recommender = None
nn_features = None
medicines_df = None
medicine_db = None

# Load files
def load_resources():
    global disease_encoder, disease_rf, disease_gb, disease_nb, tfidf_vectorizer, item_vectors, svd_model, user_embeddings, item_embeddings, user_item_matrix, nn_recommender, nn_features, medicines_df, medicine_db
    
    # Load dataframes & json
    medicines_df = pd.read_csv(os.path.join(DATA_DIR, 'medicines.csv'))
    with open(os.path.join(DATA_DIR, 'medicine_db.json'), 'r', encoding='utf-8') as f:
        medicine_db = json.load(f)
        
    # Load pickle models
    with open(os.path.join(MODELS_DIR, 'disease_encoder.pkl'), 'rb') as f:
        disease_encoder = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'disease_rf.pkl'), 'rb') as f:
        disease_rf = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'disease_gb.pkl'), 'rb') as f:
        disease_gb = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'disease_nb.pkl'), 'rb') as f:
        disease_nb = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl'), 'rb') as f:
        tfidf_vectorizer = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'item_vectors.pkl'), 'rb') as f:
        item_vectors = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'svd_model.pkl'), 'rb') as f:
        svd_model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'user_embeddings.pkl'), 'rb') as f:
        user_embeddings = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'item_embeddings.pkl'), 'rb') as f:
        item_embeddings = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'user_item_matrix.pkl'), 'rb') as f:
        user_item_matrix = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'nn_recommender.pkl'), 'rb') as f:
        nn_recommender = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'nn_features.pkl'), 'rb') as f:
        nn_features = pickle.load(f)

# Initialize on import
try:
    load_resources()
except Exception as e:
    import traceback
    print(f"Error loading resources in recommender.py: {e}")
    traceback.print_exc()

# 1. Disease Prediction
def predict_disease(features_dict, model_type='rf'):
    # Prepare input DataFrame
    input_df = pd.DataFrame([features_dict])
    
    # Map model type
    if model_type == 'rf':
        model = disease_rf
    elif model_type == 'gb':
        model = disease_gb
    else:
        model = disease_nb
        
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    
    predicted_disease = disease_encoder.classes_[prediction]
    
    pred_positions = np.where(model.classes_ == prediction)[0]
    if len(pred_positions) > 0:
        confidence = float(probabilities[pred_positions[0]] * 100)
    else:
        confidence = float(np.max(probabilities) * 100)
    
    # Get top 5 predictions
    top_5_idx = np.argsort(probabilities)[-5:][::-1]
    top_5_predictions = []
    
    for idx in top_5_idx:
        class_code = model.classes_[idx]
        disease_name = disease_encoder.classes_[class_code]
        conf = float(probabilities[idx] * 100)
        top_5_predictions.append({
            'disease': disease_name,
            'confidence': round(conf, 2)
        })
        
    return predicted_disease, confidence, top_5_predictions

# 2. Medicine & Treatment recommendation
def get_treatment_details(disease):
    if disease in medicine_db:
        # Return fully detailed records from medicine_db.json
        return medicine_db[disease]
    else:
        # Generate dynamically from medicines.csv for other 106 diseases
        matching_meds = medicines_df[medicines_df['Reason'] == disease]
        
        if len(matching_meds) > 0:
            med_list = [f"💊 {row['Drug_Name']} - As prescribed by doctor" for _, row in matching_meds.iterrows()]
            advice_list = [
                "🛏️ REST: Maintain a regular sleep schedule and reduce physical strain.",
                "💧 HYDRATION: Drink plenty of water and clear fluids throughout the day.",
                "🥦 DIET: Keep a balanced nutrition intake rich in vitamins and fiber.",
                "🩺 MONITOR: Track symptoms daily and note any sudden changes."
            ]
            dosage_inst = [
                "⏰ Take medications strictly according to the prescription timeline.",
                "🍽️ Can be taken with meals to reduce any potential stomach upset.",
                "⚠️ Complete the full recommended course; do not stop early."
            ]
            
            # Categories based on disease name
            disease_lower = disease.lower()
            if 'cancer' in disease_lower or 'tumor' in disease_lower:
                foods_eat = ["Green tea", "Berries", "Broccoli", "Garlic", "Nuts"]
                foods_avoid = ["Processed meats", "Sugary drinks", "Deep fried foods", "Refined grains"]
                recovery = "Varies depending on treatment stage (chemo, radiation, surgery)"
                see_doctor = "Keep all scheduled oncology appointments; seek help immediately for fever >100.4°F"
            elif 'diabetes' in disease_lower or 'hyperglycemia' in disease_lower:
                foods_eat = ["Leafy greens", "Beans", "Oatmeal", "Chia seeds", "Avocados"]
                foods_avoid = ["White bread", "Sweetened beverages", "White rice", "Fruit juices"]
                recovery = "Chronic condition requiring ongoing lifestyle management"
                see_doctor = "If blood sugar is persistently above 300 mg/dL or below 70 mg/dL"
            elif 'hypertension' in disease_lower or 'heart' in disease_lower or 'stroke' in disease_lower:
                foods_eat = ["Bananas", "Leafy greens", "Oats", "Berries", "Garlic"]
                foods_avoid = ["Salty snacks", "Canned soups", "Pickles", "Processed meats", "Alcohol"]
                recovery = "Chronic condition - requires daily BP monitoring and medication adherence"
                see_doctor = "BP exceeds 180/120, or accompanied by chest pain, shortness of breath"
            else:
                foods_eat = ["Leafy greens", "Fresh fruits", "Whole grains", "Lean proteins"]
                foods_avoid = ["Processed foods", "High sodium snacks", "Excessive sugars", "Alcohol"]
                recovery = "Typically 1-2 weeks depending on severity"
                see_doctor = "If symptoms worsen, high fever persists for >3 days, or breathing issues occur"
                
            return {
                'medicines': med_list,
                'dosage_instructions': dosage_inst,
                'advice': advice_list,
                'foods_to_eat': foods_eat,
                'foods_to_avoid': foods_avoid,
                'recovery_time': recovery,
                'when_to_see_doctor': see_doctor
            }
        else:
            # Absolute fallback
            return {
                'medicines': ["⚕️ Consult doctor for specific prescription"],
                'dosage_instructions': ["⏰ Take as directed by your primary care physician."],
                'advice': ["📞 Schedule an appointment with a healthcare provider.", "🛏️ Get adequate rest and drink plenty of fluids."],
                'foods_to_eat': ["Balanced meals", "Fresh fruits", "Vegetables"],
                'foods_to_avoid': ["Processed foods", "Alcohol", "Sugary drinks"],
                'recovery_time': "Consult doctor",
                'when_to_see_doctor': "If symptoms worsen or do not improve in 3 days"
            }

# 3. Content-Based Recommendation (Drug similarity)
def content_based_recommend(medicine_name, num_recos=5):
    # Find index of medicine
    med_matches = medicines_df[medicines_df['Drug_Name'].str.lower() == medicine_name.lower()]
    if len(med_matches) == 0:
        return pd.DataFrame()
        
    med_idx = med_matches.index[0]
    
    # Calculate cosine similarities (using the saved item vectors)
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity([item_vectors[med_idx]], item_vectors)[0]
    
    # Get top items
    top_indices = np.argsort(similarities)[-(num_recos + 1):][::-1]
    
    recommendations = []
    for idx in top_indices:
        if idx == med_idx:
            continue
        row = medicines_df.iloc[idx]
        recommendations.append({
            'Drug_Name': row['Drug_Name'],
            'Reason': row['Reason'],
            'Description': row['Description'],
            'Similarity': round(similarities[idx] * 100, 2)
        })
        
    return pd.DataFrame(recommendations).head(num_recos)

# 4. Collaborative Filtering Recommendation
def collaborative_recommend(user_id, num_recos=5):
    # Ensure user_id is in pivot table
    if user_id not in user_item_matrix.index:
        # Cold start fallback - recommend overall top rated medicines
        df_ratings = pd.read_csv(os.path.join(DATA_DIR, 'user_ratings.csv'))
        top_meds = df_ratings.groupby('medicine_id')['rating'].mean().sort_values(ascending=False).head(num_recos)
        reco_meds = medicines_df[medicines_df['index'].isin(top_meds.index)]
        return reco_meds[['Drug_Name', 'Reason', 'Description']]
        
    # User embeddings & Item embeddings projection
    user_idx = user_item_matrix.index.get_loc(user_id)
    u_embedding = user_embeddings[user_idx]
    
    # Reconstruct predictions
    predicted_ratings = np.dot(u_embedding, item_embeddings.T)
    
    # Get medicines the user hasn't rated yet
    user_ratings = user_item_matrix.loc[user_id]
    unrated_indices = np.where(user_ratings.isna() | (user_ratings == 3.0))[0] # treat fillna values as unrated or default
    
    # Sort unrated
    sorted_unrated = unrated_indices[np.argsort(predicted_ratings[unrated_indices])[::-1]]
    
    recommendations = []
    for idx in sorted_unrated[:num_recos]:
        # get medicine index ID
        med_id = user_item_matrix.columns[idx]
        med_row = medicines_df[medicines_df['index'] == med_id].iloc[0]
        recommendations.append({
            'Drug_Name': med_row['Drug_Name'],
            'Reason': med_row['Reason'],
            'Description': med_row['Description'],
            'Predicted_Rating': round(float(predicted_ratings[idx]), 2)
        })
        
    return pd.DataFrame(recommendations)

# 5. Hybrid Recommendation
def hybrid_recommend(user_id, medicine_name, num_recos=5):
    # Combines SVD prediction score and TF-IDF similarity score
    # First get content recommendation scores
    med_matches = medicines_df[medicines_df['Drug_Name'].str.lower() == medicine_name.lower()]
    if len(med_matches) == 0:
        return collaborative_recommend(user_id, num_recos)
        
    med_idx = med_matches.index[0]
    
    from sklearn.metrics.pairwise import cosine_similarity
    content_scores = cosine_similarity([item_vectors[med_idx]], item_vectors)[0]
    
    # Now get SVD collaborative prediction scores for user
    collab_scores = np.zeros(len(medicines_df))
    if user_id in user_item_matrix.index:
        user_idx = user_item_matrix.index.get_loc(user_id)
        u_embedding = user_embeddings[user_idx]
        collab_preds = np.dot(u_embedding, item_embeddings.T)
        # Normalize collab scores to [0, 1] range
        collab_preds = (collab_preds - collab_preds.min()) / (collab_preds.max() - collab_preds.min() + 1e-6)
        
        # Align with medicines_df indices
        for idx, med_id in enumerate(user_item_matrix.columns):
            matching_rows = medicines_df[medicines_df['index'] == med_id]
            if len(matching_rows) > 0:
                med_df_idx = matching_rows.index[0]
                collab_scores[med_df_idx] = collab_preds[idx]
        
    # Hybrid Score (weights: 50% content, 50% collaborative)
    hybrid_scores = 0.5 * content_scores + 0.5 * collab_scores
    
    # Exclude current medicine
    hybrid_scores[med_idx] = -1.0
    
    top_indices = np.argsort(hybrid_scores)[-num_recos:][::-1]
    
    recommendations = []
    for idx in top_indices:
        row = medicines_df.iloc[idx]
        recommendations.append({
            'Drug_Name': row['Drug_Name'],
            'Reason': row['Reason'],
            'Description': row['Description'],
            'Match_Score': round(hybrid_scores[idx] * 100, 2)
        })
        
    return pd.DataFrame(recommendations)

# 6. Deep Learning Recommender
def nn_recommend(user_id, age, gender, num_recos=5):
    # Construct input dataframe matching nn_features layout
    # Gender: male -> 1, female -> 0
    gender_val = 1 if gender == 'male' else 0
    
    # Load ratings to see which ones are available
    df_ratings = pd.read_csv(os.path.join(DATA_DIR, 'user_ratings.csv'))
    
    predictions = []
    # Loop over all unique medicine IDs in medicines.csv
    for idx, row in medicines_df.iterrows():
        med_id = row['index']
        
        # Build one-hot encoding row match
        input_row = {f: 0 for f in nn_features}
        input_row['age'] = age
        input_row['gender'] = gender_val
        
        med_col = f"med_{med_id}"
        if med_col in input_row:
            input_row[med_col] = 1
            
        input_df = pd.DataFrame([input_row])
        # Predict probability of liking (class 1)
        prob = nn_recommender.predict_proba(input_df)[0][1]
        
        predictions.append({
            'Drug_Name': row['Drug_Name'],
            'Reason': row['Reason'],
            'Description': row['Description'],
            'Liking_Probability': round(prob * 100, 2)
        })
        
    df_pred = pd.DataFrame(predictions)
    return df_pred.sort_values(by='Liking_Probability', ascending=False).head(num_recos)

# 7. Sentiment Analyzer (Lexicon-based)
def analyze_sentiment(text):
    # Lexicons
    positive_words = {'effective', 'cured', 'satisfied', 'great', 'fast', 'improvement', 'relief', 'good', 'helped', 'happy', 'recovering', 'healed', 'safe'}
    negative_words = {'side effect', 'dizzy', 'allergy', 'allergic', 'bad', 'worse', 'vomit', 'nausea', 'vomiting', 'headache', 'drowsy', 'ineffective', 'poor', 'expensive', 'useless'}
    
    text_lower = text.lower()
    pos_count = sum(1 for w in positive_words if w in text_lower)
    neg_count = sum(1 for w in negative_words if w in text_lower)
    
    # Adjust for double counts or negation
    negations = {'no', 'not', 'never', 'neither', 'nor', 'dont'}
    has_negation = any(neg in text_lower.split() for neg in negations)
    
    score = pos_count - neg_count
    if has_negation:
        score = -score  # invert simple sentiment if negation present
        
    if score > 0:
        sentiment = 'Positive'
        confidence = 0.5 + min(score * 0.1, 0.45)
    elif score < 0:
        sentiment = 'Negative'
        confidence = 0.5 + min(abs(score) * 0.1, 0.45)
    else:
        sentiment = 'Neutral'
        confidence = 0.5
        
    return sentiment, round(confidence * 100, 2)

# 8. Context-Aware Recommendations
def get_context_aware_tips(age, gender, allergies, pre_existing, location, season):
    tips = []
    
    # Season base advice
    if season == 'Winter':
        tips.append("❄️ **Winter Alert**: Flu activity peaks in winter. Keep warm, sanitize your hands regularly, and consider getting your annual flu shot.")
    elif season == 'Spring':
        tips.append("🌸 **Allergy Season**: High pollen counts can trigger asthma and allergic rhinitis. Keep doors/windows closed during high pollen times.")
    elif season == 'Summer':
        tips.append("☀️ **Heat Safety**: Avoid dehydration which can elevate blood pressure and heart rate. Drink 10-12 glasses of water daily.")
    else:
        tips.append("🍂 **Autumn Wellness**: Temperature shifts can cause respiratory tract flareups. Maintain vitamin intake and dress in layers.")
        
    # Profile specific advice
    if age > 60:
        tips.append("👴 **Senior Health Tip**: Focus on bone density and cardio wellness. Include low-impact exercises like walking, and monitor blood pressure weekly.")
    if 'allergy' in allergies.lower() or len(allergies.strip()) > 3:
        tips.append(f"⚠️ **Allergy Warning**: Always double check medication ingredient lists for known allergens: *{allergies}*.")
    if 'diabetes' in pre_existing.lower() or 'sugar' in pre_existing.lower():
        tips.append("🍭 **Diabetes Management**: Prioritize low glycemic index meals and check blood sugar twice daily. Avoid high carb, processed snacks.")
    if 'hypertension' in pre_existing.lower() or 'heart' in pre_existing.lower():
        tips.append("🧂 **Cardiac Health**: Reduce salt intake to under 1500mg daily. Engage in moderate cardiovascular exercise (30 mins walk).")
        
    # Location base advice
    if location.lower() in ['delhi', 'beijing', 'mumbai', 'los angeles', 'pollution']:
        tips.append("🌫️ **Air Quality Advisory**: High outdoor particulate matter detected. Consider wearing a mask outdoors if you suffer from respiratory issues.")
        
    return tips
