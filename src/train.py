import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
# Dependency-free text preprocessing

def train_models():
    print("="*60)
    print("STARTING TRAINING PIPELINE")
    print("="*60)
    
    SRC_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(SRC_DIR)
    DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
    MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # -------------------------------------------------------------
    # 1. DISEASE CLASSIFIER TRAINING
    # -------------------------------------------------------------
    print("\n1. Training Disease Classifiers...")
    df_disease = pd.read_csv(os.path.join(DATA_DIR, 'Cleaned_Dataset.csv'))
    
    # Map binary features
    binary_cols = ['fever', 'cough', 'fatigue', 'difficulty_breathing']
    for col in binary_cols:
        df_disease[col] = df_disease[col].map({'Yes': 1, 'No': 0})
        
    df_disease['gender'] = df_disease['gender'].map({'male': 1, 'female': 0})
    
    # Outcome variable & risk level mapping
    df_disease['outcome_variable'] = df_disease['outcome_variable'].map({'Positive': 1, 'Negative': 0})
    df_disease['risk_level'] = df_disease['risk_level'].map({'Low': 0, 'Medium': 1, 'High': 2})
    
    # Independent features for predictor (symptoms + age + gender + bp + cholesterol)
    X = df_disease[['fever', 'cough', 'fatigue', 'difficulty_breathing', 'age', 'gender', 'blood_pressure', 'cholesterol_level']]
    y = df_disease['disease']
    
    # Fit Label Encoder
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    # Model 1: Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf_model.predict(X_test))
    print(f"   Random Forest Accuracy: {rf_acc:.4f}")
    
    # Model 2: Gradient Boosting
    gb_model = GradientBoostingClassifier(n_estimators=50, random_state=42)
    gb_model.fit(X_train, y_train)
    gb_acc = accuracy_score(y_test, gb_model.predict(X_test))
    print(f"   Gradient Boosting Accuracy: {gb_acc:.4f}")
    
    # Model 3: Naive Bayes
    nb_model = GaussianNB()
    nb_model.fit(X_train, y_train)
    nb_acc = accuracy_score(y_test, nb_model.predict(X_test))
    print(f"   Naive Bayes Accuracy: {nb_acc:.4f}")
    
    # Save disease prediction models and label encoder
    with open(os.path.join(MODELS_DIR, 'disease_rf.pkl'), 'wb') as f:
        pickle.dump(rf_model, f)
    with open(os.path.join(MODELS_DIR, 'disease_gb.pkl'), 'wb') as f:
        pickle.dump(gb_model, f)
    with open(os.path.join(MODELS_DIR, 'disease_nb.pkl'), 'wb') as f:
        pickle.dump(nb_model, f)
    with open(os.path.join(MODELS_DIR, 'disease_encoder.pkl'), 'wb') as f:
        pickle.dump(le, f)
        
    # Save training metadata for analytics dashboard
    metrics = {
        'rf_accuracy': rf_acc,
        'gb_accuracy': gb_acc,
        'nb_accuracy': nb_acc,
        'feature_importances': rf_model.feature_importances_.tolist(),
        'feature_names': list(X.columns),
        'total_classes': len(le.classes_),
        'total_samples': len(df_disease)
    }
    with open(os.path.join(MODELS_DIR, 'training_metrics.pkl'), 'wb') as f:
        pickle.dump(metrics, f)
        
    # -------------------------------------------------------------
    # 2. CONTENT-BASED RECOMMENDATION TRAINING
    # -------------------------------------------------------------
    print("\n2. Training Content-Based Filtering...")
    df_meds = pd.read_csv(os.path.join(DATA_DIR, 'medicines.csv'))
    
    # Preprocess text
    def simple_stem(word):
        if len(word) < 4:
            return word
        for suffix in ['ing', 'ly', 'ment', 'able', 'ness', 'ity', 'es', 's']:
            if word.endswith(suffix):
                return word[:-len(suffix)]
        return word

    def stem(text):
        if not isinstance(text, str):
            return ""
        return " ".join([simple_stem(word) for word in text.split()])
    
    # Combine Reason and Description into tags
    df_meds['tags'] = df_meds['Reason'].astype(str) + " " + df_meds['Description'].astype(str)
    df_meds['tags'] = df_meds['tags'].apply(lambda x: x.lower())
    df_meds['tags'] = df_meds['tags'].apply(stem)
    
    # Fit TF-IDF Vectorizer (TfidfVectorizer from Personalized Reco System.txt)
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    item_vectors = vectorizer.fit_transform(df_meds['tags']).toarray()
    
    # Save TF-IDF Vectorizer and item vectors
    with open(os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl'), 'wb') as f:
        pickle.dump(vectorizer, f)
    with open(os.path.join(MODELS_DIR, 'item_vectors.pkl'), 'wb') as f:
        pickle.dump(item_vectors, f)
        
    print(f"   TF-IDF Item Vectors shape: {item_vectors.shape}")
    
    # -------------------------------------------------------------
    # 3. COLLABORATIVE FILTERING SVD TRAINING
    # -------------------------------------------------------------
    print("\n3. Training SVD Collaborative Filtering...")
    df_ratings = pd.read_csv(os.path.join(DATA_DIR, 'user_ratings.csv'))
    
    # Create user-item matrix
    user_item_matrix = df_ratings.pivot(index='user_id', columns='medicine_id', values='rating').fillna(3.0)
    
    # Apply TruncatedSVD (equivalent SVD technique for collaborative filtering)
    svd = TruncatedSVD(n_components=12, random_state=42)
    user_embeddings = svd.fit_transform(user_item_matrix)
    item_embeddings = svd.components_.T
    
    # Save matrices and components
    with open(os.path.join(MODELS_DIR, 'svd_model.pkl'), 'wb') as f:
        pickle.dump(svd, f)
    with open(os.path.join(MODELS_DIR, 'user_embeddings.pkl'), 'wb') as f:
        pickle.dump(user_embeddings, f)
    with open(os.path.join(MODELS_DIR, 'item_embeddings.pkl'), 'wb') as f:
        pickle.dump(item_embeddings, f)
    with open(os.path.join(MODELS_DIR, 'user_item_matrix.pkl'), 'wb') as f:
        pickle.dump(user_item_matrix, f)
        
    print(f"   TruncatedSVD reconstructed matrix coverage: {user_item_matrix.shape}")
    print(f"   SVD Explained Variance Ratio: {np.sum(svd.explained_variance_ratio_):.4f}")
    
    # -------------------------------------------------------------
    # 4. DEEP LEARNING (NEURAL NETWORK) RECOMMENDER TRAINING
    # -------------------------------------------------------------
    print("\n4. Training Deep Learning (Neural Network) Recommender...")
    # Prepare dataset for neural net rating prediction
    # Features: age, gender, medicine_id (one-hot), rating label (>=3.5 is 1, else 0)
    df_dl = df_ratings.copy()
    df_dl['gender'] = df_dl['gender'].map({'male': 1, 'female': 0})
    df_dl['like'] = (df_dl['rating'] >= 3.5).astype(int)
    
    # Get medicine index dummy features
    # Limit number of features to prevent excessive dimensionality
    med_dummies = pd.get_dummies(df_dl['medicine_id'], prefix='med')
    
    X_dl = pd.concat([df_dl[['age', 'gender']], med_dummies], axis=1)
    y_dl = df_dl['like']
    
    X_train_dl, X_test_dl, y_train_dl, y_test_dl = train_test_split(X_dl, y_dl, test_size=0.2, random_state=42)
    
    # Train neural network (Dense 128, Dense 64 architecture match)
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', solver='adam', max_iter=200, random_state=42)
    mlp.fit(X_train_dl, y_train_dl)
    dl_acc = accuracy_score(y_test_dl, mlp.predict(X_test_dl))
    print(f"   Neural Network Accuracy: {dl_acc:.4f}")
    
    # Save the Neural Network recommender
    with open(os.path.join(MODELS_DIR, 'nn_recommender.pkl'), 'wb') as f:
        pickle.dump(mlp, f)
    with open(os.path.join(MODELS_DIR, 'nn_features.pkl'), 'wb') as f:
        # Save columns layout to align inputs during deployment
        pickle.dump(list(X_dl.columns), f)
        
    print("="*60)
    print("ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
    print("="*60)

if __name__ == '__main__':
    train_models()
