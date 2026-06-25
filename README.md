# 🏥 MediCare AI: Personalized Healthcare Recommendation System

Welcome to **MediCare AI**, an advanced, full-stack machine learning and deep learning recommendation system developed to personalize medical diagnostics, medicine recommendations, and diet plans. 

This repository contains a structured, production-ready codebase built entirely with **Python**, **scikit-learn**, and **Streamlit**, integrating interactive analytical dashboards, NLP sentiment analyzers, and various recommendation algorithms.

---

## 📁 Project Architecture & Structure

```
healthcare_recommender/
│
├── data/                             # System Datasets
│   ├── Cleaned_Dataset.csv           # Clinical records for training disease predictor
│   ├── medicines.csv                 # Detailed records of 250+ drugs mapped to 116 diseases
│   ├── medicine_db.json              # Core treatment advice database (10 main diseases)
│   ├── user_ratings.csv              # Patient ratings (100 users, 1,000+ ratings)
│   ├── user_reviews.csv              # Patient text reviews for sentiment parsing
│   └── user_activity.csv             # Activity logs tracking patient clicks & queries
│
├── models/                           # Trained ML/DL Models (Pickles)
│   ├── disease_rf.pkl                # Random Forest disease classifier
│   ├── disease_gb.pkl                # Gradient Boosting disease classifier
│   ├── disease_nb.pkl                # Naive Bayes disease classifier
│   ├── disease_encoder.pkl           # Label Encoder for the 116 disease targets
│   ├── tfidf_vectorizer.pkl          # TF-IDF Vectorizer for description matching
│   ├── item_vectors.pkl              # Pre-calculated TF-IDF vectors for drugs
│   ├── svd_model.pkl                 # Collaborative SVD decomposition model
│   ├── user_embeddings.pkl           # Low-dimensional patient representations
│   ├── item_embeddings.pkl           # Low-dimensional medicine representations
│   ├── user_item_matrix.pkl          # Sparse matrix layout of user ratings
│   ├── nn_recommender.pkl            # MLP Deep Learning Neural Network classifier
│   ├── nn_features.pkl               # Feature layout for alignment during deployment
│   └── training_metrics.pkl          # Model accuracy and evaluation summaries
│
├── src/                              # Source Code Folder
│   ├── __init__.py
│   ├── generate_mock_data.py         # Mock databases generator script
│   ├── train.py                      # Models training and preprocessing pipeline
│   ├── recommender.py                # Main recommendation and diagnostic logic
│   ├── utils.py                      # Authentication and logging utilities
│   └── app.py                        # Streamlit web dashboard application
│
├── requirements.txt                  # System dependencies
└── README.md                         # Project documentation
```

---

## 🔬 Model Performance & Key Metrics

During model training, the following performance metrics were computed and saved:

| Model / Algorithm | Task | Feature Dimensions | Accuracy / Score |
| :--- | :--- | :--- | :--- |
| **Random Forest** | Disease Prediction | 8 patient features (Age, Symptoms, Vitals) | **31.43%** (116 distinct target classes) |
| **Gradient Boosting** | Disease Prediction | 8 patient features (Age, Symptoms, Vitals) | **27.14%** (116 distinct target classes) |
| **Naive Bayes** | Disease Prediction | 8 patient features (Age, Symptoms, Vitals) | **14.29%** (116 distinct target classes) |
| **TF-IDF + Cosine Similarity** | Content-based Drug Reco | 252 medicines, 385 distinct token vocabulary | Dynamic match percentage |
| **SVD Matrix Factorization** | Collaborative Filtering | 12 hidden user/item factor components | **31.62%** Explained Variance Ratio |
| **Multi-Layer Perceptron (MLP)** | Deep Learning Reco | 251 user and one-hot medicine features | **55.72%** Binary Classification Accuracy |

---

## ✨ Features Walkthrough

### 1. User Authentication & Profile Customization
* **JWT-Simulated Login & Registration**: Support for patient signup and account management.
* **Role-Based Access Control**: Different views and capabilities for:
  - `User` (Patient): Symptom diagnosis, medicine matching, review writing, context tips.
  - `Analyst`: Detailed analytics logs, correlation graphs, and model accuracy charts.
  - `Admin`: User management, system log monitoring, and one-click model re-training.
* **Medical Profile**: Users save their age, gender, allergies, and pre-existing conditions.

### 2. Disease Prediction Model
* Accepts patient symptoms (Fever, Cough, Fatigue, Difficulty Breathing) alongside age, gender, blood pressure, and cholesterol levels.
* Compares predictions from Random Forest, Gradient Boosting, and Naive Bayes in real time.
* Renders primary predicted disease with confidence level and displays **Top 5 Differential Diagnoses** in an interactive Plotly horizontal bar chart.

### 3. Treatment & Diet Recommender
* Fetches matching medications and intake dosages with emojis.
* Visualizes supportive recovery tips and warning thresholds.
* Generates custom side-by-side card lists for **Recommended Diet (Foods to Eat)** and **Foods to Avoid** matching the predicted diagnosis.

### 4. Content-Based Drug Matching
* Vectorizes medication categories and descriptive information using TF-IDF.
* Identifies similar medications based on Cosine Similarity (great for finding alternatives if one drug is out of stock or causes allergies).

### 5. Collaborative & Deep Learning Recommendations
* **Collaborative Filtering**: SVD models predict rating recommendations from similar patient ratings.
* **Deep Learning (MLP)**: A dense neural network evaluates age, gender, and drug features to predict the probability that a patient will like a medicine.
* **Hybrid Filter**: A weighted linear combination of content-based and collaborative scores.

### 6. NLP Review Sentiment Analysis
* Patients write reviews for any medication.
* Real-time lexicon NLP evaluates review text and scores it as `Positive`, `Neutral`, or `Negative`.
* Submits scores to a dynamic donut chart visualizing overall patient feedback sentiment distribution for that drug.

### 7. Context-Aware Wellness Advisories
* Dynamically generates health advisories based on the selected season (Winter, Spring, Summer, Autumn) combined with the user's age, allergies, location, and pre-existing conditions.

### 8. Interactive Analyst Reporting
* **Real-time Trend Chart**: Tracks the most searched diseases in the system using Plotly.
* **Distribution Histograms**: Visualizes patient age distributions.
* **Model Comparison Chart**: Compares diagnostic accuracies of all four algorithms.
* **Symptom Importance Chart**: Shows which symptoms influence Random Forest predictions the most.

---

## 🚀 How to Run the Project

### 1. Install Dependencies
Ensure you have Python 3.8+ installed. Install required packages using `pip`:
```bash
pip install -r healthcare_recommender/requirements.txt
```

### 2. Run the Training Pipeline (Optional)
The pre-trained models are already saved in the `models/` folder. If you want to re-train the models using the latest datasets:
```bash
python healthcare_recommender/src/train.py
```

### 3. Start the Streamlit Dashboard
Launch the web interface locally:
```bash
streamlit run healthcare_recommender/src/app.py
```

Open the local network URL (typically `http://localhost:8501`) in your browser to explore the dashboard!

---

## 🔒 Security & Medical Disclaimer
* **Disclaimer**: This system is designed as an educational tool and simulation dashboard for personalized recommendations. It does not replace professional medical advice, diagnostics, or treatment. Patients should always consult a licensed healthcare provider before starting any medication or diet plan.
