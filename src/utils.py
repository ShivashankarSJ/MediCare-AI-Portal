import json
import os
import pandas as pd
from datetime import datetime

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
USERS_FILE = os.path.join(PROJECT_ROOT, 'data', 'users.json')
ACTIVITY_FILE = os.path.join(PROJECT_ROOT, 'data', 'user_activity.csv')
REVIEWS_FILE = os.path.join(PROJECT_ROOT, 'data', 'user_reviews.csv')
RATINGS_FILE = os.path.join(PROJECT_ROOT, 'data', 'user_ratings.csv')

# 1. USER DATABASE
def load_users():
    if not os.path.exists(USERS_FILE):
        # Default users
        default_users = {
            'patient1': {
                'username': 'patient1',
                'password': 'password123',
                'role': 'User',
                'age': 30,
                'gender': 'female',
                'allergies': 'Penicillin',
                'pre_existing': 'Anxiety',
                'location': 'New York'
            },
            'analyst1': {
                'username': 'analyst1',
                'password': 'analyst123',
                'role': 'Analyst',
                'age': 40,
                'gender': 'male',
                'allergies': 'None',
                'pre_existing': 'None',
                'location': 'Chicago'
            },
            'admin1': {
                'username': 'admin1',
                'password': 'admin123',
                'role': 'Admin',
                'age': 35,
                'gender': 'male',
                'allergies': 'None',
                'pre_existing': 'None',
                'location': 'Houston'
            }
        }
        os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
        with open(USERS_FILE, 'w') as f:
            json.dump(default_users, f, indent=2)
        return default_users
        
    with open(USERS_FILE, 'r') as f:
        return json.load(f)

def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

def authenticate_user(username, password):
    users = load_users()
    if username in users and users[username]['password'] == password:
        return users[username]
    return None

def register_user(username, password, role, age, gender, allergies, pre_existing, location):
    users = load_users()
    if username in users:
        return False
        
    users[username] = {
        'username': username,
        'password': password,
        'role': role,
        'age': int(age),
        'gender': gender,
        'allergies': allergies,
        'pre_existing': pre_existing,
        'location': location
    }
    save_users(users)
    return True

# 2. ACTIVITY TRACKING
def log_activity(username, activity_type, target, target_type):
    # Lookup user ID or use hash
    user_id = abs(hash(username)) % 100 + 1
    new_act = {
        'user_id': user_id,
        'activity_type': activity_type,
        'target': target,
        'target_type': target_type,
        'timestamp': datetime.now().isoformat()
    }
    
    if os.path.exists(ACTIVITY_FILE):
        try:
            df = pd.read_csv(ACTIVITY_FILE)
            # Prevent infinite growing files in mock demo
            if len(df) > 5000:
                df = df.tail(1000)
            df = pd.concat([df, pd.DataFrame([new_act])], ignore_index=True)
        except:
            df = pd.DataFrame([new_act])
    else:
        df = pd.DataFrame([new_act])
        
    df.to_csv(ACTIVITY_FILE, index=False)

# 3. LOG RATINGS AND REVIEWS
def add_review(username, medicine_name, rating, review_text, sentiment):
    user_id = abs(hash(username)) % 100 + 1
    
    # Get medicine index ID
    meds = pd.read_csv(os.path.join(PROJECT_ROOT, 'data', 'medicines.csv'))
    med_match = meds[meds['Drug_Name'].str.lower() == medicine_name.lower()]
    if len(med_match) == 0:
        return False
    med_id = int(med_match.iloc[0]['index'])
    
    # 1. Log to user_ratings
    new_rating = {
        'user_id': user_id,
        'medicine_id': med_id,
        'rating': float(rating),
        'age': 30, # default/lookup
        'gender': 'female'
    }
    if os.path.exists(RATINGS_FILE):
        try:
            df_r = pd.read_csv(RATINGS_FILE)
            df_r = pd.concat([df_r, pd.DataFrame([new_rating])], ignore_index=True)
        except:
            df_r = pd.DataFrame([new_rating])
    else:
        df_r = pd.DataFrame([new_rating])
    df_r.to_csv(RATINGS_FILE, index=False)
    
    # 2. Log to user_reviews
    new_rev = {
        'user_id': user_id,
        'medicine_id': med_id,
        'rating': float(rating),
        'review_text': review_text,
        'sentiment': sentiment
    }
    if os.path.exists(REVIEWS_FILE):
        try:
            df_rev = pd.read_csv(REVIEWS_FILE)
            df_rev = pd.concat([df_rev, pd.DataFrame([new_rev])], ignore_index=True)
        except:
            df_rev = pd.DataFrame([new_rev])
    else:
        df_rev = pd.DataFrame([new_rev])
    df_rev.to_csv(REVIEWS_FILE, index=False)
    
    return True
