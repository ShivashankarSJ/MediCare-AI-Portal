import pandas as pd
import numpy as np
import json
import random

def generate_data():
    # 1. Read diseases
    df_clean = pd.read_csv('healthcare_recommender/data/Cleaned_Dataset.csv')
    diseases = sorted(df_clean['disease'].unique())
    
    # Load the 10 diseases from medicine_db.json to align
    with open('healthcare_recommender/data/medicine_db.json', 'r', encoding='utf-8') as f:
        med_db = json.load(f)
        
    # We will generate a list of medicines
    medicines_list = []
    idx = 1
    
    # Generic templates for description generation for other diseases
    treatment_templates = {
        "cancer": [
            "Chemotherapy agent. Used under strict oncologist supervision. Common side effects include nausea and fatigue.",
            "Targeted therapy. Inhibits cancer cell growth by targeting specific proteins. Monitor blood counts regularly.",
            "Immunotherapy formulation. Boosts body's natural defenses to fight cancer cells."
        ],
        "infection": [
            "Antibiotic formulation. Inhibits bacterial cell wall synthesis. Complete the full course of treatment.",
            "Antiviral medication. Retards viral replication. Take with plenty of fluids.",
            "Antifungal agent. Targets fungal cell membrane. Apply or take as directed."
        ],
        "pain": [
            "Analgesic and anti-inflammatory. Relieves acute pain and reduces swelling. Take with food to avoid stomach upset.",
            "NSAID formulation. Targets inflammatory pathways. Do not exceed recommended dosage.",
            "Muscle relaxant. Relieves spasms and discomfort. May cause drowsiness."
        ],
        "chronic": [
            "Maintenance therapy. Helps regulate systemic functions. Take daily at the same time.",
            "Symptom management medication. Helps control flare-ups and improve quality of life.",
            "Beta-blocker or receptor antagonist. Helps regulate cardiovascular function."
        ],
        "neurology": [
            "Neurotransmitter regulator. Modulates brain activity to control symptoms. Do not stop abruptly.",
            "Anticonvulsant or stabilizer. Helps prevent nerve overexcitation. Follow dosage schedule carefully.",
            "Cognitive support agent. Helps slow progression of cognitive decline."
        ]
    }
    
    # Create medicines for all 116 diseases
    for d in diseases:
        if d in med_db:
            # Use the actual medicines from our database
            drugs = med_db[d]['medicines']
            for i, drug in enumerate(drugs):
                # Clean up emoji prefix if any
                clean_drug = drug.replace('💊 ', '').replace('💨 ', '').replace('💉 ', '').replace('💧 ', '').replace('🆘 ', '').split(' - ')[0]
                desc = f"Specialized treatment for {d}. " + (med_db[d]['dosage_instructions'][i % len(med_db[d]['dosage_instructions'])] if 'dosage_instructions' in med_db[d] else "Take as directed by doctor.")
                medicines_list.append({
                    'index': idx,
                    'Drug_Name': clean_drug,
                    'Reason': d,
                    'Description': desc
                })
                idx += 1
        else:
            # Generate realistic mock drugs for this disease
            name_lower = d.lower()
            if 'cancer' in name_lower or 'tumor' in name_lower or 'lymphoma' in name_lower or 'melanoma' in name_lower:
                cat = 'cancer'
                prefix = random.choice(['Onco', 'Cytax', 'Doxor', 'Imbru', 'Pembrol'])
                suffix = random.choice(['mab', 'nib', 'cin', 'star', 'trex'])
            elif 'infection' in name_lower or 'pneumonia' in name_lower or 'cholera' in name_lower or 'sepsis' in name_lower or 'tetanus' in name_lower or 'malaria' in name_lower or 'virus' in name_lower or 'hepatitis' in name_lower or 'measles' in name_lower or 'polio' in name_lower:
                cat = 'infection'
                prefix = random.choice(['Cipro', 'Amoxi', 'Clari', 'Azith', 'Acyc'])
                suffix = random.choice(['cillin', 'vir', 'mycin', 'zole', 'floxacin'])
            elif 'pain' in name_lower or 'arthritis' in name_lower or 'fibromyalgia' in name_lower or 'migraine' in name_lower or 'osteoarthritis' in name_lower or 'gout' in name_lower:
                cat = 'pain'
                prefix = random.choice(['Napro', 'Ibu', 'Cele', 'Sumat', 'Gaba'])
                suffix = random.choice(['profen', 'xib', 'triptan', 'pentin', 'xen'])
            elif 'dystrophy' in name_lower or 'sclerosis' in name_lower or 'palsy' in name_lower or 'dementia' in name_lower or 'alzheimer' in name_lower or 'parkinson' in name_lower or 'epilepsy' in name_lower or 'tourette' in name_lower:
                cat = 'neurology'
                prefix = random.choice(['Levod', 'Don', 'Donep', 'Valp', 'Lamo'])
                suffix = random.choice(['opa', 'ezil', 'roate', 'trigine', 'atine'])
            else:
                cat = 'chronic'
                prefix = random.choice(['Metfor', 'Lisin', 'Ator', 'Albu', 'Omep'])
                suffix = random.choice(['min', 'pril', 'statin', 'terol', 'prazole'])
                
            drug_name = f"{prefix}{suffix} 50mg"
            desc = random.choice(treatment_templates[cat]) + f" Specifically formulated for managing {d}."
            medicines_list.append({
                'index': idx,
                'Drug_Name': drug_name,
                'Reason': d,
                'Description': desc
            })
            idx += 1
            
            # Add a secondary drug for variety
            drug_name_2 = f"{prefix}{suffix} Plus"
            desc_2 = f"Combination therapy option for {d}. Helps enhance efficacy and manage symptoms of {d}."
            medicines_list.append({
                'index': idx,
                'Drug_Name': drug_name_2,
                'Reason': d,
                'Description': desc_2
            })
            idx += 1
            
    df_medicines = pd.DataFrame(medicines_list)
    df_medicines.to_csv('healthcare_recommender/data/medicines.csv', index=False)
    print(f"Generated medicines.csv: {len(df_medicines)} records")
    
    # 2. Generate user ratings
    num_users = 100
    ratings = []
    random.seed(42)
    np.random.seed(42)
    
    for uid in range(1, num_users + 1):
        # assign user demographic
        age = random.choice([20, 25, 30, 35, 45, 55, 65, 75])
        gender = random.choice(['male', 'female'])
        
        # User rates between 5 to 15 random medicines
        num_user_ratings = random.randint(5, 15)
        rated_meds = random.sample(list(df_medicines['index']), num_user_ratings)
        
        for mid in rated_meds:
            med_row = df_medicines[df_medicines['index'] == mid].iloc[0]
            reason = med_row['Reason']
            
            # Generate structured ratings
            # If disease aligns with demographics, give higher rating
            base_rating = 3.5
            if age > 50 and reason in ['Hypertension', 'Diabetes', 'Stroke', 'Atherosclerosis', 'Osteoporosis']:
                base_rating += 1.0
            if age < 30 and reason in ['Acne', 'Anxiety Disorders', 'Depression', 'Eczema']:
                base_rating += 1.0
                
            rating = np.clip(base_rating + np.random.normal(0, 0.5), 1.0, 5.0)
            ratings.append({
                'user_id': uid,
                'medicine_id': mid,
                'rating': round(rating, 1),
                'age': age,
                'gender': gender
            })
            
    df_ratings = pd.DataFrame(ratings)
    df_ratings.to_csv('healthcare_recommender/data/user_ratings.csv', index=False)
    print(f"Generated user_ratings.csv: {len(df_ratings)} records")
    
    # 3. Generate user reviews
    review_templates_pos = [
        "This medicine is highly effective and helped me recover fast.",
        "Excellent response! My symptoms cleared up in a few days.",
        "Very satisfied with this medication, minor side effects but worth it.",
        "Worked exactly as expected, highly recommend.",
        "Great relief from symptoms, would recommend to others."
    ]
    review_templates_neg = [
        "Felt dizzy and had bad side effects after taking it.",
        "Did not work for me, symptoms persisted.",
        "Extremely slow recovery, not effective.",
        "Had an allergic reaction, had to stop immediately.",
        "Not satisfied, too expensive and ineffective."
    ]
    review_templates_neu = [
        "It worked okay but took a long time to see results.",
        "Average medicine, symptoms improved slightly.",
        "Decent effectiveness but had some mild fatigue.",
        "It is fine, does the job but nothing special.",
        "Standard medication, neither outstanding nor bad."
    ]
    
    reviews = []
    for index, row in df_ratings.iterrows():
        rating = row['rating']
        if rating >= 4.0:
            text = random.choice(review_templates_pos)
            sentiment = "Positive"
        elif rating <= 2.5:
            text = random.choice(review_templates_neg)
            sentiment = "Negative"
        else:
            text = random.choice(review_templates_neu)
            sentiment = "Neutral"
            
        reviews.append({
            'user_id': int(row['user_id']),
            'medicine_id': int(row['medicine_id']),
            'rating': row['rating'],
            'review_text': text,
            'sentiment': sentiment
        })
        
    df_reviews = pd.DataFrame(reviews)
    df_reviews.to_csv('healthcare_recommender/data/user_reviews.csv', index=False)
    print(f"Generated user_reviews.csv: {len(df_reviews)} records")
    
    # 4. Generate user activity log
    activities = []
    actions = ['Search', 'Click', 'Recommend', 'Rating', 'Review']
    for i in range(1000):
        uid = random.randint(1, num_users)
        act = random.choice(actions)
        # Select random disease or medicine
        if random.random() > 0.5:
            target = random.choice(diseases)
            target_type = 'Disease'
        else:
            target = random.choice(list(df_medicines['Drug_Name']))
            target_type = 'Medicine'
            
        timestamp = pd.Timestamp.now() - pd.Timedelta(days=random.randint(0, 30), hours=random.randint(0, 23), minutes=random.randint(0, 59))
        activities.append({
            'user_id': uid,
            'activity_type': act,
            'target': target,
            'target_type': target_type,
            'timestamp': timestamp.isoformat()
        })
        
    df_activities = pd.DataFrame(activities)
    df_activities.to_csv('healthcare_recommender/data/user_activity.csv', index=False)
    print(f"Generated user_activity.csv: {len(df_activities)} records")

if __name__ == '__main__':
    generate_data()
