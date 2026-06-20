"""
CricPredict — Advanced Ensemble Model (XGBoost + RandomForest)
Features: Recent Form, H2H, Venue Win%, Toss Impact, Overall Strength
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, VotingClassifier  # ← CHANGE 1: added
import xgboost as xgb
import pickle, warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("   CricPredict — Ensemble Training")          # ← CHANGE 2: title updated
print("=" * 50)

# ── 1. LOAD & CLEAN ──────────────────────────────
df = pd.read_csv('matches.csv')

df.replace({
    'Delhi Daredevils': 'Delhi Capitals',
    'Kings XI Punjab': 'Punjab Kings',
    'Deccan Chargers': 'Sunrisers Hyderabad',
    'Royal Challengers Bangalore': 'Royal Challengers Bengaluru',
    'Feroz Shah Kotla': 'Arun Jaitley Stadium',
    'Feroz Shah Kotla Ground': 'Arun Jaitley Stadium',
    'Sardar Patel Stadium, Motera': 'Narendra Modi Stadium',
    'MA Chidambaram Stadium, Chepauk': 'MA Chidambaram Stadium',
    'Punjab Cricket Association Stadium, Mohali': 'IS Bindra Stadium',
    'Punjab Cricket Association IS Bindra Stadium, Mohali': 'IS Bindra Stadium',
    'Rajiv Gandhi International Stadium, Uppal': 'Rajiv Gandhi International Stadium',
    'M. Chinnaswamy Stadium': 'M Chinnaswamy Stadium',
}, inplace=True)

TEAMS = ['Mumbai Indians','Chennai Super Kings','Royal Challengers Bengaluru',
         'Kolkata Knight Riders','Rajasthan Royals','Delhi Capitals',
         'Punjab Kings','Sunrisers Hyderabad','Lucknow Super Giants','Gujarat Titans']

STADIUMS = ['Wankhede Stadium','MA Chidambaram Stadium','M Chinnaswamy Stadium',
            'Eden Gardens','Sawai Mansingh Stadium','Arun Jaitley Stadium',
            'IS Bindra Stadium','Rajiv Gandhi International Stadium',
            'Ekana Cricket Stadium','Narendra Modi Stadium']

df = df[df['team1'].isin(TEAMS) & df['team2'].isin(TEAMS)]
df = df[df['winner'].notna() & (df['result'] != 'no result')]
df = df.sort_values('date').reset_index(drop=True)
print(f"✅ Loaded {len(df)} matches | {df['season'].nunique()} seasons")

# ── 2. FEATURE ENGINEERING ───────────────────────
def recent_form(data, team, idx, n=5):
    past = data.iloc[:idx]
    tm = past[(past['team1']==team)|(past['team2']==team)].tail(n)
    return round((tm['winner']==team).sum()/len(tm), 3) if len(tm) else 0.5

def h2h_ratio(data, t1, t2, idx):
    past = data.iloc[:idx]
    h = past[((past['team1']==t1)&(past['team2']==t2))|((past['team1']==t2)&(past['team2']==t1))]
    return round((h['winner']==t1).sum()/len(h), 3) if len(h) else 0.5

def venue_wr(data, team, venue, idx):
    past = data.iloc[:idx]
    vm = past[((past['team1']==team)|(past['team2']==team))&(past['venue']==venue)]
    return round((vm['winner']==team).sum()/len(vm), 3) if len(vm) else 0.5

def overall_wr(data, team, idx):
    past = data.iloc[:idx]
    pl = past[(past['team1']==team)|(past['team2']==team)]
    return round((pl['winner']==team).sum()/len(pl), 3) if len(pl) else 0.5

def toss_wr(data, team, idx):
    past = data.iloc[:idx]
    tw = past[past['toss_winner']==team].tail(10)
    return round((tw['winner']==team).sum()/len(tw), 3) if len(tw) else 0.5

print("⚙️  Building engineered features...")
rows = []
for idx, row in df.iterrows():
    t1, t2, venue = row['team1'], row['team2'], row['venue']
    tw, td = row['toss_winner'], row['toss_decision']
    t1f = recent_form(df, t1, idx)
    t2f = recent_form(df, t2, idx)
    rows.append({
        'team1': t1, 'team2': t2, 'venue': venue,
        'toss_winner': tw, 'toss_decision': td,
        't1_form':    t1f,
        't2_form':    t2f,
        'form_diff':  round(t1f - t2f, 3),
        'h2h_t1':     h2h_ratio(df, t1, t2, idx),
        't1_venue':   venue_wr(df, t1, venue, idx),
        't2_venue':   venue_wr(df, t2, venue, idx),
        't1_overall': overall_wr(df, t1, idx),
        't2_overall': overall_wr(df, t2, idx),
        't1_toss':    toss_wr(df, t1, idx),
        't2_toss':    toss_wr(df, t2, idx),
        'toss_t1':    1 if tw == t1 else 0,
        'bat_first':  1 if td == 'bat' else 0,
        'winner':     row['winner']
    })

feat_df = pd.DataFrame(rows)
print(f"✅ Features ready for {len(feat_df)} matches")

# ── 3. ENCODE ────────────────────────────────────
CAT = ['team1','team2','venue','toss_winner','toss_decision']
NUM = ['t1_form','t2_form','form_diff','h2h_t1',
       't1_venue','t2_venue','t1_overall','t2_overall',
       't1_toss','t2_toss','toss_t1','bat_first']

encoders = {}
X = feat_df[CAT + NUM].copy()
for col in CAT:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

target_enc = LabelEncoder()
y = target_enc.fit_transform(feat_df['winner'].astype(str))

# ── 4. TRAIN ─────────────────────────────────────  ← CHANGE 3: Ensemble replace
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

xgb_clf = xgb.XGBClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.08,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric='mlogloss', random_state=42, n_jobs=-1
)

rf_clf = RandomForestClassifier(
    n_estimators=300, max_depth=8, min_samples_split=4,
    class_weight='balanced', random_state=42, n_jobs=-1
)

print("🚀 Training Ensemble (XGBoost + RandomForest)...")
model = VotingClassifier(
    estimators=[('xgb', xgb_clf), ('rf', rf_clf)],
    voting='soft'
)
model.fit(X_train, y_train)

# ── 5. EVALUATE ──────────────────────────────────
acc = accuracy_score(y_test, model.predict(X_test))
cv  = cross_val_score(model, X, y, cv=5, scoring='accuracy')

print(f"\n{'='*50}")
print(f"  Test Accuracy : {acc*100:.1f}%")
print(f"  CV Accuracy   : {cv.mean()*100:.1f}% ± {cv.std()*100:.1f}%")
print(f"{'='*50}")

# Feature importance — XGBoost leg மட்டும் காட்டும்
try:
    imp = sorted(zip(CAT+NUM, model.estimators_[0].feature_importances_),
                 key=lambda x: x[1], reverse=True)
    print("\n📊 Top Features (XGBoost leg):")
    for f, v in imp[:5]:
        print(f"  {f:<18} {v:.3f}  {'█'*int(v*80)}")
except Exception:
    print("\n📊 Feature importance: model.estimators_ la check pannunga")

# ── 6. SAVE ──────────────────────────────────────
with open('ipl_model.pkl', 'wb') as f:
    pickle.dump({
        'model': model, 'encoders': encoders, 'target_encoder': target_enc,
        'cat_features': CAT, 'num_features': NUM,
        'model_type': 'Ensemble',              # ← updated
        'test_accuracy': round(acc*100, 1),
        'cv_accuracy': round(cv.mean()*100, 1),
    }, f)

print(f"\n✅ Model saved! Accuracy: {acc*100:.1f}%")
print("🏏 Run: python app.py")