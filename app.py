from flask import Flask, render_template, request, jsonify
import sqlite3, pickle, pandas as pd, numpy as np, struct, random
from weather_pitch import get_weather, get_pitch_report, VENUE_INFO

app = Flask(__name__)
DB_PATH = 'predictions.db'

# ── Load Model ────────────────────────────────────────────
with open('ipl_model.pkl', 'rb') as f:
    md = pickle.load(f)

model      = md['model']
encoders   = md['encoders']
target_enc = md['target_encoder']
MODEL_TYPE = md.get('model_type', 'RandomForest')
MODEL_ACC  = md.get('test_accuracy', None)
CAT        = md.get('cat_features', ['team1','team2','venue','toss_winner','toss_decision'])
NUM        = md.get('num_features', [])

# ── Constants ─────────────────────────────────────────────
ALL_TEAMS = [
    'Mumbai Indians','Chennai Super Kings','Royal Challengers Bengaluru',
    'Kolkata Knight Riders','Rajasthan Royals','Delhi Capitals',
    'Punjab Kings','Sunrisers Hyderabad','Lucknow Super Giants','Gujarat Titans'
]
TEAM_ABBR = {
    'Mumbai Indians':'MI','Chennai Super Kings':'CSK',
    'Royal Challengers Bengaluru':'RCB','Kolkata Knight Riders':'KKR',
    'Rajasthan Royals':'RR','Delhi Capitals':'DC',
    'Punjab Kings':'PBKS','Sunrisers Hyderabad':'SRH',
    'Lucknow Super Giants':'LSG','Gujarat Titans':'GT'
}
TEAM_COLORS = {
    'MI':'#004BA0','CSK':'#F5C900','RCB':'#CC0000','KKR':'#3A225D',
    'RR':'#EA1A85','DC':'#0078BC','PBKS':'#D71920','SRH':'#FF6600',
    'LSG':'#A4C639','GT':'#1C1C1C'
}
POINTS_TABLE = [
    {"pos":1,"abbr":"SRH","pts":16},{"pos":2,"abbr":"PBKS","pts":14},
    {"pos":3,"abbr":"RCB","pts":12},{"pos":4,"abbr":"CSK","pts":12},
    {"pos":5,"abbr":"MI","pts":10}, {"pos":6,"abbr":"KKR","pts":10},
    {"pos":7,"abbr":"RR","pts":8},  {"pos":8,"abbr":"LSG","pts":8},
    {"pos":9,"abbr":"GT","pts":6},  {"pos":10,"abbr":"DC","pts":4}
]

# ── Load & Prepare Match Data ─────────────────────────────
_df = pd.read_csv('matches.csv')
_df.replace({
    'Delhi Daredevils':'Delhi Capitals','Kings XI Punjab':'Punjab Kings',
    'Deccan Chargers':'Sunrisers Hyderabad',
    'Royal Challengers Bangalore':'Royal Challengers Bengaluru',
    'Feroz Shah Kotla':'Arun Jaitley Stadium',
    'Feroz Shah Kotla Ground':'Arun Jaitley Stadium',
    'Sardar Patel Stadium, Motera':'Narendra Modi Stadium',
    'MA Chidambaram Stadium, Chepauk':'MA Chidambaram Stadium',
    'Punjab Cricket Association Stadium, Mohali':'IS Bindra Stadium',
    'Punjab Cricket Association IS Bindra Stadium, Mohali':'IS Bindra Stadium',
    'Rajiv Gandhi International Stadium, Uppal':'Rajiv Gandhi International Stadium',
    'M. Chinnaswamy Stadium':'M Chinnaswamy Stadium',
}, inplace=True)
_df = _df[_df['winner'].notna() & (_df['result'] != 'no result')]
MDF = _df.sort_values('date').reset_index(drop=True)
VENUES = sorted(MDF['venue'].dropna().unique().tolist())

# ── Feature Helpers ───────────────────────────────────────
def _form(team, n=5):
    tm = MDF[(MDF['team1']==team)|(MDF['team2']==team)].tail(n)
    return round((tm['winner']==team).sum()/len(tm), 3) if len(tm) else 0.5

def _h2h(t1, t2):
    h = MDF[((MDF['team1']==t1)&(MDF['team2']==t2))|((MDF['team1']==t2)&(MDF['team2']==t1))]
    return round((h['winner']==t1).sum()/len(h), 3) if len(h) else 0.5

def _venue(team, venue):
    vm = MDF[((MDF['team1']==team)|(MDF['team2']==team))&(MDF['venue']==venue)]
    return round((vm['winner']==team).sum()/len(vm), 3) if len(vm) else 0.5

def _overall(team):
    pl = MDF[(MDF['team1']==team)|(MDF['team2']==team)]
    return round((pl['winner']==team).sum()/len(pl), 3) if len(pl) else 0.5

def _toss(team):
    tw = MDF[MDF['toss_winner']==team].tail(10)
    return round((tw['winner']==team).sum()/len(tw), 3) if len(tw) else 0.5

def get_h2h(t1, t2):
    h = MDF[((MDF['team1']==t1)&(MDF['team2']==t2))|((MDF['team1']==t2)&(MDF['team2']==t1))]
    if len(h) == 0:
        return {'total':0,'t1_wins':0,'t2_wins':0,'t1':t1,'t2':t2}
    return {
        'total': len(h),
        't1_wins': int((h['winner']==t1).sum()),
        't2_wins': int((h['winner']==t2).sum()),
        't1': t1, 't2': t2
    }

def get_venue_stats(venue):
    vm = MDF[MDF['venue']==venue]
    if len(vm) == 0:
        return {'matches':0,'bat_pct':0,'chase_pct':0,'venue':venue}
    bat   = vm[vm['toss_decision']=='bat']
    field = vm[vm['toss_decision']=='field']
    bp = round((bat['winner']==bat['toss_winner']).sum()/len(bat)*100,1) if len(bat) else 0
    cp = round((field['winner']==field['toss_winner']).sum()/len(field)*100,1) if len(field) else 0
    return {'matches':len(vm),'bat_pct':bp,'chase_pct':cp,'venue':venue}

# ── Core Prediction ───────────────────────────────────────
def run_prediction(t1, t2, venue, tw, td):
    t1f = _form(t1);  t2f = _form(t2)
    h2h_v = _h2h(t1, t2)
    t1v = _venue(t1, venue);  t2v = _venue(t2, venue)
    t1o = _overall(t1);       t2o = _overall(t2)
    t1t = _toss(t1);          t2t = _toss(t2)

    inp = pd.DataFrame([{
        'team1': t1, 'team2': t2, 'venue': venue,
        'toss_winner': tw, 'toss_decision': td,
        't1_form':    t1f,
        't2_form':    t2f,
        'form_diff':  round(t1f - t2f, 3),
        'h2h_t1':     h2h_v,
        't1_venue':   t1v,
        't2_venue':   t2v,
        't1_overall': t1o,
        't2_overall': t2o,
        't1_toss':    t1t,
        't2_toss':    t2t,
        'toss_t1':    1 if tw == t1 else 0,
        'bat_first':  1 if td == 'bat' else 0,
    }])

    for col in CAT:
        try:
            inp[col] = encoders[col].transform(inp[col])
        except Exception:
            inp[col] = 0

    try:
        xgb_est   = model.estimators_[0]
        xgb_proba = xgb_est.predict_proba(inp)[0]
        xgb_idx    = int(np.argmax(xgb_proba))
        xgb_winner = target_enc.inverse_transform([xgb_idx])[0]
        xgb_conf   = round(float(xgb_proba[xgb_idx]) * 100, 1)
    except Exception as e:
        print(f"[XGBoost breakdown error] {e}")
        xgb_winner = 'N/A'
        xgb_conf   = 0.0

    try:
        rf_est   = model.estimators_[1]
        rf_proba = rf_est.predict_proba(inp)[0]
        rf_idx    = int(np.argmax(rf_proba))
        rf_winner = target_enc.inverse_transform([rf_idx])[0]
        rf_conf   = round(float(rf_proba[rf_idx]) * 100, 1)
    except Exception as e:
        print(f"[RF breakdown error] {e}")
        rf_winner = 'N/A'
        rf_conf   = 0.0

    proba  = model.predict_proba(inp)[0]
    idx    = np.argmax(proba)
    conf   = round(proba[idx] * 100, 1)
    winner = target_enc.inverse_transform([idx])[0]
    cls_prob = {
        c: round(proba[i] * 100, 1)
        for i, c in enumerate(target_enc.classes_)
        if c and str(c) != 'nan'
    }

    model_breakdown = {
        'xgb': {'winner': xgb_winner, 'conf': xgb_conf},
        'rf':  {'winner': rf_winner,  'conf': rf_conf},
    }

    insights = []
    a1, a2 = TEAM_ABBR.get(t1, t1), TEAM_ABBR.get(t2, t2)
    form_wins_t1 = round(t1f * 5)
    form_wins_t2 = round(t2f * 5)
    if t1f > t2f + 0.2:
        insights.append(f"🔥 {a1} is in better form — {form_wins_t1}/5 recent wins")
    elif t2f > t1f + 0.2:
        insights.append(f"🔥 {a2} is in better form — {form_wins_t2}/5 recent wins")
    if h2h_v > 0.6:
        insights.append(f"⚔️ {a1} dominates the head-to-head record")
    elif h2h_v < 0.4:
        insights.append(f"⚔️ {a2} dominates the head-to-head record")
    if t1v > t2v + 0.15:
        insights.append(f"🏟️ {a1} has a strong venue advantage here")
    elif t2v > t1v + 0.15:
        insights.append(f"🏟️ {a2} has a strong venue advantage here")
    if tw == t1 and td == 'field':
        insights.append(f"🪙 {a1} won toss & chose to field — historically smart choice")
    elif tw == t2 and td == 'field':
        insights.append(f"🪙 {a2} won toss & chose to field — historically smart choice")
    if t1o > t2o + 0.08:
        insights.append(f"📈 {a1} has a stronger overall win record ({round(t1o*100)}%)")
    elif t2o > t1o + 0.08:
        insights.append(f"📈 {a2} has a stronger overall win record ({round(t2o*100)}%)")
    if not insights:
        insights.append("⚖️ This is a closely contested match — any result possible")

    try:
        weather = get_weather(venue)
        pitch = get_pitch_report(venue, weather)
        if pitch['dew_factor'] >= 0.65:
            insights.append(f"🌧️ High dew expected at {weather.get('city','venue')} — favors the chasing side")
        elif pitch['weather_factor'] >= 0.6 and weather.get('condition','').lower() == 'clear':
            insights.append(f"☀️ Clear, dry conditions at {weather.get('city','venue')} — good for batting first")
        elif weather.get('condition','').lower() in ('rain','thunderstorm','drizzle'):
            insights.append(f"🌧️ Rain risk at {weather.get('city','venue')} — match could be shortened")
    except Exception as e:
        print(f"[insight weather error] {e}")

    return winner, conf, cls_prob, insights, model_breakdown

# ── Database ──────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''CREATE TABLE IF NOT EXISTS history
        (id INTEGER PRIMARY KEY AUTOINCREMENT,
         team1 TEXT, team2 TEXT, venue TEXT,
         toss_winner TEXT, toss_decision TEXT,
         prediction TEXT, confidence REAL,
         created_at DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    existing = [r[1] for r in conn.execute("PRAGMA table_info(history)").fetchall()]
    for col,typ in [('toss_winner','TEXT'),('toss_decision','TEXT'),('confidence','REAL'),('created_at','DATETIME')]:
        if col not in existing:
            try: conn.execute(f'ALTER TABLE history ADD COLUMN {col} {typ}')
            except: pass
    conn.commit(); conn.close()

def save_pred(t1,t2,venue,tw,td,pred,conf):
    conn = sqlite3.connect(DB_PATH)
    conn.execute('INSERT INTO history (team1,team2,venue,toss_winner,toss_decision,prediction,confidence) VALUES (?,?,?,?,?,?,?)',
                 (t1,t2,venue,tw,td,pred,round(conf,1)))
    conn.commit(); conn.close()

def get_history():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute('SELECT team1,team2,venue,toss_winner,toss_decision,prediction,confidence,created_at FROM history ORDER BY rowid DESC LIMIT 30').fetchall()
    conn.close()
    return rows

init_db()

# ── Routes ────────────────────────────────────────────────
@app.route('/')
def index():
    default_venue = VENUES[0] if VENUES else None
    weather = get_weather(default_venue) if default_venue else None
    pitch   = get_pitch_report(default_venue, weather) if default_venue else None
    return render_template('index.html',
        teams=ALL_TEAMS, venues=VENUES,
        team_abbr=TEAM_ABBR, points=POINTS_TABLE,
        model_type=MODEL_TYPE, model_acc=MODEL_ACC,
        weather=weather, pitch=pitch)

@app.route('/predict', methods=['POST'])
def predict():
    t1=request.form.get('team1',''); t2=request.form.get('team2','')
    venue=request.form.get('venue',''); tw=request.form.get('toss_winner',t1)
    td=request.form.get('toss_decision','bat')
    error=result=conf=cls_prob=insights=h2h=vstats=None
    model_breakdown=None
    weather=pitch=None
    if not t1 or not t2 or not venue:
        error='Please fill all fields.'
    elif t1==t2:
        error='Select two different teams.'
    else:
        result, conf, cls_prob, insights, model_breakdown = run_prediction(t1,t2,venue,tw,td)
        h2h    = get_h2h(t1, t2)
        vstats = get_venue_stats(venue)
        weather = get_weather(venue)
        pitch   = get_pitch_report(venue, weather)
        save_pred(t1,t2,venue,tw,td,result,conf)
    return render_template('index.html',
        teams=ALL_TEAMS, venues=VENUES, team_abbr=TEAM_ABBR, points=POINTS_TABLE,
        model_type=MODEL_TYPE, model_acc=MODEL_ACC,
        result=result, confidence=conf, cls_prob=cls_prob,
        insights=insights, h2h=h2h, vstats=vstats,
        model_breakdown=model_breakdown, weather=weather, pitch=pitch,
        sel_t1=t1, sel_t2=t2, sel_venue=venue, sel_tw=tw, sel_td=td, error=error)

@app.route('/api/weather/<path:venue>')
def api_weather(venue):
    weather = get_weather(venue)
    pitch = get_pitch_report(venue, weather)
    return jsonify({'weather': weather, 'pitch': pitch})

@app.route('/teams')
def teams_page():
    df = MDF[MDF['team1'].isin(ALL_TEAMS) & MDF['team2'].isin(ALL_TEAMS)].copy()
    stats = []
    for t in ALL_TEAMS:
        tm = df[(df['team1']==t)|(df['team2']==t)]
        played = len(tm); won = int((tm['winner']==t).sum())
        wr = round(won/played*100,1) if played else 0
        home = int(df[(df['team1']==t)&(df['winner']==t)].shape[0])
        tw_m = df[df['toss_winner']==t]
        toss_pct = round((tw_m['winner']==t).sum()/len(tw_m)*100,1) if len(tw_m) else 0
        form = ['W' if r['winner']==t else 'L' for _,r in tm.tail(5).iterrows()]
        stats.append({
            'name':t,'abbr':TEAM_ABBR.get(t,'??'),
            'played':played,'won':won,'wr':wr,
            'home_wins':home,'toss_pct':toss_pct,'form':form,
            'color': TEAM_COLORS.get(TEAM_ABBR.get(t,''),'#0d1b5e')
        })
    stats.sort(key=lambda x: x['wr'], reverse=True)
    return render_template('teams.html', stats=stats, points=POINTS_TABLE, team_abbr=TEAM_ABBR)

@app.route('/history')
def history_page():
    rows = get_history()
    history = [{'t1':r[0],'t2':r[1],'venue':r[2],'tw':r[3],'td':r[4],
                'conf': float(struct.unpack('f', r[6])[0]) if isinstance(r[6], bytes) else (float(r[6]) if r[6] is not None else None),'when':r[7]} for r in rows]
    return render_template('history.html', history=history, team_abbr=TEAM_ABBR, points=POINTS_TABLE)

@app.route('/analysis')
def analysis_page():
    df = MDF[MDF['team1'].isin(ALL_TEAMS) & MDF['team2'].isin(ALL_TEAMS)].copy()
    toss_pct  = round(df[df['toss_winner']==df['winner']].shape[0]/df.shape[0]*100,1)
    bat_df    = df[df['toss_decision']=='bat']
    field_df  = df[df['toss_decision']=='field']
    bat_pct   = round((bat_df['toss_winner']==bat_df['winner']).sum()/len(bat_df)*100,1) if len(bat_df) else 0
    field_pct = round((field_df['toss_winner']==field_df['winner']).sum()/len(field_df)*100,1) if len(field_df) else 0
    wins = df['winner'].value_counts()
    team_wins = [{'abbr':TEAM_ABBR.get(t,t),'name':t,'wins':int(wins.get(t,0)),
                  'color':TEAM_COLORS.get(TEAM_ABBR.get(t,''),'#0d1b5e')} for t in ALL_TEAMS]
    team_wins.sort(key=lambda x: x['wins'], reverse=True)
    venue_stats = df.groupby(['venue','winner']).size().reset_index(name='wins')
    venue_list  = venue_stats.sort_values('wins',ascending=False).head(10).to_dict('records')
    season_wins = df.groupby(['season','winner']).size().reset_index(name='wins')
    seasons = sorted(df['season'].unique().tolist())
    return render_template('analysis.html',
        toss_pct=toss_pct, bat_pct=bat_pct, field_pct=field_pct,
        team_wins=team_wins, venue_list=venue_list,
        team_abbr=TEAM_ABBR, points=POINTS_TABLE,
        model_type=MODEL_TYPE, model_acc=MODEL_ACC,
        seasons=seasons, season_wins=season_wins.to_dict('records'))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json()
    if not data: return jsonify({'error':'No JSON data'}), 400
    t1=data.get('team1',''); t2=data.get('team2','')
    venue=data.get('venue',''); tw=data.get('toss_winner',t1)
    td=data.get('toss_decision','field')
    if not t1 or not t2 or not venue:
        return jsonify({'error':'team1, team2, venue required'}), 400
    if t1 == t2:
        return jsonify({'error':'Select different teams'}), 400
    winner, conf, cls_prob, insights, model_breakdown = run_prediction(t1,t2,venue,tw,td)
    return jsonify({
        'winner': winner,
        'confidence': conf,
        'probabilities': cls_prob,
        'insights': insights,
        'model_breakdown': model_breakdown
    })

@app.route('/api/teams')
def api_teams():
    df = MDF[MDF['team1'].isin(ALL_TEAMS) & MDF['team2'].isin(ALL_TEAMS)]
    result = []
    for t in ALL_TEAMS:
        tm = df[(df['team1']==t)|(df['team2']==t)]
        played = len(tm); won = int((tm['winner']==t).sum())
        result.append({'team':t,'abbr':TEAM_ABBR.get(t),'played':played,'won':won,
                       'win_rate':round(won/played*100,1) if played else 0})
    return jsonify(result)

@app.route('/api/h2h/<t1>/<t2>')
def api_h2h(t1, t2):
    return jsonify(get_h2h(t1, t2))

# ── Live Scores (Mock / Demo) ──────────────────────────────
def generate_mock_live_matches():
    random.seed()
    sample_pairs = [
        ('Mumbai Indians', 'Chennai Super Kings'),
        ('Royal Challengers Bengaluru', 'Kolkata Knight Riders'),
        ('Gujarat Titans', 'Rajasthan Royals'),
        ('Delhi Capitals', 'Punjab Kings'),
        ('Sunrisers Hyderabad', 'Lucknow Super Giants'),
    ]
    live_matches = []
    upcoming_matches = []

    t1, t2 = random.choice(sample_pairs)
    venue = random.choice(VENUES) if VENUES else 'Wankhede Stadium'
    inn1_runs = random.randint(140, 210)
    inn1_wkts = random.randint(2, 9)
    inn1_overs = 20.0
    inn2_runs = random.randint(50, inn1_runs - 5) if inn1_runs > 55 else random.randint(20, 50)
    inn2_wkts = random.randint(1, 8)
    inn2_overs = round(random.uniform(8.0, 18.5), 1)
    target = inn1_runs + 1
    runs_needed = max(target - inn2_runs, 0)
    balls_left = max(int((20 - inn2_overs) * 6), 1)

    live_matches.append({
        'status': 'LIVE',
        'team1': t1, 'team2': t2,
        'abbr1': TEAM_ABBR.get(t1, t1), 'abbr2': TEAM_ABBR.get(t2, t2),
        'venue': venue,
        'innings1': f"{t1.split()[0]} 1st Innings: {inn1_runs}/{inn1_wkts} ({inn1_overs} ov)",
        'innings2': f"{t2.split()[0]} 2nd Innings: {inn2_runs}/{inn2_wkts} ({inn2_overs} ov)",
        'summary': f"{TEAM_ABBR.get(t2,t2)} need {runs_needed} runs in {balls_left} balls",
        'current_over_balls': [random.choice(['0','1','2','4','6','W','1','2']) for _ in range(6)],
    })

    used = {tuple(sorted((t1, t2)))}
    while len(upcoming_matches) < 3:
        a, b = random.choice(sample_pairs)
        key = tuple(sorted((a, b)))
        if key in used:
            continue
        used.add(key)
        v = random.choice(VENUES) if VENUES else 'Eden Gardens'
        day_offset = len(upcoming_matches) + 1
        upcoming_matches.append({
            'status': 'UPCOMING',
            'team1': a, 'team2': b,
            'abbr1': TEAM_ABBR.get(a, a), 'abbr2': TEAM_ABBR.get(b, b),
            'venue': v,
            'when': f"In {day_offset} day{'s' if day_offset > 1 else ''}, 7:30 PM IST",
        })

    return live_matches, upcoming_matches


@app.route('/live-scores')
def live_scores_page():
    live_matches, upcoming_matches = generate_mock_live_matches()
    return render_template('live_scores.html',
        team_abbr=TEAM_ABBR, points=POINTS_TABLE,
        live_matches=live_matches, upcoming_matches=upcoming_matches)


@app.route('/api/live-scores')
def api_live_scores():
    live_matches, upcoming_matches = generate_mock_live_matches()
    return jsonify({'live': live_matches, 'upcoming': upcoming_matches})


# ── Match Center ──────────────────────────────────────────
@app.route('/match-center')
def match_center():
    # ✅ FIX: Read venue from GET param, default to Wankhede
    selected_venue = request.args.get('venue', 'Wankhede Stadium')

    # ✅ FIX: Validate venue exists in VENUE_INFO, fallback if not
    weather_venues = list(VENUE_INFO.keys())
    if selected_venue not in VENUE_INFO:
        selected_venue = 'Wankhede Stadium'

    weather = get_weather(selected_venue)
    pitch   = get_pitch_report(selected_venue, weather)
    live_matches, upcoming_matches = generate_mock_live_matches()

    return render_template('match_center.html',
                           weather=weather,
                           pitch=pitch,
                           live_matches=live_matches,
                           upcoming_matches=upcoming_matches,
                           weather_venues=weather_venues,
                           selected_venue=selected_venue)


@app.route('/api/match-center-weather')
def match_center_weather():
    venue = request.args.get('venue', 'Wankhede Stadium')
    # ✅ FIX: Validate venue
    if venue not in VENUE_INFO:
        venue = 'Wankhede Stadium'
    weather = get_weather(venue)
    pitch   = get_pitch_report(venue, weather)
    return jsonify({'weather': weather, 'pitch': pitch})


if __name__ == '__main__':
    app.run(debug=True)