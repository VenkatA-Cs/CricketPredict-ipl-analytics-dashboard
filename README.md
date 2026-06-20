# CricPredict — IPL Analytics & Prediction Platform

> Final Year Project | ML-powered IPL Match Predictor

---

## 🚀 Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Set OpenWeatherMap API key for live weather/pitch report
#    Get a free key: https://openweathermap.org/api
#    Windows (cmd):  set OPENWEATHER_API_KEY=your_key_here
#    Windows (ps):   $env:OPENWEATHER_API_KEY="your_key_here"
#    Mac/Linux:      export OPENWEATHER_API_KEY=your_key_here
#    (If not set, app shows demo weather data automatically — no crash)

# 3. Train the XGBoost model
python train_model.py

# 4. Run the app
python app.py
```

Open: http://127.0.0.1:5000

---

## 🧠 ML Model

| | Old | New |
|---|---|---|
| Algorithm | RandomForest | **XGBoost + RandomForest (Ensemble)** |
| Features | 5 | **17** |
| Extra Data | None | Form, H2H, Venue, Toss |

### Features Used
- Team1, Team2, Venue, Toss Winner, Toss Decision
- **Recent Form** — last 5 match win ratio
- **Head-to-Head** — historical H2H win ratio
- **Venue Win %** — each team's win rate at venue
- **Overall Win %** — all-time win ratio
- **Toss Impact** — toss-to-win conversion rate

---

## 🌦️ Weather & Pitch Report (New)

- Live weather fetched per stadium city via **OpenWeatherMap API** (`weather_pitch.py`).
- Derives a **Pitch Report** (Batting-friendly / Bowling-friendly / Rain-affected) from temperature, humidity, dew, and wind.
- Adds a toss/bat-first recommendation and an extra AI insight on the Predictor page.
- Works in **demo mode** (default values) if `OPENWEATHER_API_KEY` isn't set — no crashes.
- Endpoint: `GET /api/weather/<venue_name>`

## 🔴 Live Scores (New)

- New page: `/live-scores`
- Shows a **live match card** (score, current over balls, run-rate summary) + upcoming fixtures.
- Currently uses **mock/demo data** (`generate_mock_live_matches()` in `app.py`) so the UI is fully functional without any API key.
- Auto-refreshes every 10 seconds via `GET /api/live-scores`.
- To go live: replace `generate_mock_live_matches()` with a real cricket score API call (e.g. CricAPI), keeping the same dict shape — template needs no changes.

---

## 📋 Pages

| Page | URL | Description |
|---|---|---|
| Predictor | `/` | Match prediction, AI insights, weather & pitch report |
| Teams | `/teams` | Win rates, form, toss stats |
| Match Center | `/match-center` | **All-in-one**: Weather, Pitch Report (venue dropdown) + Live Score + Upcoming fixtures |
| Live Scores | `/live-scores` | Live match (demo) + upcoming fixtures |
| Analysis | `/analysis` | Charts, venue leaders, toss data |
| History | `/history` | Past predictions log |

## 🔌 REST API

```bash
# Predict a match
POST /api/predict
{
  "team1": "Chennai Super Kings",
  "team2": "Mumbai Indians",
  "venue": "MA Chidambaram Stadium",
  "toss_winner": "Chennai Super Kings",
  "toss_decision": "bat"
}

# All team stats
GET /api/teams

# Head to head
GET /api/h2h/Chennai Super Kings/Mumbai Indians

# Weather + pitch report for a venue
GET /api/weather/Wankhede Stadium

# Live scores (demo)
GET /api/live-scores
```

---

## 🛠 Tech Stack
- Python, Flask, Pandas, NumPy
- XGBoost, Scikit-learn
- Chart.js, HTML/CSS
- SQLite
- OpenWeatherMap API (weather & pitch report)

