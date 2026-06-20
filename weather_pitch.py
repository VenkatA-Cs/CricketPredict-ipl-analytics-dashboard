"""
CricPredict — Weather & Pitch Report Module
"""

import os
import requests

# ── CONFIG ────────────────────────────────────────────────
API_KEY = "f441452c064dcc12e305201ba4cd72bf"
BASE_URL = "https://api.openweathermap.org/data/2.5/weather"

# ── VENUE → CITY / COORDINATES MAP ───────────────────────
VENUE_INFO = {
    "Wankhede Stadium":                   {"city": "Mumbai",     "lat": 19.0760, "lon": 72.8777},
    "MA Chidambaram Stadium":             {"city": "Chennai",    "lat": 13.0827, "lon": 80.2707},
    "M Chinnaswamy Stadium":              {"city": "Bengaluru",  "lat": 12.9716, "lon": 77.5946},
    "Eden Gardens":                        {"city": "Kolkata",    "lat": 22.5726, "lon": 88.3639},
    "Sawai Mansingh Stadium":             {"city": "Jaipur",     "lat": 26.9124, "lon": 75.7873},
    "Arun Jaitley Stadium":               {"city": "Delhi",      "lat": 28.7041, "lon": 77.1025},
    "IS Bindra Stadium":                  {"city": "Mohali",     "lat": 30.7046, "lon": 76.7179},
    "Rajiv Gandhi International Stadium": {"city": "Hyderabad",  "lat": 17.3850, "lon": 78.4867},
    "Ekana Cricket Stadium":              {"city": "Lucknow",    "lat": 26.8467, "lon": 80.9462},
    "Narendra Modi Stadium":              {"city": "Ahmedabad",  "lat": 23.0225, "lon": 72.5714},
}

DEFAULT_WEATHER = {
    "available": False,
    "city": None,
    "temp": 28.0,
    "humidity": 55,
    "wind_speed": 8.0,
    "condition": "Clear",
    "description": "clear sky",
    "icon": "01d",
}


def get_weather(venue):
    """Fetch current weather for a venue's city. Always returns a dict."""
    info = VENUE_INFO.get(venue)
    if not info:
        return dict(DEFAULT_WEATHER)

    key = API_KEY.strip()
    if not key:
        d = dict(DEFAULT_WEATHER)
        d["city"] = info["city"]
        return d

    try:
        params = {
            "lat": info["lat"],
            "lon": info["lon"],
            "appid": key,
            "units": "metric",
        }
        resp = requests.get(BASE_URL, params=params, timeout=5)
        data = resp.json()

        if resp.status_code != 200:
            print(f"[weather] API error {resp.status_code}: {data}")
            d = dict(DEFAULT_WEATHER)
            d["city"] = info["city"]
            return d

        return {
            "available": True,
            "city": info["city"],
            "temp": round(data["main"]["temp"], 1),
            "humidity": data["main"]["humidity"],
            "wind_speed": round(data["wind"]["speed"], 1),
            "condition": data["weather"][0]["main"],
            "description": data["weather"][0]["description"],
            "icon": data["weather"][0]["icon"],
        }
    except Exception as e:
        print(f"[weather error] {e}")
        d = dict(DEFAULT_WEATHER)
        d["city"] = info["city"]
        return d


def get_pitch_report(venue, weather=None):
    if weather is None:
        weather = get_weather(venue)

    temp      = weather.get("temp", 28.0)
    humidity  = weather.get("humidity", 55)
    condition = weather.get("condition", "Clear")
    wind      = weather.get("wind_speed", 8.0)

    notes = []
    pitch_type = "Balanced"

    dew_factor = round(min(humidity / 100, 1.0), 3)
    if humidity >= 70:
        pitch_type = "Bowling-friendly (Seam/Swing)"
        notes.append("High humidity — expect early seam movement, helps bowlers under lights.")
        notes.append("Heavy dew likely in 2nd innings — fielding/bowling becomes harder, favors chasing team.")
    elif humidity <= 40:
        pitch_type = "Batting-friendly (Dry pitch)"
        notes.append("Low humidity — dry pitch, ball comes onto the bat nicely, good for batting first.")
    else:
        notes.append("Moderate humidity — fairly balanced conditions for both bat and ball.")

    if temp >= 35:
        notes.append("Very hot conditions — pitch likely to dry out and get slower as match progresses.")
    elif temp <= 18:
        notes.append("Cool weather — ball may swing more, helpful for fast bowlers early on.")

    if condition.lower() in ("rain", "thunderstorm", "drizzle"):
        notes.append("Rain expected — possible delay/shortened match, captains may prefer to bowl first.")
        pitch_type = "Rain-affected"
    elif condition.lower() in ("clouds",):
        notes.append("Cloud cover — extra assistance for swing bowlers.")

    if wind >= 20:
        notes.append("Strong winds — could affect spin and ball flight, watch for boundary advantage.")

    weather_factor  = round(max(0, min(1, (1 - dew_factor) * 0.6 + (1 - abs(temp - 28) / 20) * 0.4)), 3)
    humidity_factor = round(humidity / 100, 3)

    if dew_factor >= 0.65:
        bat_first_advice = "Bowl first (chase) — dew expected to help chasing team"
    elif weather_factor >= 0.6:
        bat_first_advice = "Bat first — good batting conditions"
    else:
        bat_first_advice = "Conditions balanced — toss winner can choose either"

    return {
        "pitch_type":       pitch_type,
        "notes":            notes,
        "weather_factor":   weather_factor,
        "dew_factor":       dew_factor,
        "humidity_factor":  humidity_factor,
        "bat_first_advice": bat_first_advice,
    }


def get_match_conditions(venue):
    weather = get_weather(venue)
    pitch   = get_pitch_report(venue, weather)
    return {"weather": weather, "pitch": pitch}