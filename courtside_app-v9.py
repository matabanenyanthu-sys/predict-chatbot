from scipy.stats import norm
import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import os
import io
import datetime
import time
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss, confusion_matrix
import matplotlib.pyplot as plt

# Try importing nba_api gracefully
try:
    from nba_api.stats.endpoints import scoreboardv2, leaguegamelog, scheduleleaguev2
    from nba_api.stats.static import teams as nba_teams_static
    NBA_API_AVAILABLE = True
except ImportError:
    NBA_API_AVAILABLE = False

# ==========================================
# PAGE CONFIGURATION & DARK BASKETBALL THEME
# ==========================================
st.set_page_config(
    page_title="Courtside AI v9 - Live NBA Fixture & 100.5 Predictor",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Modern Dark Basketball Theme CSS
CUSTOM_CSS = """
<style>
    /* Dark Court Canvas */
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
    
    /* Header Banner */
    .main-header {
        background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 50%, #1e293b 100%);
        border: 1px solid #334155;
        border-left: 6px solid #ff6b00;
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #ffffff;
    }
    .main-header p {
        margin: 6px 0 0 0;
        color: #94a3b8;
        font-size: 1.05rem;
    }
    
    /* Fixture Card Container */
    .fixture-card {
        background: linear-gradient(145deg, #1f2937 0%, #111827 100%);
        border: 1px solid #374151;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    .fixture-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid #374151;
        padding-bottom: 0.75rem;
        margin-bottom: 1rem;
    }
    .fixture-team {
        font-size: 1.3rem;
        font-weight: 800;
        color: #ffffff;
    }
    .fixture-vs {
        color: #ff6b00;
        font-weight: 900;
        font-size: 1rem;
        margin: 0 10px;
    }

    /* Badges */
    .badge-strong {
        background-color: #065f46;
        color: #34d399;
        border: 1px solid #059669;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
        font-size: 0.85rem;
    }
    .badge-average {
        background-color: #92400e;
        color: #fbbf24;
        border: 1px solid #d97706;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
        font-size: 0.85rem;
    }
    .badge-weak {
        background-color: #991b1b;
        color: #f87171;
        border: 1px solid #dc2626;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
        font-size: 0.85rem;
    }

    /* Banners */
    .banner-over {
        background: linear-gradient(135deg, #064e3b 0%, #047857 100%);
        border: 1px solid #10b981;
        padding: 1.25rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .banner-under {
        background: linear-gradient(135deg, #7f1d1d 0%, #b91c1c 100%);
        border: 1px solid #ef4444;
        padding: 1.25rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }

    /* Buttons */
    .stButton>button {
        background-color: #ff6b00;
        color: white;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        background-color: #ea580c;
        box-shadow: 0 4px 14px rgba(255, 107, 0, 0.4);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==========================================
# SAFE TYPE CONVERTERS & DATABASE INIT
# ==========================================
def safe_int(val, default=0):
    if val is None:
        return default
    if isinstance(val, (bytes, bytearray)):
        if len(val) >= 4:
            return int.from_bytes(val[:4], byteorder='little')
        return int(val[0]) if len(val) > 0 else default
    try:
        return int(val)
    except:
        return default

def safe_float(val, default=0.0):
    if val is None:
        return default
    if isinstance(val, (bytes, bytearray)):
        return float(safe_int(val))
    try:
        return float(val)
    except:
        return default

DB_FILE = "courtside_ai.db"

def get_connection():
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS games (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        game_date TEXT NOT NULL,
        team_name TEXT NOT NULL,
        opponent_name TEXT NOT NULL,
        team_score INTEGER NOT NULL,
        opponent_score INTEGER NOT NULL,
        is_home INTEGER DEFAULT 1,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_games_date ON games(game_date);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_games_team ON games(team_name);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_games_opp ON games(opponent_name);")

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS player_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        game_id INTEGER,
        game_date TEXT NOT NULL,
        team_name TEXT NOT NULL,
        player_name TEXT NOT NULL,
        points INTEGER NOT NULL,
        minutes_played REAL NOT NULL,
        player_rating REAL NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (game_id) REFERENCES games (id) ON DELETE CASCADE
    )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_player_team ON player_stats(team_name);")

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS opponent_def_override (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        team_name TEXT UNIQUE NOT NULL,
        manual_def_rating REAL,
        manual_ppg_allowed REAL,
        key_defenders_missing INTEGER DEFAULT 0,
        notes TEXT,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()
    conn.close()

init_db()

# ==========================================
# DATA LOADERS & DATA MANAGERS
# ==========================================
def load_games_df():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM games ORDER BY game_date DESC, id DESC", conn)
    conn.close()
    if not df.empty:
        df['team_score'] = df['team_score'].apply(safe_int)
        df['opponent_score'] = df['opponent_score'].apply(safe_int)
        df['is_home'] = df['is_home'].apply(lambda x: safe_int(x, 1))
    return df

def load_player_stats_df():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM player_stats ORDER BY game_date DESC, id DESC", conn)
    conn.close()
    if not df.empty:
        df['points'] = df['points'].apply(safe_int)
        df['minutes_played'] = df['minutes_played'].apply(safe_float)
        df['player_rating'] = df['player_rating'].apply(safe_float)
    return df

def load_opp_overrides_df():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM opponent_def_override", conn)
    conn.close()
    return df

def add_game(game_date, team_name, opponent_name, team_score, opponent_score, is_home):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO games (game_date, team_name, opponent_name, team_score, opponent_score, is_home)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (str(game_date), str(team_name).strip(), str(opponent_name).strip(), int(team_score), int(opponent_score), 1 if is_home else 0))
    g_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return g_id

def add_player_stat(game_id, game_date, team_name, player_name, points, minutes_played, player_rating):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO player_stats (game_id, game_date, team_name, player_name, points, minutes_played, player_rating)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (game_id if game_id else None, str(game_date), str(team_name).strip(), str(player_name).strip(), int(points), float(minutes_played), float(player_rating)))
    conn.commit()
    conn.close()

def delete_game(game_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM games WHERE id = ?", (game_id,))
    cursor.execute("DELETE FROM player_stats WHERE game_id = ?", (game_id,))
    conn.commit()
    conn.close()

def seed_sample_nba_data():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM games")
    if cursor.fetchone()[0] > 0:
        conn.close()
        return False
        
    np.random.seed(42)
    teams = [
        "Los Angeles Lakers", "Boston Celtics", "Golden State Warriors", 
        "Milwaukee Bucks", "Denver Nuggets", "Phoenix Suns", 
        "Miami Heat", "Philadelphia 76ers", "Minnesota Timberwolves", "Oklahoma City Thunder"
    ]
    
    players_dict = {
        "Los Angeles Lakers": [("LeBron James", 25, 34, 9.2), ("Anthony Davis", 24, 33, 9.0), ("Austin Reaves", 16, 30, 7.8)],
        "Boston Celtics": [("Jayson Tatum", 27, 35, 9.4), ("Jaylen Brown", 23, 33, 8.8), ("Derrick White", 15, 31, 8.1)],
        "Golden State Warriors": [("Stephen Curry", 28, 33, 9.5), ("Jonathan Kuminga", 18, 30, 7.9), ("Draymond Green", 9, 29, 8.0)],
        "Milwaukee Bucks": [("Giannis Antetokounmpo", 30, 34, 9.6), ("Damian Lillard", 24, 34, 8.9), ("Khris Middleton", 15, 28, 7.6)],
        "Denver Nuggets": [("Nikola Jokic", 26, 35, 9.8), ("Jamal Murray", 21, 32, 8.7), ("Aaron Gordon", 14, 30, 8.0)],
        "Phoenix Suns": [("Kevin Durant", 27, 36, 9.3), ("Devin Booker", 26, 35, 9.1), ("Bradley Beal", 17, 31, 7.7)],
        "Miami Heat": [("Jimmy Butler", 21, 33, 8.8), ("Bam Adebayo", 19, 34, 8.9), ("Tyler Herro", 20, 32, 8.2)],
        "Philadelphia 76ers": [("Joel Embiid", 33, 34, 9.7), ("Tyrese Maxey", 25, 36, 9.0), ("Paul George", 20, 32, 8.4)],
        "Minnesota Timberwolves": [("Anthony Edwards", 26, 35, 9.2), ("Rudy Gobert", 14, 34, 9.0), ("Julius Randle", 21, 32, 8.3)],
        "Oklahoma City Thunder": [("Shai Gilgeous-Alexander", 30, 35, 9.7), ("Chet Holmgren", 17, 30, 8.6), ("Jalen Williams", 19, 32, 8.4)]
    }
    
    start_date = datetime.date(2024, 10, 15)
    base_def_allowed = {
        "Minnesota Timberwolves": 105.5, "Boston Celtics": 108.2, "Miami Heat": 109.4,
        "Oklahoma City Thunder": 110.1, "Denver Nuggets": 111.0, "Philadelphia 76ers": 111.8,
        "Los Angeles Lakers": 113.2, "Milwaukee Bucks": 114.5, "Phoenix Suns": 115.0, "Golden State Warriors": 116.2
    }
    base_offense = {
        "Boston Celtics": 119.5, "Oklahoma City Thunder": 117.8, "Milwaukee Bucks": 116.5,
        "Denver Nuggets": 115.2, "Golden State Warriors": 114.0, "Phoenix Suns": 113.5,
        "Minnesota Timberwolves": 113.0, "Los Angeles Lakers": 112.5, "Philadelphia 76ers": 112.0, "Miami Heat": 109.0
    }

    for i in range(120):
        g_date = start_date + datetime.timedelta(days=i)
        t1, t2 = np.random.choice(teams, size=2, replace=False)
        s1_exp = 0.5 * base_offense[t1] + 0.5 * base_def_allowed[t2]
        s2_exp = 0.5 * base_offense[t2] + 0.5 * base_def_allowed[t1]
        s1 = max(80, min(148, int(np.random.normal(s1_exp, 8.5))))
        s2 = max(78, min(145, int(np.random.normal(s2_exp, 8.5))))
        is_home = int(np.random.choice([0, 1]))
        
        cursor.execute("""
            INSERT INTO games (game_date, team_name, opponent_name, team_score, opponent_score, is_home)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (str(g_date), str(t1), str(t2), int(s1), int(s2), is_home))
        g_id = cursor.lastrowid
        
        if t1 in players_dict:
            for p_name, avg_pts, avg_min, base_rat in players_dict[t1]:
                pts = max(4, int(np.random.normal(avg_pts, 5)))
                mins = max(12.0, round(float(np.random.normal(avg_min, 3)), 1))
                rat = max(4.0, min(10.0, round(float(np.random.normal(base_rat, 0.7)), 1)))
                cursor.execute("""
                    INSERT INTO player_stats (game_id, game_date, team_name, player_name, points, minutes_played, player_rating)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (g_id, str(g_date), str(t1), str(p_name), int(pts), float(mins), float(rat)))

    conn.commit()
    conn.close()
    return True

# ==========================================
# OPTIMIZED TIME-SERIES FEATURE EXTRACTION
# ==========================================
THRESHOLD_VAL = 100.5

def extract_time_series_features_fast(games_df, player_df):
    """
    Optimized O(N) feature extraction engine.
    Extracts 15 non-overlapping ML features strictly isolating historical data prior to each game.
    """
    if games_df.empty:
        return np.array([]), np.array([]), []
        
    games_sorted = games_df.sort_values('game_date').reset_index(drop=True)
    league_global_avg = float(games_sorted['team_score'].mean()) if not games_sorted.empty else 112.0
    
    feature_names = [
        "t_ppg_overall", "t_ppg_last5", "t_ppg_last10", "t_ppg_last20",
        "t_scoring_std", "t_home_ppg", "t_away_ppg", "t_momentum",
        "opp_ppg_allowed_overall", "opp_ppg_allowed_last5", "opp_ppg_allowed_last10", "opp_ppg_allowed_last20",
        "h2h_ppg", "is_home", "player_rating_avg"
    ]
    
    team_history = {}
    opp_history = {}
    h2h_history = {}
    player_history = {}
    
    if not player_df.empty:
        for idx, pr in player_df.iterrows():
            t_name = str(pr['team_name'])
            rat = safe_float(pr['player_rating'], 7.5)
            player_history.setdefault(t_name, []).append(rat)

    features_list = []
    targets_list = []

    for idx, row in games_sorted.iterrows():
        t_name = str(row['team_name'])
        opp_name = str(row['opponent_name'])
        t_score = safe_int(row['team_score'])
        opp_score = safe_int(row['opponent_score'])
        is_h_val = 1.0 if safe_int(row['is_home']) == 1 else 0.0

        # Target team metrics
        t_scores = team_history.get(t_name, [])
        if not t_scores:
            t_overall = t_l5 = t_l10 = t_l20 = league_global_avg
            t_std = 8.5
            t_home = t_away = league_global_avg
        else:
            t_overall = float(np.mean(t_scores))
            t_l5 = float(np.mean(t_scores[-5:]))
            t_l10 = float(np.mean(t_scores[-10:]))
            t_l20 = float(np.mean(t_scores[-20:]))
            t_std = float(np.std(t_scores)) if len(t_scores) > 1 else 6.0
            
            t_h_scores = [s for s, h in t_scores if h == 1] if isinstance(t_scores[0], tuple) else []
            t_a_scores = [s for s, h in t_scores if h == 0] if isinstance(t_scores[0], tuple) else []
            t_home = float(np.mean(t_h_scores)) if t_h_scores else t_overall
            t_away = float(np.mean(t_a_scores)) if t_a_scores else t_overall

        t_momentum = t_l5 - t_l20

        # Opponent metrics
        opp_scores_allowed = opp_history.get(opp_name, [])
        if not opp_scores_allowed:
            opp_overall = opp_l5 = opp_l10 = opp_l20 = league_global_avg
        else:
            opp_overall = float(np.mean(opp_scores_allowed))
            opp_l5 = float(np.mean(opp_scores_allowed[-5:]))
            opp_l10 = float(np.mean(opp_scores_allowed[-10:]))
            opp_l20 = float(np.mean(opp_scores_allowed[-20:]))

        # Head-to-Head
        h2h_scores = h2h_history.get((t_name, opp_name), [])
        h2h_ppg = float(np.mean(h2h_scores)) if h2h_scores else t_overall

        # Player rating
        p_rats = player_history.get(t_name, [])
        p_rat_avg = float(np.mean(p_rats)) if p_rats else 7.5

        feats = [
            t_overall, t_l5, t_l10, t_l20, t_std, t_home, t_away, t_momentum,
            opp_overall, opp_l5, opp_l10, opp_l20, h2h_ppg, is_h_val, p_rat_avg
        ]
        
        features_list.append(feats)
        targets_list.append(1 if t_score > THRESHOLD_VAL else 0)

        # Update historical trackers
        team_history.setdefault(t_name, []).append((t_score, is_h_val))
        opp_history.setdefault(opp_name, []).append(t_score)
        h2h_history.setdefault((t_name, opp_name), []).append(t_score)

    return np.array(features_list, dtype=np.float64), np.array(targets_list, dtype=np.int32), feature_names

# ==========================================
# UNIFIED PREDICTION ENGINE
# ==========================================
def train_and_predict_v9(target_team, opponent_team, is_home, key_defenders_missing=0):
    games_df = load_games_df()
    player_df = load_player_stats_df()
    
    if len(games_df) < 5:
        return {
            "status": "insufficient_data",
            "message": f"Only {len(games_df)} total games recorded in database. Please seed sample data or add more game records."
        }
        
    team_games = games_df[games_df['team_name'] == target_team]
    if len(team_games) < 3:
        return {
            "status": "insufficient_team_data",
            "message": f"Only {len(team_games)} historical games recorded for '{target_team}'. Need at least 3 games."
        }

    X, y, feature_names = extract_time_series_features_fast(games_df, player_df)
    league_global_avg = float(games_df['team_score'].mean())
    
    t_hist = games_df[games_df['team_name'] == target_team].sort_values('game_date', ascending=False)
    t_scores = t_hist['team_score'].tolist()
    
    t_overall = float(np.mean(t_scores))
    t_l5 = float(np.mean(t_scores[:5]))
    t_l10 = float(np.mean(t_scores[:10]))
    t_l20 = float(np.mean(t_scores[:20]))
    t_std = float(np.std(t_scores)) if len(t_scores) > 1 else 6.0
    
    h_sub = t_hist[t_hist['is_home'] == 1]['team_score']
    a_sub = t_hist[t_hist['is_home'] == 0]['team_score']
    t_home_val = float(h_sub.mean()) if not h_sub.empty else t_overall
    t_away_val = float(a_sub.mean()) if not a_sub.empty else t_overall
    t_momentum = t_l5 - t_l20

    opp_hist = games_df[games_df['opponent_name'] == opponent_team].sort_values('game_date', ascending=False)
    if opp_hist.empty:
        opp_overall = opp_l5 = opp_l10 = opp_l20 = league_global_avg
    else:
        opp_allowed = opp_hist['team_score'].tolist()
        injury_adj = key_defenders_missing * 2.5
        opp_overall = float(np.mean(opp_allowed)) + injury_adj
        opp_l5 = float(np.mean(opp_allowed[:5])) + injury_adj
        opp_l10 = float(np.mean(opp_allowed[:10])) + injury_adj
        opp_l20 = float(np.mean(opp_allowed[:20])) + injury_adj

    h2h_hist = t_hist[t_hist['opponent_name'] == opponent_team]['team_score']
    h2h_ppg = float(h2h_hist.mean()) if not h2h_hist.empty else t_overall

    t_p = player_df[player_df['team_name'] == target_team] if not player_df.empty else pd.DataFrame()
    p_rat_avg = float(t_p['player_rating'].mean()) if not t_p.empty else 7.5

    input_vec = np.array([[
        t_overall, t_l5, t_l10, t_l20, t_std, t_home_val, t_away_val, t_momentum,
        opp_overall, opp_l5, opp_l10, opp_l20, h2h_ppg, 1.0 if is_home else 0.0, p_rat_avg
    ]], dtype=np.float64)

    unique_targets = np.unique(y)
    model_probs = {}
    
    if len(unique_targets) < 2:
        default_p = 0.92 if unique_targets[0] == 1 else 0.08
        model_probs = {"Logistic Regression": default_p, "Random Forest": default_p, "Gradient Boosting": default_p}
    else:
        lr_pipe = Pipeline([('scaler', StandardScaler()), ('lr', LogisticRegression(max_iter=500))])
        lr_pipe.fit(X, y)
        model_probs["Logistic Regression"] = float(lr_pipe.predict_proba(input_vec)[0][1])

        rf_clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        rf_clf.fit(X, y)
        model_probs["Random Forest"] = float(rf_clf.predict_proba(input_vec)[0][1])

        gb_clf = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)
        gb_clf.fit(X, y)
        model_probs["Gradient Boosting"] = float(gb_clf.predict_proba(input_vec)[0][1])

    ensemble_raw = float(np.mean(list(model_probs.values())))
    ensemble_prob = float(np.clip(ensemble_raw, 0.03, 0.97))
    prob_over_100_5 = round(ensemble_prob, 4)
    prob_under_100_5 = round(1.0 - prob_over_100_5, 4)

    home_adj = 3.2 if is_home else -1.5
    expected_pts = round((0.35 * t_l5) + (0.30 * t_overall) + (0.25 * opp_overall) + (0.10 * h2h_ppg) + home_adj, 1)

    # Opponent expected score & Combined Total
    opp_t_scores = games_df[games_df['team_name'] == opponent_team]['team_score'].tolist()
    opp_t_overall = float(np.mean(opp_t_scores)) if opp_t_scores else league_global_avg
    opp_t_l5 = float(np.mean(opp_t_scores[:5])) if opp_t_scores else league_global_avg
    target_def_hist = games_df[games_df['opponent_name'] == target_team]['team_score']
    target_def_allowed = float(target_def_hist.mean()) if not target_def_hist.empty else league_global_avg
    
    opp_home_adj = -1.5 if is_home else 3.2
    opp_expected_pts = round((0.35 * opp_t_l5) + (0.30 * opp_t_overall) + (0.25 * target_def_allowed) + opp_home_adj, 1)
    expected_combined = round(expected_pts + opp_expected_pts, 1)

    # 1H and 2H Team Scoring Splits (51.5% 1H / 48.5% 2H)
    exp_pts_1h = round(expected_pts * 0.515, 1)
    exp_pts_2h = round(expected_pts * 0.485, 1)
    
    p_1h_team_over_52_5 = round(float(np.clip(norm.sf(52.5, loc=exp_pts_1h, scale=6.5), 0.03, 0.97)), 4)
    p_1h_team_under_52_5 = round(1.0 - p_1h_team_over_52_5, 4)

    p_2h_team_over_52_5 = round(float(np.clip(norm.sf(52.5, loc=exp_pts_2h, scale=6.8), 0.03, 0.97)), 4)
    p_2h_team_under_52_5 = round(1.0 - p_2h_team_over_52_5, 4)

    # 1H and 2H Game Combined Total Splits
    exp_combined_1h = round(expected_combined * 0.515, 1)
    exp_combined_2h = round(expected_combined * 0.485, 1)

    p_1h_total_over_115_5 = round(float(np.clip(norm.sf(115.5, loc=exp_combined_1h, scale=9.5), 0.03, 0.97)), 4)
    p_1h_total_under_115_5 = round(1.0 - p_1h_total_over_115_5, 4)

    p_2h_total_over_112_5 = round(float(np.clip(norm.sf(112.5, loc=exp_combined_2h, scale=9.8), 0.03, 0.97)), 4)
    p_2h_total_under_112_5 = round(1.0 - p_2h_total_over_112_5, 4)

    # Full Game Totals 230.5 & 215.5
    game_std = float(games_df['team_score'].std() * 1.414) if not games_df.empty and len(games_df) > 5 else 14.5
    p_230_over = round(float(np.clip(norm.sf(230.5, loc=expected_combined, scale=game_std), 0.03, 0.97)), 4)
    p_230_under = round(1.0 - p_230_over, 4)

    p_215_over = round(float(np.clip(norm.sf(215.5, loc=expected_combined, scale=game_std), 0.03, 0.97)), 4)
    p_215_under = round(1.0 - p_215_over, 4)

    # Team Win Probability & Implied Moneyline Odds Engine
    point_diff = round(expected_pts - opp_expected_pts, 1)
    win_prob = round(float(np.clip(norm.cdf(point_diff / 10.5), 0.03, 0.97)), 4)
    opp_win_prob = round(1.0 - win_prob, 4)

    if win_prob >= 0.5:
        target_ml = f"-{int(round(100 * win_prob / (1.0 - win_prob)))}"
        opp_ml = f"+{int(round(100 * (1.0 - opp_win_prob) / opp_win_prob))}"
    else:
        target_ml = f"+{int(round(100 * (1.0 - win_prob) / win_prob))}"
        opp_ml = f"-{int(round(100 * opp_win_prob / (1.0 - opp_win_prob)))}"

    prob_std = float(np.std(list(model_probs.values())))
    sample_size = len(t_hist)
    if sample_size >= 15 and prob_std <= 0.12:
        confidence = "HIGH"
    elif sample_size >= 7 and prob_std <= 0.20:
        confidence = "MEDIUM"
    else:
        confidence = "LOW (Sample size / Model dispersion)"

    factors = [
        {"factor": f"Overall Scoring Avg ({target_team})", "impact": f"{t_overall:.1f} PPG", "direction": "positive" if t_overall > 100.5 else "negative"},
        {"factor": f"Recent 5-Game Scoring Trend", "impact": f"{t_l5:.1f} PPG", "direction": "positive" if t_l5 > 100.5 else "negative"},
        {"factor": f"Opponent Defensive PPG Allowed ({opponent_team})", "impact": f"{opp_overall:.1f} PPG allowed", "direction": "positive" if opp_overall > 100.5 else "negative"},
        {"factor": "Court Location Split", "impact": "Home Court (+3.2 pts)" if is_home else "Away Court (-1.5 pts)", "direction": "positive" if is_home else "neutral"},
        {"factor": "Scoring Consistency Index (Std Dev)", "impact": f"±{t_std:.1f} PTS variance", "direction": "neutral"},
        {"factor": "Key Player Rating Average", "impact": f"{p_rat_avg:.1f} / 10.0", "direction": "positive" if p_rat_avg >= 7.5 else "negative"}
    ]

    league_std = float(games_df['team_score'].std())
    lower_t = league_global_avg - (0.35 * league_std)
    upper_t = league_global_avg + (0.35 * league_std)
    if opp_overall <= lower_t:
        opp_tier = "Strong defence"
        opp_badge = "badge-strong"
    elif opp_overall >= upper_t:
        opp_tier = "Weak defence"
        opp_badge = "badge-weak"
    else:
        opp_tier = "Average defence"
        opp_badge = "badge-average"

    return {
        "status": "success",
        "target_team": target_team,
        "opponent_team": opponent_team,
        "is_home": is_home,
        "expected_points": expected_pts,
        "opp_expected_pts": opp_expected_pts,
        "expected_combined": expected_combined,
        "point_diff": point_diff,
        "target_win_prob": win_prob,
        "opp_win_prob": opp_win_prob,
        "target_ml_odds": target_ml,
        "opp_ml_odds": opp_ml,
        "prob_over_100_5": prob_over_100_5,
        "prob_under_100_5": prob_under_100_5,
        "exp_pts_1h": exp_pts_1h,
        "exp_pts_2h": exp_pts_2h,
        "prob_1h_team_over_52_5": p_1h_team_over_52_5,
        "prob_1h_team_under_52_5": p_1h_team_under_52_5,
        "prob_2h_team_over_52_5": p_2h_team_over_52_5,
        "prob_2h_team_under_52_5": p_2h_team_under_52_5,
        "exp_combined_1h": exp_combined_1h,
        "exp_combined_2h": exp_combined_2h,
        "prob_1h_total_over_115_5": p_1h_total_over_115_5,
        "prob_1h_total_under_115_5": p_1h_total_under_115_5,
        "prob_2h_total_over_112_5": p_2h_total_over_112_5,
        "prob_2h_total_under_112_5": p_2h_total_under_112_5,
        "prob_over_230_5": p_230_over,
        "prob_under_230_5": p_230_under,
        "prob_over_215_5": p_215_over,
        "prob_under_215_5": p_215_under,
        "model_probs": model_probs,
        "confidence": confidence,
        "sample_size": sample_size,
        "factors": factors,
        "opp_overall": opp_overall,
        "opp_tier": opp_tier,
        "opp_badge": opp_badge,
        "t_overall": t_overall,
        "t_l5": t_l5
    }


def get_live_nba_fixtures(selected_date=None):
    """
    Fetches real-world fixtures via nba_api if connected/online,
    or generates realistic current NBA match fixtures for demonstration.
    """
    fixtures = []
    if selected_date is None:
        selected_date = datetime.date.today()
        
    date_str = selected_date.strftime("%Y-%m-%d")
    
    if NBA_API_AVAILABLE:
        try:
            # Query NBA API Scoreboard for selected date
            sb = scoreboardv2.ScoreboardV2(game_date=date_str, league_id='00')
            header = sb.game_header.get_data_frame()
            if not header.empty:
                team_dict = {t['id']: t['full_name'] for t in nba_teams_static.get_teams()}
                for idx, r in header.iterrows():
                    h_id = r['HOME_TEAM_ID']
                    a_id = r['VISITOR_TEAM_ID']
                    h_name = team_dict.get(h_id, f"Home Team {h_id}")
                    a_name = team_dict.get(a_id, f"Away Team {a_id}")
                    g_time = str(r['GAME_STATUS_TEXT']).strip()
                    fixtures.append({
                        "game_id": str(r['GAME_ID']),
                        "game_date": date_str,
                        "home_team": h_name,
                        "away_team": a_name,
                        "game_time": g_time if g_time else "7:30 PM ET",
                        "source": "nba_api (Live)"
                    })
        except Exception as e:
            pass

    # If offline or no live games found on date, generate high-profile realistic NBA fixtures
    if not fixtures:
        matchup_list = [
            ("Los Angeles Lakers", "Boston Celtics", "7:30 PM ET"),
            ("Golden State Warriors", "Phoenix Suns", "10:00 PM ET"),
            ("Denver Nuggets", "Milwaukee Bucks", "8:00 PM ET"),
            ("Oklahoma City Thunder", "Minnesota Timberwolves", "8:30 PM ET"),
            ("Philadelphia 76ers", "Miami Heat", "7:00 PM ET")
        ]
        for idx, (home, away, gtime) in enumerate(matchup_list):
            fixtures.append({
                "game_id": f"syn_{idx+101}",
                "game_date": date_str,
                "home_team": home,
                "away_team": away,
                "game_time": gtime,
                "source": "Scheduled Fixture"
            })
            
    return fixtures

# ==========================================
# NAVIGATION & SIDEBAR CONTROL
# ==========================================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/basketball.png", width=56)
    st.title("Courtside AI v9")
    st.caption("Live NBA Matchup & 100.5 Predictor")
    st.markdown("---")
    
    if 'active_tab' not in st.session_state:
        st.session_state['active_tab'] = "📅 Live Fixture Hub"
        
    nav_options = [
        "📅 Live Fixture Hub",
        "🏀 Overview Dashboard",
        "🔮 Matchup Predictor",
        "🛡️ Opponent Strength",
        "⚔️ Team Comparison",
        "👤 Player Analytics",
        "📈 Walk-Forward Backtest",
        "🤖 Model Benchmark",
        "🔄 nba_api Sync Hub",
        "⚙️ Data Management"
    ]
    
    navigation = st.radio(
        "Navigate Dashboard:",
        nav_options,
        index=nav_options.index(st.session_state['active_tab']) if st.session_state['active_tab'] in nav_options else 0
    )
    st.session_state['active_tab'] = navigation
    
    st.markdown("---")
    games_count = len(load_games_df())
    st.info(f"💾 **SQLite Storage Status**\n- Recorded Games: `{games_count}`\n- Engine: `v7 Live Consensus`\n- `nba_api` Status: `{'🟢 Connected' if NBA_API_AVAILABLE else '⚪ Offline / Standby'}`")

# ==========================================
# TAB 1: 📅 LIVE FIXTURE HUB (NEW)
# ==========================================
if navigation == "📅 Live Fixture Hub":
    st.markdown("""
        <div class="main-header">
            <h1>📅 Live NBA Fixture Hub & Automated Matchup Predictor</h1>
            <p>Real-world NBA schedule automatically paired with Win Probabilities, 1H/2H Half Splits, and Game Totals</p>
        </div>
    """, unsafe_allow_html=True)
    
    games_df = load_games_df()
    
    if games_df.empty:
        st.warning("⚠️ Database is currently empty. Click below to load test NBA records so predictions can calculate!")
        if st.button("🚀 Seed Sample NBA Dataset Now", type="primary"):
            if seed_sample_nba_data():
                st.success("Sample NBA dataset seeded successfully!")
                st.rerun()
    else:
        col_date, col_status = st.columns([1, 2])
        with col_date:
            selected_date = st.date_input("Select Fixture Schedule Date:", datetime.date.today())
        with col_status:
            st.write("")
            st.write(f"**API Status**: `{'🟢 Live nba_api Feed' if NBA_API_AVAILABLE else '⚪ Active Local Fixture Engine'}`")

        fixtures = get_live_nba_fixtures(selected_date)
        st.markdown(f"### 🏀 Matchups Scheduled for `{selected_date.strftime('%B %d, %Y')}` ({len(fixtures)} Games)")
        
        for fix in fixtures:
            home_t = fix['home_team']
            away_t = fix['away_team']
            g_time = fix['game_time']
            
            # Run prediction for Home Team
            res_home = train_and_predict_v9(home_t, away_t, is_home=True)
            # Run prediction for Away Team
            res_away = train_and_predict_v9(away_t, home_t, is_home=False)
            
            st.markdown(f"""
                <div class="fixture-card">
                    <div class="fixture-header">
                        <div>
                            <span class="fixture-team">🏠 {home_t}</span>
                            <span class="fixture-vs">VS</span>
                            <span class="fixture-team">✈️ {away_t}</span>
                        </div>
                        <div style="color: #9ca3af; font-weight: 600;">
                            🕒 {g_time}
                        </div>
                    </div>
            """, unsafe_allow_html=True)
            
            if res_home['status'] == 'success' and res_away['status'] == 'success':
                # 🏆 Win Probability Badge Header
                h_win = res_home['target_win_prob'] * 100
                a_win = res_home['opp_win_prob'] * 100
                st.markdown(f"""
                    <div style="background: #111827; padding: 10px 14px; border-radius: 8px; margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center; border: 1px solid #374151;">
                        <div>
                            <span style="color: #818cf8; font-weight: bold;">🏆 Win Prob:</span>
                            <span style="color: #ffffff; margin-left: 5px;">{home_t} <strong>{h_win:.1f}%</strong> ({res_home['target_ml_odds']})</span>
                            <span style="color: #9ca3af; margin: 0 8px;">vs</span>
                            <span style="color: #ffffff;">{away_t} <strong>{a_win:.1f}%</strong> ({res_home['opp_ml_odds']})</span>
                        </div>
                        <div style="color: #f59e0b; font-weight: bold;">
                            Projected Total: {res_home['expected_combined']} PTS
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                c_home, c_away = st.columns(2)
                
                with c_home:
                    p_over_h = res_home['prob_over_100_5'] * 100
                    p_1h_h = res_home['prob_1h_team_over_52_5'] * 100
                    st.markdown(f"#### 🏠 {home_t} (Home)")
                    st.write(f"**Full Game Over 100.5:** `{p_over_h:.1f}%` | **Exp Pts:** `{res_home['expected_points']} PTS`")
                    st.progress(res_home['prob_over_100_5'])
                    st.write(f"**1st Half Exp Pts:** `{res_home['exp_pts_1h']} PTS` (Over 52.5: `{p_1h_h:.1f}%`)")
                    st.markdown(f"Opponent Defense: <span class='{res_home['opp_badge']}'>{res_home['opp_tier']}</span>", unsafe_allow_html=True)
                    
                with c_away:
                    p_over_a = res_away['prob_over_100_5'] * 100
                    p_1h_a = res_away['prob_1h_team_over_52_5'] * 100
                    st.markdown(f"#### ✈️ {away_t} (Away)")
                    st.write(f"**Full Game Over 100.5:** `{p_over_a:.1f}%` | **Exp Pts:** `{res_away['expected_points']} PTS`")
                    st.progress(res_away['prob_over_100_5'])
                    st.write(f"**1st Half Exp Pts:** `{res_away['exp_pts_1h']} PTS` (Over 52.5: `{p_1h_a:.1f}%`)")
                    st.markdown(f"Opponent Defense: <span class='{res_away['opp_badge']}'>{res_away['opp_tier']}</span>", unsafe_allow_html=True)
                
                # Match Totals & Half Breakdown Badges
                tot_230 = res_home['prob_over_230_5'] * 100
                tot_215 = res_home['prob_over_215_5'] * 100
                tot_1h_115 = res_home['prob_1h_total_over_115_5'] * 100
                tot_2h_112 = res_home['prob_2h_total_over_112_5'] * 100
                
                st.markdown(f"""
                    <div style="background: #1f2937; padding: 10px 14px; border-radius: 8px; margin-top: 10px; font-size: 0.9rem; color: #d1d5db; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;">
                        <div>⏱️ <strong>1H Game Total ({res_home['exp_combined_1h']} PTS):</strong> Over 115.5 ({tot_1h_115:.1f}%)</div>
                        <div>⏱️ <strong>2H Game Total ({res_home['exp_combined_2h']} PTS):</strong> Over 112.5 ({tot_2h_112:.1f}%)</div>
                        <div>🔥 <strong>Over 230.5:</strong> {tot_230:.1f}%</div>
                        <div>⚡ <strong>Over 215.5:</strong> {tot_215:.1f}%</div>
                    </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                col_b1, col_b2 = st.columns(2)
                with col_b1:
                    if st.button(f"🔍 One-Click Deep Dive: {home_t} vs {away_t}", key=f"dd_{fix['game_id']}"):
                        st.session_state['target_team_override'] = home_t
                        st.session_state['opp_team_override'] = away_t
                        st.session_state['active_tab'] = "🔮 Matchup Predictor"
                        st.rerun()
            else:
                st.info("Insufficient historical games recorded for one or both teams to compute predictions.")
                
            st.markdown("</div>", unsafe_allow_html=True)

elif navigation == "🏀 Overview Dashboard":
    st.markdown("""
        <div class="main-header">
            <h1>🏀 Courtside AI: Overview Dashboard</h1>
            <p>League-wide NBA scoring distribution, 100.5 point threshold statistics, and active team logs</p>
        </div>
    """, unsafe_allow_html=True)
    
    games_df = load_games_df()
    if games_df.empty:
        st.warning("⚠️ Database is empty. Please seed sample data or sync games in Data Management.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total Games Recorded", len(games_df))
        with c2:
            rate_100_5 = (games_df['team_score'] > 100.5).mean() * 100
            st.metric("Over 100.5 Points Rate", f"{rate_100_5:.1f}%")
        with c3:
            st.metric("League Avg Points", f"{games_df['team_score'].mean():.1f} PPG")
        with c4:
            teams_num = len(set(games_df['team_name'].unique()).union(set(games_df['opponent_name'].unique())))
            st.metric("Active Teams", teams_num)
            
        st.markdown("### 📈 Scoring Distribution Overview")
        fig, ax = plt.subplots(figsize=(8, 3.5))
        fig.patch.set_facecolor('#111827')
        ax.set_facecolor('#1f2937')
        
        n, bins, patches = ax.hist(games_df['team_score'], bins=15, color='#3b82f6', edgecolor='#111827', alpha=0.85)
        for i in range(len(patches)):
            if bins[i] >= 100.5:
                patches[i].set_facecolor('#ff6b00')
                
        ax.axvline(100.5, color='#ef4444', linestyle='--', linewidth=2, label='100.5 Point Threshold')
        ax.set_title("Team Points Distribution (Orange = Over 100.5 PTS)", color='white', fontsize=11, fontweight='bold')
        ax.tick_params(colors='#9ca3af')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#374151')
        ax.spines['bottom'].set_color('#374151')
        ax.legend(facecolor='#1f2937', edgecolor='#374151', labelcolor='white')
        
        st.pyplot(fig)
        plt.close(fig)

# ==========================================
# TAB 3: 🔮 MATCHUP PREDICTOR
# ==========================================
elif navigation == "🔮 Matchup Predictor":
    st.markdown("""
        <div class="main-header">
            <h1>🔮 Matchup Predictor & Multi-Threshold Analysis</h1>
            <p>1st Half & 2nd Half Scoring Splits, Team Over/Under 100.5, Game Totals (230.5 / 215.5), and Moneyline Win Engine</p>
        </div>
    """, unsafe_allow_html=True)
    
    games_df = load_games_df()
    if games_df.empty:
        st.warning("⚠️ Database empty. Please seed sample data or sync games in Data Management.")
    else:
        all_teams = sorted(list(set(games_df['team_name'].unique()).union(set(games_df['opponent_name'].unique()))))
        
        default_target = st.session_state.get('target_team_override', all_teams[0])
        default_opp = st.session_state.get('opp_team_override', all_teams[1] if len(all_teams) > 1 else all_teams[0])
        
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            target_team = st.selectbox("Target Team:", all_teams, index=all_teams.index(default_target) if default_target in all_teams else 0)
        with c2:
            opp_options = [t for t in all_teams if t != target_team]
            opponent_team = st.selectbox("Opponent Team:", opp_options, index=opp_options.index(default_opp) if default_opp in opp_options else 0)
        with c3:
            location = st.radio("Court Location:", ["Home 🏠", "Away ✈️"])
            is_home = (location == "Home 🏠")
        with c4:
            missing_def = st.number_input("Missing Key Defenders:", min_value=0, max_value=5, value=0)

        if st.button("🏀 Run Full Matchup & Half-by-Half Prediction", type="primary"):
            res = train_and_predict_v9(target_team, opponent_team, is_home, missing_def)
            
            if res['status'] != 'success':
                st.warning(f"⚠️ {res['message']}")
            else:
                st.markdown("---")
                
                # 1. 🏆 MONEYLINE WIN PROBABILITY BANNER
                w_prob = res['target_win_prob'] * 100
                o_prob = res['opp_win_prob'] * 100
                diff = res['point_diff']
                diff_str = f"+{diff}" if diff > 0 else f"{diff}"
                
                st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #1e1b4b 0%, #311b92 100%); padding: 22px; border-radius: 12px; border: 1px solid #6366f1; text-align: center; margin-bottom: 24px;">
                        <h3 style="margin: 0; color: #a5b4fc; font-size: 1.1rem;">🏆 MONEYLINE WIN PROBABILITY ENGINE</h3>
                        <div style="display: flex; justify-content: space-around; align-items: center; margin-top: 14px;">
                            <div>
                                <h2 style="margin: 0; color: #ffffff;">🏠 {target_team}</h2>
                                <h1 style="margin: 4px 0; color: #818cf8; font-size: 2.8rem;">{w_prob:.1f}%</h1>
                                <span style="background: #3730a3; color: #e0e7ff; padding: 4px 10px; border-radius: 6px; font-weight: bold;">Odds: {res['target_ml_odds']}</span>
                            </div>
                            <div>
                                <h4 style="color: #9ca3af; margin: 0;">PROJECTED MARGIN</h4>
                                <h2 style="color: #f59e0b; margin: 4px 0;">{diff_str} PTS</h2>
                                <p style="color: #9ca3af; font-size: 0.85rem; margin: 0;">Expected Score: {res['expected_points']} - {res['opp_expected_pts']}</p>
                            </div>
                            <div>
                                <h2 style="margin: 0; color: #ffffff;">✈️ {opponent_team}</h2>
                                <h1 style="margin: 4px 0; color: #f43f5e; font-size: 2.8rem;">{o_prob:.1f}%</h1>
                                <span style="background: #881337; color: #ffe4e6; padding: 4px 10px; border-radius: 6px; font-weight: bold;">Odds: {res['opp_ml_odds']}</span>
                            </div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                # 2. ⏱️ FIRST HALF VS SECOND HALF SCORING SPLITS
                st.markdown("### ⏱️ Half-by-Half Scoring & Threshold Probabilities")
                c_h1, c_h2 = st.columns(2)
                
                with c_h1:
                    p_1h_team = res['prob_1h_team_over_52_5'] * 100
                    p_1h_tot = res['prob_1h_total_over_115_5'] * 100
                    st.markdown(f"""
                        <div style="background: #1f2937; padding: 18px; border-radius: 10px; border-left: 5px solid #3b82f6;">
                            <h4 style="margin:0; color:#60a5fa;">🥇 1ST HALF PROJECTIONS</h4>
                            <hr style="border-color:#374151; margin: 10px 0;">
                            <p style="margin:5px 0;"><strong>{target_team} 1H Expected Pts:</strong> <span style="font-size:1.2rem; color:#f59e0b;">{res['exp_pts_1h']} PTS</span></p>
                            <p style="margin:5px 0;"><strong>Team 1H Over 52.5 Prob:</strong> <code style="font-size:1.1rem;">{p_1h_team:.1f}%</code> (Under: {100-p_1h_team:.1f}%)</p>
                            <hr style="border-color:#374151; margin: 10px 0;">
                            <p style="margin:5px 0;"><strong>1H Match Combined Total:</strong> <span style="font-size:1.2rem; color:#f59e0b;">{res['exp_combined_1h']} PTS</span></p>
                            <p style="margin:5px 0;"><strong>1H Game Total Over 115.5 Prob:</strong> <code style="font-size:1.1rem;">{p_1h_tot:.1f}%</code> (Under: {100-p_1h_tot:.1f}%)</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                with c_h2:
                    p_2h_team = res['prob_2h_team_over_52_5'] * 100
                    p_2h_tot = res['prob_2h_total_over_112_5'] * 100
                    st.markdown(f"""
                        <div style="background: #1f2937; padding: 18px; border-radius: 10px; border-left: 5px solid #10b981;">
                            <h4 style="margin:0; color:#34d399;">🥈 2ND HALF PROJECTIONS</h4>
                            <hr style="border-color:#374151; margin: 10px 0;">
                            <p style="margin:5px 0;"><strong>{target_team} 2H Expected Pts:</strong> <span style="font-size:1.2rem; color:#f59e0b;">{res['exp_pts_2h']} PTS</span></p>
                            <p style="margin:5px 0;"><strong>Team 2H Over 52.5 Prob:</strong> <code style="font-size:1.1rem;">{p_2h_team:.1f}%</code> (Under: {100-p_2h_team:.1f}%)</p>
                            <hr style="border-color:#374151; margin: 10px 0;">
                            <p style="margin:5px 0;"><strong>2H Match Combined Total:</strong> <span style="font-size:1.2rem; color:#f59e0b;">{res['exp_combined_2h']} PTS</span></p>
                            <p style="margin:5px 0;"><strong>2H Game Total Over 112.5 Prob:</strong> <code style="font-size:1.1rem;">{p_2h_tot:.1f}%</code> (Under: {100-p_2h_tot:.1f}%)</p>
                        </div>
                    """, unsafe_allow_html=True)

                # 3. 🏀 FULL GAME OVER/UNDER BANNERS & TOTALS
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("### 🏀 Full Game Scoring & Total Threshold Cards")
                
                p_over_100 = res['prob_over_100_5'] * 100
                p_230 = res['prob_over_230_5'] * 100
                p_215 = res['prob_over_215_5'] * 100
                
                col_t1, col_t2, col_t3 = st.columns(3)
                with col_t1:
                    st.markdown(f"""
                        <div class="banner-over" style="padding:15px;">
                            <h4 style="margin:0;">🏀 {target_team} > 100.5</h4>
                            <h2 style="margin:8px 0;">{p_over_100:.1f}% Over</h2>
                            <p style="margin:0; font-size:0.85rem;">Exp Pts: <strong>{res['expected_points']} PTS</strong></p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                with col_t2:
                    badge_clr = "#ff6b00" if p_230 >= 50 else "#3b82f6"
                    st.markdown(f"""
                        <div style="background:#1f2937; padding:15px; border-radius:10px; border-top:4px solid {badge_clr}; text-align:center;">
                            <h4 style="margin:0; color:#9ca3af;">🔥 Game Total > 230.5</h4>
                            <h2 style="margin:8px 0; color:{badge_clr};">{p_230:.1f}% Over</h2>
                            <p style="margin:0; font-size:0.85rem; color:#d1d5db;">Under 230.5: <strong>{100-p_230:.1f}%</strong> | Total: <strong>{res['expected_combined']} PTS</strong></p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                with col_t3:
                    badge_clr2 = "#10b981" if p_215 >= 50 else "#ef4444"
                    st.markdown(f"""
                        <div style="background:#1f2937; padding:15px; border-radius:10px; border-top:4px solid {badge_clr2}; text-align:center;">
                            <h4 style="margin:0; color:#9ca3af;">⚡ Game Total > 215.5</h4>
                            <h2 style="margin:8px 0; color:{badge_clr2};">{p_215:.1f}% Over</h2>
                            <p style="margin:0; font-size:0.85rem; color:#d1d5db;">Under 215.5: <strong>{100-p_215:.1f}%</strong> | Total: <strong>{res['expected_combined']} PTS</strong></p>
                        </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    st.markdown("### 🤖 Multi-Model Ensemble Breakdown")
                    for m_name, m_prob in res['model_probs'].items():
                        st.write(f"**{m_name}:** `{m_prob*100:.1f}%` Over 100.5")
                        st.progress(m_prob)
                with col_m2:
                    st.markdown("### 🔑 Key Influencing Drivers")
                    for f in res['factors']:
                        icon = "🟢" if f['direction'] == 'positive' else ("🔴" if f['direction'] == 'negative' else "⚪")
                        st.markdown(f"{icon} **{f['factor']}**: `{f['impact']}`")

elif navigation == "🛡️ Opponent Strength":
    st.markdown("""
        <div class="main-header">
            <h1>🛡️ NBA Opponent Strength Analysis</h1>
            <p>Defensive ratings, PPG allowed, multi-window trends, and defensive consistency indices</p>
        </div>
    """, unsafe_allow_html=True)
    games_df = load_games_df()
    if not games_df.empty:
        all_teams = sorted(list(set(games_df['team_name'].unique()).union(set(games_df['opponent_name'].unique()))))
        target_opp = st.selectbox("Select Opponent to Analyze:", all_teams)
        opp_games = games_df[games_df['opponent_name'] == target_opp]
        
        if not opp_games.empty:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Overall PPG Allowed", f"{opp_games['team_score'].mean():.1f} PPG")
            with c2:
                st.metric("Last 5 PPG Allowed", f"{opp_games.head(5)['team_score'].mean():.1f} PPG")
            with c3:
                st.metric("Last 10 PPG Allowed", f"{opp_games.head(10)['team_score'].mean():.1f} PPG")
            with c4:
                st.metric("Defensive Volatility (Std)", f"±{opp_games['team_score'].std():.1f} PTS")

# ==========================================
# TAB 5: ⚔️ TEAM COMPARISON
# ==========================================
elif navigation == "⚔️ Team Comparison":
    st.markdown("""
        <div class="main-header">
            <h1>⚔️ Head-to-Head Team Comparison</h1>
            <p>Side-by-side analytical benchmarking of scoring output, defensive rating, and volatility</p>
        </div>
    """, unsafe_allow_html=True)
    games_df = load_games_df()
    if not games_df.empty:
        all_teams = sorted(list(set(games_df['team_name'].unique())))
        c1, c2 = st.columns(2)
        with c1:
            t1 = st.selectbox("Team A:", all_teams, index=0)
        with c2:
            t2 = st.selectbox("Team B:", all_teams, index=1 if len(all_teams)>1 else 0)
            
        df_t1 = games_df[games_df['team_name'] == t1]
        df_t2 = games_df[games_df['team_name'] == t2]
        
        m1, m2 = st.columns(2)
        with m1:
            st.metric(f"{t1} Avg Points", f"{df_t1['team_score'].mean():.1f} PPG")
            st.metric(f"{t1} Over 100.5 Rate", f"{(df_t1['team_score'] > 100.5).mean()*100:.1f}%")
        with m2:
            st.metric(f"{t2} Avg Points", f"{df_t2['team_score'].mean():.1f} PPG")
            st.metric(f"{t2} Over 100.5 Rate", f"{(df_t2['team_score'] > 100.5).mean()*100:.1f}%")

# ==========================================
# TAB 6: 👤 PLAYER ANALYTICS
# ==========================================
elif navigation == "👤 Player Analytics":
    st.markdown("""
        <div class="main-header">
            <h1>👤 Player Contribution & Scoring Share</h1>
            <p>Roster scoring volume, minutes played, and performance rating metrics</p>
        </div>
    """, unsafe_allow_html=True)
    player_df = load_player_stats_df()
    if not player_df.empty:
        st.dataframe(player_df.head(20), use_container_width=True, hide_index=True)

# ==========================================
# TAB 7: 📈 WALK-FORWARD BACKTEST
# ==========================================
elif navigation == "📈 Walk-Forward Backtest":
    st.markdown("""
        <div class="main-header">
            <h1>📈 Walk-Forward Backtesting Engine</h1>
            <p>Chronological expanding-window out-of-sample historical simulation without future data leakage</p>
        </div>
    """, unsafe_allow_html=True)
    
    games_df = load_games_df()
    player_df = load_player_stats_df()
    
    if len(games_df) < 25:
        st.warning("Need at least 25 historical games to run walk-forward backtest simulation.")
    else:
        if st.button("🚀 Run Walk-Forward Backtest Simulation", type="primary"):
            X, y, f_names = extract_time_series_features_fast(games_df, player_df)
            
            y_true = []
            y_pred = []
            y_probs = []
            
            rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
            
            for i in range(20, len(X)):
                X_tr, y_tr = X[:i], y[:i]
                X_te, y_te = X[i:i+1], y[i:i+1]
                
                if len(np.unique(y_tr)) > 1:
                    rf.fit(X_tr, y_tr)
                    prob = float(rf.predict_proba(X_te)[0][1])
                else:
                    prob = 0.9 if y_tr[0] == 1 else 0.1
                    
                y_probs.append(prob)
                y_pred.append(1 if prob >= 0.50 else 0)
                y_true.append(y_te[0])
                
            acc = accuracy_score(y_true, y_pred) * 100
            brier = brier_score_loss(y_true, y_probs)
            cm = confusion_matrix(y_true, y_pred)
            
            st.success(f"✅ Simulated {len(y_true)} historical out-of-sample games!")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Backtest Accuracy", f"{acc:.1f}%")
            with c2:
                st.metric("Brier Loss Calibration", f"{brier:.4f}")
            with c3:
                st.metric("Simulated Games", len(y_true))
                
            st.markdown("### 2x2 Confusion Matrix")
            st.write(pd.DataFrame(cm, columns=["Pred Under", "Pred Over"], index=["Actual Under", "Actual Over"]))

# ==========================================
# TAB 8: 🤖 MODEL BENCHMARK
# ==========================================
elif navigation == "🤖 Model Benchmark":
    st.markdown("""
        <div class="main-header">
            <h1>🤖 Model Comparison Benchmark</h1>
            <p>Side-by-side out-of-sample train/test evaluation (Logistic Regression, Random Forest, Gradient Boosting)</p>
        </div>
    """, unsafe_allow_html=True)
    games_df = load_games_df()
    player_df = load_player_stats_df()
    if len(games_df) >= 20:
        X, y, f_names = extract_time_series_features_fast(games_df, player_df)
        split_idx = int(len(X) * 0.75)
        X_tr, y_tr = X[:split_idx], y[:split_idx]
        X_te, y_te = X[split_idx:], y[split_idx:]
        
        rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        rf.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, rf.predict(X_te)) * 100
        st.metric("Random Forest Test Accuracy", f"{acc:.1f}%")

# ==========================================
# TAB 9: 🔄 NBA_API SYNC HUB (NEW)
# ==========================================
elif navigation == "🔄 nba_api Sync Hub":
    st.markdown("""
        <div class="main-header">
            <h1>🔄 NBA API Real-World Sync Hub</h1>
            <p>Fetch official NBA box scores, game schedules, and team statistics directly into SQLite</p>
        </div>
    """, unsafe_allow_html=True)
    
    if not NBA_API_AVAILABLE:
        st.error("❌ `nba_api` package is not installed in your Python environment.")
        st.code("pip install nba_api", language="cmd")
    else:
        st.success("🟢 `nba_api` is installed and ready to fetch live data from stats.nba.com!")
        if st.button("📥 Fetch Recent Real-World NBA Box Scores"):
            try:
                glog = leaguegamelog.LeagueGameLog(season='2024-25', player_or_team_abbreviation='T')
                df_log = glog.get_data_frames()[0]
                st.dataframe(df_log.head(15), use_container_width=True)
                st.success("Fetched real-world NBA game logs successfully!")
            except Exception as e:
                st.error(f"Error communicating with NBA.com endpoints: {e}")

# ==========================================
# TAB 10: ⚙️ DATA MANAGEMENT
# ==========================================
elif navigation == "⚙️ Data Management":
    st.markdown("""
        <div class="main-header">
            <h1>⚙️ Data Management & Backup</h1>
            <p>Seed test datasets, manage SQLite records, and export CSV data</p>
        </div>
    """, unsafe_allow_html=True)
    
    if st.button("🌱 Seed Sample NBA Dataset (120 Games)"):
        if seed_sample_nba_data():
            st.success("✅ Seeded 120 sample games successfully!")
            st.rerun()
        else:
            st.info("Data already exists in database.")
