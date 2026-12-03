"""
Courtside AI v7 - Standalone NBA Live Data Fetcher Script
Uses nba_api to pull real NBA schedule fixtures and game box scores directly into SQLite courtside_ai.db.
"""

import sys
import sqlite3
import datetime
import time

try:
    from nba_api.stats.endpoints import scoreboardv2, leaguegamelog
    from nba_api.stats.static import teams as nba_teams_static
    print("✅ nba_api successfully imported.")
except ImportError:
    print("❌ nba_api is not installed. Run: pip install nba_api")
    sys.exit(1)

DB_FILE = "courtside_ai.db"

def sync_recent_nba_games(season='2024-25', limit=50):
    print(f"🔄 Syncing real-world NBA game logs for season {season}...")
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    try:
        glog = leaguegamelog.LeagueGameLog(season=season, player_or_team_abbreviation='T')
        df = glog.get_data_frames()[0]
        
        if df.empty:
            print("No games returned from NBA endpoints.")
            return
            
        print(f"Retrieved {len(df)} game entries from NBA.com")
        added_count = 0
        
        # Group by GAME_ID to get pairs of teams (Home vs Away)
        grouped = df.groupby('GAME_ID')
        for game_id, group in grouped:
            if len(group) == 2:
                row1 = group.iloc[0]
                row2 = group.iloc[1]
                
                # Identify Home team (MATCHUP contains 'vs.')
                if 'vs.' in str(row1['MATCHUP']):
                    home_row, away_row = row1, row2
                else:
                    home_row, away_row = row2, row1
                    
                g_date = str(home_row['GAME_DATE'])
                home_team = str(home_row['TEAM_NAME'])
                away_team = str(away_row['TEAM_NAME'])
                home_score = int(home_row['PTS'])
                away_score = int(away_row['PTS'])
                
                # Check if game already exists
                cursor.execute(
                    "SELECT COUNT(*) FROM games WHERE game_date = ? AND team_name = ? AND opponent_name = ?",
                    (g_date, home_team, away_team)
                )
                if cursor.fetchone()[0] == 0:
                    cursor.execute("""
                        INSERT INTO games (game_date, team_name, opponent_name, team_score, opponent_score, is_home)
                        VALUES (?, ?, ?, ?, ?, 1)
                    """, (g_date, home_team, away_team, home_score, away_score))
                    
                    cursor.execute("""
                        INSERT INTO games (game_date, team_name, opponent_name, team_score, opponent_score, is_home)
                        VALUES (?, ?, ?, ?, ?, 0)
                    """, (g_date, away_team, home_team, away_score, home_score))
                    added_count += 1
                    
                if added_count >= limit:
                    break
                    
        conn.commit()
        print(f"✅ Successfully synced {added_count} real NBA games into {DB_FILE}!")
    except Exception as e:
        print(f"❌ Error fetching games from NBA API: {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    sync_recent_nba_games()
