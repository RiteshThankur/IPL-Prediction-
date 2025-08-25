# live_scraper.py

import requests
from bs4 import BeautifulSoup

CRICBUZZ_LIVE_URL = "https://www.cricbuzz.com/cricket-match/live-scores"

def get_live_match():
    try:
        resp = requests.get(CRICBUZZ_LIVE_URL, timeout=10, headers={
            "User-Agent": "Mozilla/5.0"
        })
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"Network error: {e}")
        return None

    soup = BeautifulSoup(resp.text, "html.parser")

    # Find the first live match block
    match_block = soup.find("div", class_="cb-col cb-col-100 cb-ltst-wgt-hdr")
    if not match_block:
        print("No live match block found")
        return None

    # Extract match title
    match_title_elem = match_block.find("h3")
    match_title = match_title_elem.get_text(strip=True) if match_title_elem else "Unknown Match"

    # Extract teams
    teams = match_block.find_all("span", class_="text-bold")
    team1 = teams[0].get_text(strip=True) if len(teams) > 0 else "Unknown Team 1"
    team2 = teams[1].get_text(strip=True) if len(teams) > 1 else "Unknown Team 2"

    # Extract venue (if available)
    venue_elem = match_block.find("span", class_="text-gray")
    venue = venue_elem.get_text(strip=True) if venue_elem else "Unknown Venue"

    # Extract toss winner (if available)
    toss_elem = match_block.find("div", class_="cb-text-complete")
    toss_winner = toss_elem.get_text(strip=True) if toss_elem else None

    return {
        "match": match_title,
        "team1": team1,
        "team2": team2,
        "venue": venue,
        "toss_winner": toss_winner
    }
