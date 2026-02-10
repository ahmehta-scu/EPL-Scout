import re
import unicodedata
from difflib import get_close_matches

import pandas as pd
import requests
from understatapi import UnderstatClient

# utility and helper functions
class DataUtils:
    @staticmethod
    def norm_text(s):
        if s is None:
            return ""
        s = str(s)
        s = unicodedata.normalize("NFKD", s)
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
        s = s.lower().strip()
        s = re.sub(r"[^a-z0-9]+", "", s)
        return s

    @staticmethod
    def to_num(df, cols):
        for c in cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    @staticmethod
    def per90(series, minutes):
        mins = minutes.replace(0, pd.NA)
        return (series / mins) * 90

    @staticmethod
    def coalesce(primary, secondary):
        if primary is None:
            return secondary
        if secondary is None:
            return primary
        return primary.combine_first(secondary)

# external data fetchers
class StatsFetcher:
    def fetch_fpl_bootstrap():
        url = "https://fantasy.premierleague.com/api/bootstrap-static/"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        return r.json()
    
    def fetch_understat_league_players(season):
        with UnderstatClient() as understat:
            return understat.league(league="EPL").get_player_data(season=str(season))

# dataset construction
class DataBuilder:
    def build_fpl_df(data):
        players = pd.DataFrame(data["elements"])
        teams = pd.DataFrame(data["teams"])[["id", "name", "short_name"]].rename(columns={"id": "team_id"})
        pos = pd.DataFrame(data["element_types"])[["id", "singular_name_short"]].rename(columns={"id": "pos_id"})
        fpl = players.merge(teams, left_on="team", right_on="team_id", how="left").merge(pos, left_on="element_type", right_on="pos_id", how="left")

        keep = [
            "id",
            "first_name",
            "second_name",
            "web_name",
            "name",
            "short_name",
            "singular_name_short",
            "minutes",
            "starts",
            "goals_scored",
            "assists",
            "clean_sheets",
            "goals_conceded",
            "saves",
            "yellow_cards",
            "red_cards",
            "influence",
            "creativity",
            "threat",
            "ict_index",
        ]
        fpl = fpl[[c for c in keep if c in fpl.columns]].copy()

        DataUtils.to_num(
            fpl,
            [
                "minutes",
                "starts",
                "goals_scored",
                "assists",
                "clean_sheets",
                "goals_conceded",
                "saves",
                "yellow_cards",
                "red_cards",
                "influence",
                "creativity",
                "threat",
                "ict_index",
            ],
        )

        fpl["player_name"] = (fpl["first_name"].fillna("") + " " + fpl["second_name"].fillna("")).str.strip()
        fpl["player_key"] = fpl["player_name"].map(DataUtils.norm_text)
        fpl["team_key"] = fpl["name"].map(DataUtils.norm_text)

        rename_map = {c: f"FPL_{c}" for c in fpl.columns if c not in ["player_key", "team_key"]}
        fpl = fpl.rename(columns=rename_map)
        return fpl

    def build_understat_df(players):
        us = pd.DataFrame(players)
        DataUtils.to_num(
            us,
            [
                "id",
                "games",
                "time",
                "goals",
                "xG",
                "assists",
                "xA",
                "shots",
                "key_passes",
                "yellow_cards",
                "red_cards",
                "npg",
                "npxG",
                "xGChain",
                "xGBuildup",
            ],
        )
        us["player_key"] = us["player_name"].map(DataUtils.norm_text)
        us["team_key_raw"] = us["team_title"].map(DataUtils.norm_text)
        return us

    def map_understat_teams_to_fpl(us, fpl):
        fpl_team_keys = sorted(fpl["team_key"].dropna().unique().tolist())
        us_team_keys = sorted(us["team_key_raw"].dropna().unique().tolist())
        team_map = {}
        for utk in us_team_keys:
            match = get_close_matches(utk, fpl_team_keys, n=1, cutoff=0.60)
            team_map[utk] = match[0] if match else utk
        us = us.copy()
        us["team_key"] = us["team_key_raw"].map(lambda x: team_map.get(x, x))
        map_df = pd.DataFrame({"understat_team_key": list(team_map.keys()), "mapped_fpl_team_key": list(team_map.values())})
        return us, map_df

class MasterPipeline:
    def __init__(self, fetcher=None, builder=None):
        self.fetcher = fetcher or StatsFetcher()
        self.builder = builder or DataBuilder()

    def build_master(self, season):
        fpl_data = self.fetcher.fetch_fpl_bootstrap()
        fpl = self.builder.build_fpl_df(fpl_data)

        us_players = self.fetcher.fetch_understat_league_players(season)
        us = self.builder.build_understat_df(us_players)
        us, team_map_df = self.builder.map_understat_teams_to_fpl(us, fpl)

        us = us.rename(columns={c: f"US_{c}" for c in us.columns if c not in ["player_key", "team_key"]})
        raw = fpl.merge(us, on=["player_key", "team_key"], how="left", indicator=True)
        raw["merge_status"] = raw["_merge"].map({
            "both": "matched",
            "left_only": "no_understat_match",
            "right_only": "no_fpl_match",
        })
        raw = raw.drop(columns=["_merge"])

        master = pd.DataFrame()
        master["player_name"] = DataUtils.coalesce(raw.get("FPL_player_name"), raw.get("US_player_name"))
        master["team"] = DataUtils.coalesce(raw.get("FPL_name"), raw.get("US_team_title"))
        master["team_short"] = raw.get("FPL_short_name")
        master["position"] = DataUtils.coalesce(raw.get("FPL_singular_name_short"), raw.get("US_position"))
        master["minutes"] = DataUtils.coalesce(raw.get("FPL_minutes"), raw.get("US_time"))
        master["goals"] = DataUtils.coalesce(raw.get("FPL_goals_scored"), raw.get("US_goals"))
        master["assists"] = DataUtils.coalesce(raw.get("FPL_assists"), raw.get("US_assists"))

        for col in ["goals", "assists"]:
            master[f"{col}_p90"] = DataUtils.per90(master[col], master["minutes"])

        return {
            "master": master,
            "raw": raw,
            "team_mapping": team_map_df,
        }

def write_excel(frames, path):
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in frames.items():
            df.to_excel(writer, sheet_name=name.upper(), index=False)
    return path
