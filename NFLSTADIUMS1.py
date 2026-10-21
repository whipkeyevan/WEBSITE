import nflreadpy as nfl
import pandas as pd

games = nfl.load_schedules(seasons=range(2010, 2026)).to_pandas()
injuries = nfl.load_injuries(seasons=range(2010, 2026)).to_pandas()

# ---------- Games ----------
# ---------- Merge stadiums that were renamed (same building, new name) ----------
STADIUM_RENAMES = {
    "CenturyLink Field": "Lumen Field",
    "Paul Brown Stadium": "Paycor Stadium",
    "Ralph Wilson Stadium": "Highmark Stadium",
    "New Era Field": "Highmark Stadium",
    "LP Field": "Nissan Stadium",
    "Reliant Stadium": "NRG Stadium",
    "Cowboys Stadium": "AT&T Stadium",
    "GEHA Field at Arrowhead Stadium": "Arrowhead Stadium",
    "University of Phoenix Stadium": "State Farm Stadium",
    "Sun Life Stadium": "Hard Rock Stadium",
    "EverBank Field": "TIAA Bank Stadium",
    "O.co Coliseum": "Oakland-Alameda County Coliseum",
    "Heinz Field": "Acrisure Stadium",
    "FirstEnergy Stadium": "Cleveland Browns Stadium",
    "Sports Authority Field at Mile High": "Empower Field at Mile High",
    "Invesco Field at Mile High": "Empower Field at Mile High",
    "Caesars Superdome": "Mercedes-Benz Superdome",
    "Northwest Stadium": "FedExField",
    "Louisiana Superdome": "Mercedes-Benz Superdome",
    "New Meadowlands Stadium": "MetLife Stadium",
    "Qwest Field": "Lumen Field",
    "Ring Central Coliseum": "Oakland-Alameda County Coliseum",
}
games["stadium"] = games["stadium"].replace(STADIUM_RENAMES)
print(sorted(games["stadium"].dropna().unique()))   # check for any names still split

games["is_neutral"] = games["location"] == "Neutral"
games["is_super_bowl"] = games["game_type"] == "SB"

# 1. Normal games at a team's own stadium (your main dataset)
home_games = games[~games["is_neutral"]]

# 2. Neutral-site games, with Super Bowls split from international and other games
super_bowls = games[games["is_neutral"] & games["is_super_bowl"]]
international = games[games["is_neutral"] & ~games["is_super_bowl"]]

# ---------- Injuries ----------
inj = injuries.copy()

# Remove bad rows (the "\n" entries), keep Out/Doubtful players, regular season only
inj = inj[inj["position"].str.fullmatch(r"[A-Z]{1,3}", na=False)]
inj = inj[inj["report_status"].isin(["Out", "Doubtful"])]
inj = inj[inj["game_type"] == "REG"]
inj["season"] = inj["season"].astype(int)
inj["week"] = inj["week"].astype(int)

# Body region from keywords in the injury text
REGIONS = {
    "head_neck":  ["concussion", "head", "neck", "eye", "jaw", "nose", "throat", "stinger"],
    "upper_body": ["shoulder", "elbow", "wrist", "hand", "thumb", "finger", "arm",
                   "clavicle", "collarbone", "sternoclavicular", "bicep", "tricep"],
    "core":       ["back", "rib", "chest", "abdom", "pectoral", "oblique", "stomach",
                   "core", "lumbar", "hernia", "pelvis", "lung", "kidney", "spleen",
                   "liver", "appendi"],
    "lower_body": ["knee", "ankle", "hamstring", "foot", "feet", "groin", "calf", "hip",
                   "toe", "quad", "thigh", "achilles", "leg", "shin", "heel", "glute",
                   "fibula", "tibia"],
}

def classify(injury):
    text = str(injury).lower()
    for region, keywords in REGIONS.items():
        if any(k in text for k in keywords):
            return region
    return "other"

inj["region"] = inj["report_primary_injury"].apply(classify)

# Check what didn't get classified (illness, not injury related, etc.), then drop it
print(inj.loc[inj["region"] == "other", "report_primary_injury"].value_counts())
inj = inj[inj["region"] != "other"]

# ---------- Injury episodes ----------
# A run of back-to-back weeks with the same injury = one episode.
# A gap in weeks starts a new episode.
key = ["gsis_id", "season", "report_primary_injury"]
inj = inj.sort_values(key + ["week"]).drop_duplicates(key + ["week"])

gap = inj.groupby(key)["week"].diff()
inj["new_episode"] = gap.isna() | gap.gt(1)
inj["episode"] = inj.groupby(key)["new_episode"].cumsum()

episodes = (
    inj.groupby(key + ["episode", "region"])
       .agg(team=("team", "first"),
            position=("position", "first"),
            first_week=("week", "min"),
            weeks_listed=("week", "nunique"))
       .reset_index()
)

# Rough severity based on how many consecutive weeks the player was listed
episodes["severity"] = pd.cut(
    episodes["weeks_listed"], bins=[0, 1, 3, 100], labels=["minor", "moderate", "major"]
)

print(episodes.groupby(["region", "severity"], observed=True).size().unstack())

# ---------- Join each injury episode to the game before it ----------
# An injury first listed in week N most likely happened in that team's previous game,
# so we match each episode to the team's most recent game before first_week.
reg = games[games["game_type"] == "REG"].copy()
reg["season"] = reg["season"].astype(int)
reg["week"] = reg["week"].astype(int)

cols = ["game_id", "season", "week", "stadium", "roof", "surface", "is_neutral"]
team_games = pd.concat([
    reg[cols].assign(team=reg["home_team"]),
    reg[cols].assign(team=reg["away_team"]),
]).rename(columns={"week": "game_week"})
team_games = team_games.sort_values("game_week")

# Check that team abbreviations line up between the two datasets (e.g. OAK/LV, SD/LAC)
unmatched = set(episodes["team"]) - set(team_games["team"])
print("Teams in injuries but not in schedule:", unmatched)

located = pd.merge_asof(
    episodes.sort_values("first_week"),
    team_games,
    left_on="first_week",
    right_on="game_week",
    by=["team", "season"],
    allow_exact_matches=False,
    direction="backward",
)
print("Episodes with no earlier game (e.g. week 1):", located["stadium"].isna().sum())
located = located.dropna(subset=["stadium"])

# ---------- Exposure: how many team-games were played at each stadium ----------
# Leave out each team's last game of the season, since no later report exists to show its injuries.
last_week = team_games.groupby(["team", "season"])["game_week"].transform("max")
exposure = team_games[team_games["game_week"] < last_week]
team_game_counts = exposure.groupby("stadium").size().rename("team_games")

# ---------- Injuries per stadium ----------
by_region = located.pivot_table(index="stadium", columns="region", values="gsis_id",
                                aggfunc="count", fill_value=0)
major = located[located["severity"] == "major"].groupby("stadium").size().rename("major")

summary = pd.concat([team_game_counts, by_region, major], axis=1).fillna(0)
summary["total"] = by_region.sum(axis=1)
summary = summary.fillna(0)

# Rates per 100 team-games so stadiums with more games aren't favored
rate_cols = list(by_region.columns) + ["major", "total"]
for c in rate_cols:
    summary[c + "_per100"] = (summary[c] / summary["team_games"] * 100).round(1)

# Main ranking: stadiums that host regular home games
home_stadiums = set(home_games["stadium"])
main = summary[summary.index.isin(home_stadiums) & (summary["team_games"] >= 40)]
rank_cols = ["team_games", "total"] + [c + "_per100" for c in rate_cols]
print(main.sort_values("total_per100", ascending=False)[rank_cols].to_string())

# Overseas and other neutral-only venues, kept separate because of small samples
neutral_only = summary[~summary.index.isin(home_stadiums)]
print(neutral_only.sort_values("team_games", ascending=False)[rank_cols].to_string())

# ---------- Charts for the website ----------
import os
import matplotlib
matplotlib.use("Agg")          # save to files, no window needed
import matplotlib.pyplot as plt

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
os.makedirs(out_dir, exist_ok=True)

ranked = main.sort_values("total_per100", ascending=False)
top10 = ranked.head(10).iloc[::-1]        # reversed so the highest bar is at the top
league_avg = main["total"].sum() / main["team_games"].sum() * 100

# Chart 1: top 10 stadiums by injuries per 100 team-games
fig, ax = plt.subplots(figsize=(9, 5.5))
bars = ax.barh(top10.index, top10["total_per100"], color="#2f5bea")
ax.axvline(league_avg, color="#444444", linestyle="--", linewidth=1)
ax.text(league_avg, len(top10) - 0.35, f" average: {league_avg:.0f}", va="bottom", fontsize=9, color="#444444")
ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
ax.set_xlabel("Injury episodes per 100 team-games")
ax.set_title("Top 10 NFL stadiums by injuries (2010-2025)", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "top_stadiums.png"), dpi=200)
plt.close(fig)

# Chart 2: the same 10 stadiums, split by body region
region_cols = ["lower_body_per100", "upper_body_per100", "head_neck_per100", "core_per100"]
labels = ["Lower body", "Upper body", "Head and neck", "Core"]
colors = ["#2f5bea", "#e08a1e", "#c23b3b", "#7a8599"]

fig, ax = plt.subplots(figsize=(9, 5.5))
left = pd.Series(0.0, index=top10.index)
for col, label, color in zip(region_cols, labels, colors):
    ax.barh(top10.index, top10[col], left=left, label=label, color=color)
    left += top10[col]
ax.set_xlabel("Injury episodes per 100 team-games")
ax.set_title("Where the injuries happen: top 10 stadiums by body region", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "top_stadiums_by_region.png"), dpi=200)
plt.close(fig)

print("Charts saved to", out_dir)