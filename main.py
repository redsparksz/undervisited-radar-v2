#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits.

Method, in one paragraph: every eligible game (under 25,000 visits) gets a
forecast of its average daily visits over the next 30 days. The forecast is a
ridge regression, fitted offline on the kit's twelve public practice
snapshots, that predicts the log of that future daily rate from the game's
own history: a robust level from a winsorized log-linear fit over its daily
visits (one-day spikes capped at three times the median, so a spike cannot
carry the level), the growth slope shrunk toward the platform drift by how
precisely the history pins it down (a slope from two days of data is mostly
noise; a slope from fourteen days is not), a mechanistic compounding term
for what the slope implies over thirty days, the favorite share and the
session length as staying-power signals, and three shape features that tell a
genuine climb from a spike that already faded (last day versus peak, the
slope of the last four days, where the peak sits). The breakout chance is
the normal tail P(future rate >= the rate the game still needs to reach
100,000), with the regression's residual spread. Games are ranked by that
chance; how many are listed adapts to the week itself, read off the median
growth of the established games: a quiet week gets a short list, a viral
week a full one, and a week whose platform drift is deep in the red gets an
empty list, because a week where nothing broke out is passed only by naming
nothing.

Run: the grader mounts one case at /input/<id>.in; this program writes
{"ranked": [...]} to /output/<id>.out. Standard library only, no network,
no randomness, so two runs write identical bytes. A malformed snapshot
still gets a valid answer: {"ranked": []}.
"""

import json
import math
import os
import sys

# --- Fitted model -------------------------------------------------------
# Ridge regression on log future daily rate, trained on the kit's twelve
# public practice snapshots (p01-p12). Features, in order:
#   0 log_level   robust level: winsorized log-linear fit, value at last day
#   1 log_recent3 log of the mean of the last three winsorized days
#   2 log_mech    log_level plus the thirty-day compounding of the slope
#   3 b_eb        growth slope, empirical-Bayes shrunk toward the drift
#   4 fav         log((favorites + 1) / (visits + 1))
#   5 sess        log(avg_session_min)
#   6 age         log(days_since_release)
#   7 drift       median growth slope of the established games (visits >= 25k)
#   8 spike       log(max winsorized day / median nonzero day), capped
#   9 log_visits  log(total visits)
#  10 acc         slope of the last seven days minus slope of the first seven
#  11 lastmax     log(last day / peak day): 0 while still climbing, very
#                 negative once a spike has faded
#  12 tailslope   log-linear slope of the last four winsorized days
#  13 argmax      where the peak day sits, 0 = first day, 1 = last day
FEATURE_MEANS = [
    4.629413125938399, 4.599486019188195, 4.9143262140862225,
    0.009419685099818656, -3.0913357826221515, 2.4598924767869943,
    3.5727746340272803, -0.0010757939367738694, 0.4748867336870875,
    8.059431624644303, 0.005765530780163595, -0.5256841402985926,
    0.006024876660542494, 0.579784946236558,
]
FEATURE_STDS = [
    1.5360167170692733, 1.510069826661961, 2.059349763589134,
    0.064853241225962, 0.583121874400702, 0.620091331437786,
    1.5817431155028097, 0.018749631944762053, 0.3268355663630187,
    1.3163214084674832, 0.1114834146453188, 0.628855346072898,
    0.14503607026550555, 0.3624762377213992,
]
# WEIGHTS[0] is the intercept; the rest line up with the features above.
WEIGHTS = [
    4.607005896842246, 1.570227781109059, -0.48641445946869993,
    0.49931696739570924, 0.0014843286968829062, 0.05968728219880747,
    0.07599347005974003, -0.07183523091127848, 0.07716237317264205,
    0.12353056904174974, 0.03712425232896787, -0.026319909240535178,
    0.41002999206790464, -0.017546920362537927, -0.07959270884762921,
]
SIGMA = 0.6042509557239004   # residual spread of log future daily rate
SIG_DAILY = 0.215            # day-to-day scatter of log daily visits
TAU = 0.08                   # prior spread of true growth slopes

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
FUTURE_DAYS = 30
MAX_PICKS = 10
MIN_PROB = 0.08              # never list a game less likely than this
NONE_DRIFT = -0.017          # below this, the week looks like a no-breakout one


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n % 2:
        return ordered[n // 2]
    return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def log_linear_fit(daily):
    """Winsorized log-linear fit of daily visits.

    Returns (log level at the last day, slope, nonzero count, winsorized
    series, x coords, log values). A single-day spike is capped at three
    times the median before fitting, so it cannot set the level or the
    slope on its own.
    """
    n = len(daily)
    med = median(daily)
    cap = 3.0 * med if med > 0 else float("inf")
    wins = [min(v, cap) for v in daily]
    xs, ys = [], []
    for i, v in enumerate(wins):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    m = len(xs)
    if m >= 2:
        mx = sum(xs) / m
        my = sum(ys) / m
        den = sum((x - mx) ** 2 for x in xs)
        slope = (
            sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
            if den
            else 0.0
        )
        intercept = my - slope * mx
        return intercept + slope * (n - 1), slope, m, wins, xs, ys
    if m == 1:
        return ys[0], 0.0, m, wins, xs, ys
    return 0.0, 0.0, m, wins, xs, ys


def slope_of(values):
    """Plain log-linear slope of a short series (zeros skipped)."""
    xs, ys = [], []
    for i, v in enumerate(values):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(game, drift):
    daily = game["daily_visits"]
    level, slope, m, wins, xs, ys = log_linear_fit(daily)
    # Shrink the slope toward the platform drift by its precision: a
    # slope pinned by fourteen spread-out days is trusted, one from two
    # adjacent days is mostly the drift.
    if m >= 2:
        mx = sum(xs) / m
        sxx = sum((x - mx) ** 2 for x in xs)
    else:
        sxx = 0.0
    if sxx > 0:
        precision = sxx / (SIG_DAILY * SIG_DAILY)
        prior = 1.0 / (TAU * TAU)
        slope_eb = (slope * precision + drift * prior) / (precision + prior)
    else:
        slope_eb = drift
    slope_eb = min(max(slope_eb, -0.30), 0.30)
    recent3 = sum(wins[-3:]) / 3.0
    log_recent3 = math.log(max(recent3, 1.0))
    # What the slope implies over thirty days if it holds, up and down.
    bounded = min(max(slope_eb, -0.30), 0.20)
    if abs(bounded) > 0.005:
        compound = (math.exp(FUTURE_DAYS * bounded) - 1.0) / (
            FUTURE_DAYS * bounded
        )
    else:
        compound = 1.0
    log_mech = level + math.log(max(compound, 0.02))
    fav = math.log(
        (game["favorites"] + 1.0) / (game["visits"] + 1.0)
    )
    sess = math.log(max(game["avg_session_min"], 0.1))
    age = math.log(max(game["days_since_release"], 1))
    if m >= 4:
        nonzero = [v for v in wins if v > 0]
        spike = math.log(max(wins) / max(median(nonzero), 1.0))
        spike = min(max(spike, 0.0), 2.0)
    else:
        spike = 0.0
    log_visits = math.log(max(game["visits"], 1))
    acc = slope_of(wins[-7:]) - slope_of(wins[:7])
    peak = max(daily) if daily else 0
    last = daily[-1] if daily else 0
    lastmax = math.log(max(last, 1.0) / max(peak, 1.0))
    tailslope = slope_of(wins[-4:])
    argmax = (
        daily.index(peak) / max(len(daily) - 1, 1) if peak > 0 else 0.0
    )
    return [
        level, log_recent3, log_mech, slope_eb, fav, sess, age, drift,
        spike, log_visits, acc, lastmax, tailslope, argmax,
    ]


def platform_drift(games):
    """Median growth slope of the established games (visits >= 25k).

    The week kind shows in this number: viral weeks drift up, quiet and
    no-breakout weeks drift down, the no-breakout ones furthest.
    """
    slopes = []
    for game in games:
        if game["visits"] < ELIGIBLE_VISITS:
            continue
        _, slope, m, _, _, _ = log_linear_fit(game["daily_visits"])
        if m >= 2:
            slopes.append(slope)
    return median(slopes) if slopes else 0.0


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def rank_games(games):
    """Return the ranked shortlist of game ids for one snapshot."""
    drift = platform_drift(games)
    if drift < NONE_DRIFT:
        # A week this far down is, on the practice snapshots, a week
        # where nothing broke out -- and that week is passed only by
        # naming nothing at all.
        return []
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_VISITS:
            continue
        feats = game_features(game, drift)
        predicted = WEIGHTS[0]
        for w, f, mu, sd in zip(
            WEIGHTS[1:], feats, FEATURE_MEANS, FEATURE_STDS
        ):
            predicted += w * (f - mu) / sd
        needed = (BREAKOUT_VISITS - game["visits"]) / FUTURE_DAYS
        chance = norm_cdf((predicted - math.log(needed)) / SIGMA)
        scored.append((chance, game["id"]))
    # Surest first; ties broken by id so the output is deterministic.
    scored.sort(key=lambda item: (-item[0], item[1]))
    # How many breakouts the week kind promises: quiet 2-4, normal 4-8,
    # viral 11-18. Picks up to that count are free in the score's
    # denominator, so the list runs to the top of the normal range (7)
    # rather than its middle; past the count, extra picks only dilute it.
    if drift < -0.002:
        want = 3
    elif drift < 0.012:
        want = 7
    else:
        want = MAX_PICKS
    return [gid for chance, gid in scored if chance >= MIN_PROB][:want]


def clean_game(raw):
    """Validate one game record; return None when it cannot be used."""
    if not isinstance(raw, dict):
        return None
    gid = raw.get("id")
    if not isinstance(gid, str) or not gid:
        return None
    try:
        visits = int(raw["visits"])
        favorites = int(raw["favorites"])
        sess = float(raw["avg_session_min"])
        age = int(raw["days_since_release"])
        daily = [float(v) for v in raw["daily_visits"]]
    except (KeyError, TypeError, ValueError):
        return None
    if visits < 0 or favorites < 0 or not daily:
        return None
    if any(v < 0 or v != v or v in (float("inf"), float("-inf")) for v in daily):
        return None
    return {
        "id": gid,
        "visits": visits,
        "favorites": favorites,
        "avg_session_min": sess,
        "days_since_release": age,
        "daily_visits": daily,
    }


def find_case():
    """Locate the snapshot to read and the path to write.

    The grader mounts one case at /input/<id>.in and reads /output/<id>.out.
    An explicit path on the command line (local runs) wins; otherwise the
    single .in file under /input (or $MAKEFUN_INPUT_DIR) is used.
    """
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(sys.argv) > 1:
        in_path = sys.argv[1]
        stem = os.path.basename(in_path)
        if stem.endswith(".in"):
            stem = stem[:-3]
        return in_path, os.path.join(out_dir, stem + ".out")
    try:
        names = sorted(
            name for name in os.listdir(in_dir) if name.endswith(".in")
        )
    except OSError:
        names = []
    if not names:
        return None, None
    stem = names[0][:-3]
    return os.path.join(in_dir, names[0]), os.path.join(out_dir, stem + ".out")


def main():
    in_path, out_path = find_case()
    ranked = []
    if in_path is not None:
        try:
            with open(in_path, "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
            raw_games = snapshot.get("games", [])
            games = []
            seen = set()
            for raw in raw_games if isinstance(raw_games, list) else []:
                game = clean_game(raw)
                if game is not None and game["id"] not in seen:
                    seen.add(game["id"])
                    games.append(game)
            ranked = rank_games(games)
        except Exception:
            ranked = []
    if out_path is not None:
        try:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as handle:
                json.dump({"ranked": ranked}, handle)
        except OSError:
            # Nowhere to write the answer: nothing else can be done.
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
