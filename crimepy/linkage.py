'''
Case linkage: which crimes were likely committed by the same offender.

Linkage works on pairs of crimes. For each pair, compare what is known of the
two: how far apart they are, how many days apart, how close their times of
day and days of the week are, whether categories match (premise type, entry
method, weapon), how much their sets of features overlap (items taken, MO
details; the Jaccard coefficient), and how different their numbers are
(suspect age or height). Solved crimes give pairs whose answer is known (the
same offender or not), and a model fit on them scores new pairs (logistic
regression, as is common in the linkage literature, or boosted trees).

That score answers both questions analysts ask:

 - rank_series: is this new or unsolved crime like a known offender's series?
   Rank the solved series (or known offenders) by how alike they are.
 - cluster_series: which of these unsolved crimes go together? Group crimes
   whose pairs score high (hierarchical clustering, average linkage).

Times can be a window (a burglary found at 8 am, last secure at 10 pm): give
end= and each pair compares the whole windows, averaging over points spread
across each one (as in aoristic analysis), rather than one guessed time.

The scores are leads for an analyst to read, not proof that two crimes share
an offender. Coordinates should be projected (feet or meters).

simulate_series makes a synthetic set of burglary series (offenders with homes,
habits, and a buffer around home) for demonstrations and tests.

References: Porter, M. D. (2016). A statistical approach to crime linkage. The
American Statistician, 70(2), 152-165 (the crimelinkage R package). Bennell, C.,
& Canter, D. V. (2002). Linking commercial burglaries by modus operandi.
Science & Justice, 42(3), 153-164. Tonkin, M., et al. (2011). Using offender
crime scene behavior to link stranger sexual assaults. Journal of
Investigative Psychology and Offender Profiling.
'''

import numpy as np
import pandas as pd

__all__ = [
    "pair_features",
    "label_pairs",
    "fit_linkage",
    "LinkageModel",
    "rank_series",
    "cluster_series",
    "simulate_series",
]

DAY = 86400.0


def _times(values):
    """Seconds since the epoch as floats (NaN when missing)."""
    t = pd.to_datetime(pd.Series(values).reset_index(drop=True), errors="coerce")
    out = (t - pd.Timestamp("1970-01-01")).dt.total_seconds()
    return out.to_numpy(dtype=float)


def _spread(start, end, k):
    """k points spread evenly over each crime's window, (n, k) seconds.
    A crime with no end (or an end before its start) is its start alone."""
    start = np.asarray(start, dtype=float)
    end = start.copy() if end is None else np.asarray(end, dtype=float)
    end = np.where(np.isnan(end) | (end < start), start, end)
    steps = (np.arange(k) + 0.5) / k
    return start[:, None] + (end - start)[:, None] * steps[None, :]


def _circular(a, b, period):
    d = np.abs(a - b) % period
    return np.minimum(d, period - d)


def _as_set(value, sep):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return frozenset()
    if isinstance(value, (set, frozenset, list, tuple)):
        return frozenset(str(item).strip().lower() for item in value if str(item).strip())
    return frozenset(item.strip().lower() for item in str(value).split(sep) if item.strip())


def _candidate_pairs(xy, t, max_distance, max_days):
    """Row pairs i < j, kept only within max_distance and max_days when given."""
    n = len(xy)
    if max_distance is not None:
        from sklearn.neighbors import KDTree

        tree = KDTree(xy)
        near = tree.query_radius(xy, r=max_distance)
        i = np.concatenate([np.full(len(row), k) for k, row in enumerate(near)]) if n else np.array([], int)
        j = np.concatenate(near) if n else np.array([], int)
        keep = i < j
        i, j = i[keep], j[keep]
    else:
        i, j = np.triu_indices(n, 1)
    if max_days is not None and len(i):
        keep = np.abs(t[i] - t[j]) <= max_days * DAY
        keep |= np.isnan(t[i]) | np.isnan(t[j])
        i, j = i[keep], j[keep]
    return i.astype(int), j.astype(int)


def pair_features(crimes, x, y, time, end=None, categorical=(), sets=(), numeric=(),
                  id=None, max_distance=None, max_days=None, sep=";", points=24):
    '''
    Compare each pair of crimes.

    crimes : DataFrame, one row a crime
    x, y : columns of projected coordinates
    time : column of the date and time (the window's start when end is given)
    end : optional column of the window's end
    categorical : columns compared as match (1) or not (0), such as premise or entry method
    sets : columns holding several values (a list, or text split on sep), such
        as items taken, compared by the Jaccard coefficient
    numeric : columns compared by their absolute difference, such as suspect age
    id : column naming each crime, copied to id_i and id_j
    max_distance, max_days : only pairs this close are made (for many crimes)
    points : points spread over each time window

    Returns a DataFrame with i and j (row positions in crimes, i < j), id_i and
    id_j if id is given, and the features: distance, days (the expected number
    of days between the two), hour (the expected difference in time of day, 0 to
    12), weekday (the expected difference in day of week, 0 to 3.5),
    same_<column> for each categorical, jaccard_<column> for each set, and
    diff_<column> for each numeric. A missing value makes a match 0.5 and a
    Jaccard 0.5 (neither alike nor not), and a difference the median difference.
    '''
    crimes = crimes.reset_index(drop=True)
    xy = crimes[[x, y]].to_numpy(dtype=float)
    start = _times(crimes[time])
    stop = _times(crimes[end]) if end is not None else None
    i, j = _candidate_pairs(xy, start, max_distance, max_days)
    out = pd.DataFrame({"i": i, "j": j})
    if id is not None:
        out["id_i"] = crimes[id].to_numpy()[i]
        out["id_j"] = crimes[id].to_numpy()[j]
    out["distance"] = np.hypot(*(xy[i] - xy[j]).T)
    spread = _spread(start, stop, points)
    days, hours, weekdays = (np.empty(len(i)) for _ in range(3))
    # A few thousand pairs at a time: each compares points x points times.
    step = max(1, 400_000 // (points * points))
    with np.errstate(invalid="ignore"):
        for at in range(0, len(i), step):
            a = spread[i[at:at + step]][:, :, None]
            b = spread[j[at:at + step]][:, None, :]
            days[at:at + step] = np.nanmean(np.abs(a - b), axis=(1, 2)) / DAY
            hours[at:at + step] = np.nanmean(_circular((a % DAY) / 3600.0, (b % DAY) / 3600.0, 24.0), axis=(1, 2))
            # The epoch began on a Thursday; the offset shifts days, not their differences.
            weekdays[at:at + step] = np.nanmean(_circular((a / DAY) % 7.0, (b / DAY) % 7.0, 7.0), axis=(1, 2))
    out["days"], out["hour"], out["weekday"] = days, hours, weekdays
    for column in categorical:
        values = crimes[column].astype("object").to_numpy()
        vi, vj = values[i], values[j]
        missing = pd.isna(vi) | pd.isna(vj)
        same = np.array([str(p).strip().lower() == str(q).strip().lower() for p, q in zip(vi, vj)], dtype=float)
        out["same_" + column] = np.where(missing, 0.5, same)
    for column in sets:
        values = [_as_set(value, sep) for value in crimes[column]]
        jac = []
        for p, q in zip(i, j):
            union = values[p] | values[q]
            jac.append(len(values[p] & values[q]) / len(union) if values[p] and values[q] else 0.5)
        out["jaccard_" + column] = np.array(jac, dtype=float)
    for column in numeric:
        values = pd.to_numeric(crimes[column], errors="coerce").to_numpy(dtype=float)
        diff = np.abs(values[i] - values[j])
        fill = np.nanmedian(diff) if np.isfinite(diff).any() else 0.0
        out["diff_" + column] = np.where(np.isnan(diff), fill, diff)
    for column in ("days", "hour", "weekday"):
        if out[column].isna().any():
            out[column] = out[column].fillna(out[column].median() if out[column].notna().any() else 0.0)
    return out


FEATURE_PREFIXES = ("same_", "jaccard_", "diff_")


def _features(pairs):
    base = [c for c in ("distance", "days", "hour", "weekday") if c in pairs]
    return base + [c for c in pairs.columns if c.startswith(FEATURE_PREFIXES)]


def label_pairs(pairs, crimes, series):
    '''
    Which pairs share an offender: 1 when both crimes have the same value of
    the series column (an offender or case series id), 0 when both have values
    that differ, and NaN when either is unknown (unsolved).
    '''
    values = crimes[series].reset_index(drop=True).to_numpy()
    vi, vj = values[pairs["i"].to_numpy()], values[pairs["j"].to_numpy()]
    known = ~(pd.isna(vi) | pd.isna(vj))
    out = np.full(len(pairs), np.nan)
    out[known] = (vi[known] == vj[known]).astype(float)
    return pd.Series(out, index=pairs.index, name="linked")


class LinkageModel:
    '''A fitted pair model: predict(pairs) gives each pair's probability of the
    same offender, and table() the logistic regression's coefficients.'''

    def __init__(self, model, features, kind):
        self.model = model
        self.features = list(features)
        self.kind = kind

    def predict(self, pairs):
        return self.model.predict_proba(pairs[self.features].to_numpy(dtype=float))[:, 1]

    def table(self):
        if self.kind != "logit":
            raise ValueError("Coefficients are for the logistic model.")
        scaler, logit = self.model.named_steps["scale"], self.model.named_steps["logit"]
        return pd.DataFrame(
            {
                "feature": self.features,
                # Per standard deviation of the feature, and that standard deviation.
                "coefficient": logit.coef_[0],
                "odds_ratio": np.exp(logit.coef_[0]),
                "sd": scaler.scale_,
            }
        ).sort_values("coefficient", key=np.abs, ascending=False, ignore_index=True)


def fit_linkage(pairs, linked, features=None, model="logit", weight_series=None):
    '''
    Fit a model of whether a pair shares an offender, on pairs whose answer is
    known (label_pairs on solved crimes; rows with NaN are left out).

    features : feature columns (default every one pair_features made)
    model : "logit" (logistic regression on standardized features) or "boost"
        (scikit-learn's histogram gradient boosting)
    weight_series : optional Series, for each pair the series id of a linked
        pair, so each series counts once however many pairs it has (as in
        crimelinkage); unlinked pairs get weight 1, and both classes are then
        balanced.
    '''
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    features = list(features) if features is not None else _features(pairs)
    linked = pd.Series(linked, index=pairs.index)
    keep = linked.notna().to_numpy()
    X = pairs.loc[keep, features].to_numpy(dtype=float)
    yv = linked[keep].to_numpy(dtype=int)
    if len(np.unique(yv)) < 2:
        raise ValueError("Fitting needs both linked and unlinked pairs of solved crimes.")
    weights = np.ones(len(yv))
    if weight_series is not None:
        series = pd.Series(weight_series, index=pairs.index)[keep].to_numpy()
        for value in pd.unique(series[yv == 1]):
            mask = (yv == 1) & (series == value)
            weights[mask] = 1.0 / mask.sum()
    for label in (0, 1):
        mask = yv == label
        weights[mask] *= len(yv) / (2.0 * weights[mask].sum())
    if model == "logit":
        fitted = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(max_iter=1000))])
        fitted.fit(X, yv, logit__sample_weight=weights)
    elif model == "boost":
        fitted = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        fitted.fit(X, yv, sample_weight=weights)
    else:
        raise ValueError("model is 'logit' or 'boost'")
    return LinkageModel(fitted, features, model)


def rank_series(crime, crimes, model, series, top=10, **compare):
    '''
    Rank the known series (solved crimes grouped by offender) for one crime:
    which offender's crimes is it most like?

    crime : one row (a Series, or a one-row DataFrame) with the same columns as crimes
    crimes : the solved crimes, with a series column naming each one's offender
    model : a fit_linkage result
    compare : the pair_features arguments (x, y, time, end, categorical, sets,
        numeric) used to fit the model

    Returns a DataFrame, a row a series, sorted by best (the highest probability
    of any of its crimes), with mean (over its crimes), crimes (how many), and
    nearest (the distance to its closest crime).
    '''
    one = crime.to_frame().T if isinstance(crime, pd.Series) else crime.iloc[:1]
    known = crimes[crimes[series].notna()]
    both = pd.concat([one, known], ignore_index=True)
    compare = {k: v for k, v in compare.items() if k not in ("max_distance", "max_days")}
    pairs = pair_features(both, **compare)
    pairs = pairs[pairs["i"] == 0].copy()
    pairs["probability"] = model.predict(pairs)
    pairs["series"] = both[series].to_numpy()[pairs["j"].to_numpy()]
    ranked = (
        pairs.groupby("series")
        .agg(best=("probability", "max"), mean=("probability", "mean"), crimes=("probability", "size"),
             nearest=("distance", "min"))
        .sort_values("best", ascending=False)
        .reset_index()
    )
    return ranked.head(top)


def cluster_series(n, pairs, probability, threshold=0.9, method="average"):
    '''
    Group crimes into likely series: hierarchical clustering where two crimes
    are as far apart as 1 minus their pair's probability (a pair not compared,
    such as one past max_distance, is 1 apart), cut where the groups' linkage
    falls below threshold.

    n : how many crimes (rows of the crimes given to pair_features)
    pairs : the pair_features result
    probability : each pair's probability (LinkageModel.predict)
    method : "average" (default), "single" (any one strong pair joins), or "complete"

    Returns an array of group numbers, one a crime, numbered from 1 by size
    (a crime alone is a group of 1).
    '''
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    if n < 2:
        return np.ones(n, dtype=int)
    dist = np.ones((n, n))
    np.fill_diagonal(dist, 0.0)
    p = np.clip(np.asarray(probability, dtype=float), 0, 1)
    dist[pairs["i"].to_numpy(), pairs["j"].to_numpy()] = 1 - p
    dist[pairs["j"].to_numpy(), pairs["i"].to_numpy()] = 1 - p
    tree = linkage(squareform(dist, checks=False), method=method)
    groups = fcluster(tree, t=1 - threshold, criterion="distance")
    order = pd.Series(groups).value_counts().index
    renumber = {old: new for new, old in enumerate(order, start=1)}
    return np.array([renumber[g] for g in groups], dtype=int)


ENTRIES = ["pry door", "window", "unlocked door", "garage", "rear slider", "kick door"]
PREMISES = ["single family", "apartment", "townhome", "business"]
ITEMS = ["jewelry", "cash", "laptop", "tv", "firearm", "tools", "games", "sneakers", "medication", "bike"]


def simulate_series(n_offenders=10, crimes_per=(4, 10), n_background=80, size=30000,
                    mean_trip=4000, buffer=600, solved=0.6, start="2026-01-01", days=180, seed=0):
    '''
    A synthetic set of residential burglaries by repeat offenders, for
    demonstrations and tests.

    Each offender lives at a home in a square area (size, in feet), commits a
    number of burglaries (crimes_per, low and high), each a trip from home
    whose length is gamma distributed around mean_trip and never inside the
    buffer around home, keeps habits (an entry method, a premise type, a time
    of day, weekdays or weekends, and favorite items), and is caught for a
    share of their crimes (solved). Background burglaries each have an
    offender of their own.

    Returns (crimes, offenders): crimes has crime_id, x, y, begin, end (the
    window the burglary happened in), entry, premise, items (text split on ";"),
    offender (the truth), and series (the offender for solved crimes, empty for
    unsolved); offenders has offender, home_x, home_y, and crimes.
    '''
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start)
    rows, people = [], []

    def trip():
        # Gamma lengths with a shape of 2 (rising, then decaying), redrawn inside the buffer.
        while True:
            length = rng.gamma(2.0, mean_trip / 2.0)
            if length > buffer:
                return length

    def burglary(offender, home, habits, series_member):
        if series_member:
            angle, length = rng.uniform(0, 2 * np.pi), trip()
            x, y = home[0] + length * np.cos(angle), home[1] + length * np.sin(angle)
        else:
            x, y = rng.uniform(0, size, 2)
        day = int(rng.integers(0, days))
        when = t0 + pd.Timedelta(days=day)
        if habits["weekend"] is not None:
            for _ in range(7):
                if (when.day_of_week >= 5) == habits["weekend"]:
                    break
                when += pd.Timedelta(days=1)
        hour = (habits["hour"] + rng.normal(0, 1.5)) % 24
        begin = when + pd.Timedelta(hours=float(hour))
        window = float(rng.choice([0.5, 1, 2, 4, 8]))
        stay = lambda choice, options: choice if rng.random() < 0.8 else rng.choice(options)  # noqa: E731
        items = {stay(item, ITEMS) for item in rng.choice(habits["items"], size=2, replace=False)}
        return {
            "x": x, "y": y,
            "begin": begin - pd.Timedelta(hours=window / 2),
            "end": begin + pd.Timedelta(hours=window / 2),
            "entry": stay(habits["entry"], ENTRIES),
            "premise": stay(habits["premise"], PREMISES),
            "items": ";".join(sorted(items)),
            "offender": offender,
        }

    for k in range(n_offenders):
        offender = f"O{k + 1:02d}"
        home = rng.uniform(size * 0.15, size * 0.85, 2)
        habits = {
            "entry": rng.choice(ENTRIES),
            "premise": rng.choice(PREMISES[:3]),
            "hour": float(rng.choice([2.0, 10.0, 13.0, 20.0])),
            "weekend": [None, True, False][int(rng.integers(0, 3))],
            "items": rng.choice(ITEMS, size=4, replace=False),
        }
        count = int(rng.integers(crimes_per[0], crimes_per[1] + 1))
        for _ in range(count):
            rows.append(burglary(offender, home, habits, True))
        people.append({"offender": offender, "home_x": home[0], "home_y": home[1], "crimes": count})
    for k in range(n_background):
        habits = {
            "entry": rng.choice(ENTRIES), "premise": rng.choice(PREMISES),
            "hour": float(rng.uniform(0, 24)), "weekend": None,
            "items": rng.choice(ITEMS, size=4, replace=False),
        }
        rows.append(burglary(f"B{k + 1:03d}", None, habits, False))
    crimes = pd.DataFrame(rows).sort_values("begin", ignore_index=True)
    crimes.insert(0, "crime_id", [f"C{k + 1:04d}" for k in range(len(crimes))])
    caught = rng.random(len(crimes)) < solved
    crimes["series"] = np.where(caught & crimes["offender"].str.startswith("O"), crimes["offender"], None)
    return crimes, pd.DataFrame(people)
