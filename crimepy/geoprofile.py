'''
Geographic profiling: where a serial offender most likely lives (or works, or
starts from), given where their crimes happened.

Offenders commit most crimes near places they know, and fewer the farther they
have to travel (distance decay), often with a small buffer right around home
where they avoid offending. A geographic profile scores every cell of a grid
over the area by how well a home base there explains the crimes, so detectives
can search (or prioritize suspects who live) in the highest ranked cells first.

Methods here, each scoring a cell as the sum of a decay function of its
distance to each crime:

 - "negexp": negative exponential, a * exp(-b * d), CrimeStat's default form
 - "truncated": rises linearly to a peak distance, then decays (CrimeStat)
 - "buffer": zero inside a buffer, flat to a plateau, then decays (as in Dragnet
   with a buffer, rgeoprofile's neg_exp_profile(buffer=TRUE))
 - "cgt": Rossmo's criminal geographic targeting, with Manhattan distance
 - "kde": an empirical journey-to-crime curve, estimated from solved cases
   (calibrate_distances), as CrimeStat's calibrated model

Distances are in the units of the coordinates, so use projected data (feet or
meters), not latitude and longitude. When a decay rate is not given it is set
from the crimes themselves (the mean distance between them), so the defaults
work in any unit.

Centrographic estimates (centrographic) are simpler and do about as well in
tests on solved cases: the mean center, the center of minimum distance, and
Canter's circle (the circle whose diameter joins the two crimes farthest apart;
an offender who lives inside it is a "marauder", outside a "commuter").

hit_score evaluates a profile against a known home: the share of the area that
would be searched before reaching it (smaller is better), and the error
distance from the top cell.

References: Rossmo, D. K. (2000). Geographic Profiling. CRC Press. Levine, N.
(2013). CrimeStat IV, Chapter 13 (journey to crime). Canter, D., & Larkin, P.
(1993). The environmental range of serial rapists. Journal of Environmental
Psychology, 13(1), 63-69. Spaulding, J. S., & Morris, K. B. rgeoprofile (R).
'''

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

__all__ = [
    "make_grid",
    "decay",
    "geo_profile",
    "calibrate_distances",
    "centrographic",
    "hit_score",
    "profile_map",
    "profile_plot",
]

METHODS = ("negexp", "truncated", "buffer", "cgt", "kde")


def _xy(data, x=None, y=None):
    """Coordinates as an (n, 2) array from a GeoDataFrame (points), a
    DataFrame with x and y columns, or an array."""
    if hasattr(data, "geometry") and x is None:
        return np.column_stack([data.geometry.x.to_numpy(), data.geometry.y.to_numpy()]).astype(float)
    if isinstance(data, pd.DataFrame):
        if x is None or y is None:
            raise ValueError("Give the x and y column names, or pass a GeoDataFrame of points.")
        return data[[x, y]].to_numpy(dtype=float)
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("Coordinates must be an (n, 2) array of x, y.")
    return arr


def _distances(a, b, metric="euclidean"):
    """Distances from each point of a (n, 2) to each of b (m, 2), as (n, m)."""
    dx = np.abs(a[:, None, 0] - b[None, :, 0])
    dy = np.abs(a[:, None, 1] - b[None, :, 1])
    if metric == "manhattan":
        return dx + dy
    if metric == "euclidean":
        return np.sqrt(dx ** 2 + dy ** 2)
    raise ValueError("metric is 'euclidean' or 'manhattan'")


def _mean_nn(xy, metric="euclidean"):
    """Mean distance from each crime to its nearest other crime."""
    if len(xy) < 2:
        return 0.0
    d = _distances(xy, xy, metric)
    np.fill_diagonal(d, np.inf)
    return float(d.min(axis=1).mean())


def _mean_pair(xy):
    """Mean distance between pairs of crimes, the default decay scale."""
    if len(xy) < 2:
        return 1.0
    d = _distances(xy, xy)
    return float(d[np.triu_indices(len(xy), 1)].mean())


def make_grid(points, cell=None, n=100, pad=0.25, x=None, y=None):
    '''
    A grid of cell centers over the crimes' bounding box.

    points : GeoDataFrame of points, DataFrame (with x and y), or (n, 2) array
    cell : float, optional
        Size of a cell in the coordinates' units. Default: the box's longer side over n.
    n : int, default 100
        Cells along the longer side when cell is not given.
    pad : float, default 0.25
        How far past the crimes the grid reaches, as a share of the box's size
        (offenders often live outside the area their crimes cover).

    Returns a DataFrame with columns x and y (cell centers) and the cell size
    in its attrs["cell"].
    '''
    xy = _xy(points, x, y)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    lo, hi = lo - span * pad, hi + span * pad
    if cell is None:
        cell = float(max(hi - lo)) / n
    xs = np.arange(lo[0] + cell / 2, hi[0], cell)
    ys = np.arange(lo[1] + cell / 2, hi[1], cell)
    gx, gy = np.meshgrid(xs, ys)
    grid = pd.DataFrame({"x": gx.ravel(), "y": gy.ravel()})
    grid.attrs["cell"] = cell
    return grid


def decay(d, method="negexp", a=1.0, b=None, buffer=None, plateau=None, peak=None,
          f=1.2, g=1.2, kde=None, scale=None):
    '''
    The journey-to-crime decay function: how likely an offender is to travel a
    distance d, up to a constant.

    d : array of distances
    method : "negexp", "truncated", "buffer", "cgt", or "kde"
    a, b : a * exp(-b * d) for "negexp" (and the tail of "truncated" and
        "buffer"). b defaults to 1 / scale.
    scale : the typical distance, by default the mean distance between the crimes
        (geo_profile sets it).
    buffer : the buffer radius for "buffer" and "cgt" (default half the mean
        nearest-neighbor distance between crimes, set by geo_profile).
    plateau : where the "buffer" curve starts to decay (default the mean
        nearest-neighbor distance).
    peak : the distance of the peak for "truncated" (default buffer).
    f, g : Rossmo's exponents for "cgt" (1.2 each in Rossmo, 1995).
    kde : the fitted density for "kde" (calibrate_distances).
    '''
    d = np.asarray(d, dtype=float)
    scale = scale or 1.0
    if b is None:
        b = 1.0 / scale
    if method == "negexp":
        return a * np.exp(-b * d)
    if method == "truncated":
        peak = peak if peak is not None else (buffer if buffer is not None else scale / 4)
        peak = max(peak, 1e-9)
        top = a * np.exp(-b * peak)
        return np.where(d <= peak, top * d / peak, a * np.exp(-b * d))
    if method == "buffer":
        buffer = buffer if buffer is not None else scale / 8
        plateau = plateau if plateau is not None else 2 * buffer
        out = a * np.exp(-b * (d - plateau))
        out = np.where(d < plateau, a, out)
        return np.where(d < buffer, 0.0, out)
    if method == "cgt":
        buffer = buffer if buffer is not None else scale / 8
        buffer = max(buffer, 1e-9)
        dd = np.maximum(d, 1e-9)
        outside = 1.0 / dd ** f
        # Rossmo's buffer term rises toward the buffer's edge. 2B - d stays at least B
        # for d inside the buffer, so it never divides by zero.
        inside = buffer ** (g - f) / (2 * buffer - np.minimum(dd, buffer)) ** g
        return np.where(dd > buffer, outside, inside)
    if method == "kde":
        if kde is None:
            raise ValueError("method 'kde' needs kde=calibrate_distances(...)")
        return kde(d)
    raise ValueError("method is one of " + ", ".join(METHODS))


def calibrate_distances(homes, crimes, home_id, crime_id, x="x", y="y"):
    '''
    The journey-to-crime curve of solved cases: the distance from each
    offender's home to each of their crimes, smoothed with a kernel density.
    Pass the result as kde= to geo_profile(method="kde").

    homes : DataFrame of offenders' homes, with x, y, and home_id
    crimes : DataFrame of solved crimes, with x, y, and crime_id naming the
        offender (the same values as home_id)

    Returns a function of distance. The density is mirrored at zero, so it does
    not leak below it, and its distances are in its .distances attribute.
    '''
    joined = crimes[[crime_id, x, y]].merge(
        homes[[home_id, x, y]], left_on=crime_id, right_on=home_id, suffixes=("", "_home")
    )
    if len(joined) < 5:
        raise ValueError("Calibration needs at least 5 solved crimes with a known home.")
    dist = np.hypot(joined[x] - joined[x + "_home"], joined[y] - joined[y + "_home"]).to_numpy()
    mirrored = gaussian_kde(np.concatenate([dist, -dist]))

    def density(d):
        d = np.abs(np.asarray(d, dtype=float))
        return 2 * mirrored(d.ravel()).reshape(d.shape)

    density.distances = dist
    return density


def geo_profile(crimes, grid=None, method="negexp", x=None, y=None, cell=None, n=100,
                pad=0.25, **params):
    '''
    A geographic profile: each grid cell scored by how well a home base there
    explains the crimes, the higher the more likely.

    crimes : GeoDataFrame of points, a DataFrame (give x and y), or an (n, 2) array,
        in projected coordinates
    grid : DataFrame of cell centers (make_grid), made over the crimes when None
    method : "negexp", "truncated", "buffer", "cgt" (Manhattan distance), or "kde"
    params : passed to decay (a, b, buffer, plateau, peak, f, g, kde). Unset
        distances come from the crimes: the scale is the mean distance between
        them, and the buffer half the mean distance to the nearest other crime.

    Returns the grid with columns score (the profile, summing to 1 over the
    grid) and search (the share of cells that score higher: 0 at the top cell,
    and just under 1 at the bottom), sorted from the most likely cell. Its
    attrs hold the method and the parameters used.
    '''
    xy = _xy(crimes, x, y)
    if len(xy) == 0:
        raise ValueError("No crimes to profile.")
    if grid is None:
        grid = make_grid(xy, cell=cell, n=n, pad=pad)
    out = grid.copy()
    gxy = out[["x", "y"]].to_numpy(dtype=float)
    metric = "manhattan" if method == "cgt" else "euclidean"
    params = dict(params)
    params.setdefault("scale", _mean_pair(xy))
    if method in ("buffer", "cgt", "truncated") and params.get("buffer") is None:
        params["buffer"] = _mean_nn(xy, metric) / 2 or params["scale"] / 8
    d = _distances(gxy, xy, metric)
    score = decay(d, method=method, **params).sum(axis=1)
    score = np.clip(score, 0, None)
    total = score.sum()
    out["score"] = score / total if total > 0 else score
    out = out.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    out["search"] = np.arange(len(out)) / len(out)
    out.attrs.update({"method": method, **{k: v for k, v in params.items() if k != "kde"}})
    if "cell" in grid.attrs:
        out.attrs["cell"] = grid.attrs["cell"]
    return out


def _median_center(xy, iterations=200, tol=1e-7):
    """The center of minimum distance (Weiszfeld's algorithm)."""
    center = xy.mean(axis=0)
    for _ in range(iterations):
        d = np.hypot(*(xy - center).T)
        if np.any(d < 1e-12):
            return xy[np.argmin(d)].astype(float)
        w = 1 / d
        new = (xy * w[:, None]).sum(axis=0) / w.sum()
        if np.hypot(*(new - center)) < tol:
            return new
        center = new
    return center


def centrographic(crimes, x=None, y=None):
    '''
    Simple estimates of an offender's home from their crimes.

    Returns a dict:
      mean_center : (x, y), the average of the crimes
      median_center : (x, y), the center of minimum distance to the crimes
      standard_distance : the root mean square distance from the mean center
      circle_center, circle_radius : Canter's circle, whose diameter joins the
        two crimes farthest apart
    '''
    xy = _xy(crimes, x, y)
    mean = xy.mean(axis=0)
    d = _distances(xy, xy)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    return {
        "mean_center": tuple(mean),
        "median_center": tuple(_median_center(xy)),
        "standard_distance": float(np.sqrt(((xy - mean) ** 2).sum(axis=1).mean())),
        "circle_center": tuple((xy[i] + xy[j]) / 2),
        "circle_radius": float(d[i, j] / 2),
    }


def hit_score(profile, home):
    '''
    How well a profile found a known home: the share of the area searched
    before reaching the home's cell (the hit score percentage: 0.05 means the
    home was in the top 5% of the area), and the error distance from the top
    cell to the home.

    profile : a geo_profile result
    home : (x, y) of the offender's home
    '''
    hx, hy = home
    d = np.hypot(profile["x"].to_numpy() - hx, profile["y"].to_numpy() - hy)
    at = int(np.argmin(d))
    top = profile.iloc[0]
    return {
        "search": float(profile["search"].iloc[at]),
        "error_distance": float(np.hypot(top["x"] - hx, top["y"] - hy)),
    }


def _pct(share):
    """'5%' or '3.8%' for a share of the area."""
    percent = 100 * float(share)
    if abs(percent - round(percent)) < 1e-6:
        return f"{percent:.0f}%"
    return f"{percent:.1f}%"


def _band_edges(top, bands):
    """
    Cumulative search cutoffs, smallest first.

    An integer splits `top` into that many equal bands. A sequence is the
    cutoffs themselves, and its last value is the outer edge of the map.
    """
    if isinstance(bands, bool):
        raise TypeError("bands should be an integer or cutoffs such as (0.05, 0.1, 0.2)")
    if isinstance(bands, (int, np.integer)):
        n = int(bands)
        if n < 1:
            raise ValueError("bands must be at least 1")
        if not 0 < float(top) <= 1:
            raise ValueError("top must be between 0 and 1")
        return tuple(float(top) * (i + 1) / n for i in range(n))
    edges = tuple(float(b) for b in bands)
    if len(edges) == 0:
        raise ValueError("bands needs at least one cutoff")
    if any(b <= 0 or b > 1 for b in edges):
        raise ValueError("band cutoffs must be between 0 and 1")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("band cutoffs must increase, such as (0.05, 0.1, 0.2)")
    return edges


def _band_label(start, end):
    if start <= 0:
        return f"First {_pct(end)}"
    return f"{_pct(start)} to {_pct(end)}"


def profile_map(profile, crimes=None, crs=None, top=0.2, bands=4, home=None, x=None, y=None,
                zoom=13, tiles="light"):
    '''
    An interactive folium map of a profile: the most likely cells shaded in
    cumulative search bands, over Esri's basemap, with the crimes and, if
    given, a known home.

    The profile is already ranked (`search` is 0 at the most likely cell).
    Each band is the next slice of that ranking. The first band is the area
    you would search first, drawn darkest.

    profile : a geo_profile result
    crimes : the crimes it was made from (GeoDataFrame, or DataFrame with x, y)
    crs : the coordinates' CRS, such as "EPSG:2276" (taken from crimes when it
        is a GeoDataFrame)
    top : share of the area to shade when `bands` is an integer
    bands : int or sequence of float, default 4
        Cumulative rank bands. An integer splits `top` into that many equal
        bands (4 and top=0.2 is the first 5% of the area, then out to 10%,
        15%, and 20%). A sequence gives the cutoffs, such as (0.05, 0.1, 0.2),
        and the last cutoff is how much of the area is drawn.
    home : (x, y) of a known home, in the same CRS
    tiles : "street", "light", or "dark" (Esri's World Street Map, or its light
        or dark gray canvas)
    '''
    import folium
    import geopandas as gpd
    from branca.element import MacroElement, Template
    from shapely.geometry import box

    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    from crimepy.geo import ESRI_ATTR, ESRI_TILES

    if crs is None and crimes is not None and hasattr(crimes, "crs"):
        crs = crimes.crs
    if crs is None:
        raise ValueError("Give crs=, the coordinates' projection (such as 'EPSG:2276').")
    edges = _band_edges(top, bands)
    cell = profile.attrs.get("cell")
    if cell is None:
        xs = np.unique(profile["x"])
        cell = float(np.min(np.diff(xs))) if len(xs) > 1 else 1.0
    shown = profile[profile["search"] < edges[-1]].copy()
    if shown.empty:
        raise ValueError("No cells fall inside the search bands.")
    # searchsorted puts search < edges[0] in band 0 (searched first).
    band_id = np.searchsorted(edges, shown["search"].to_numpy(), side="right")
    # Yellow through dark red, reversed so the first band is the darkest.
    ramp = colormaps["YlOrRd"].resampled(len(edges))
    palette = [to_hex(ramp(i)) for i in range(len(edges))][::-1]
    starts = (0.0,) + edges[:-1]
    labels = [_band_label(a, b) for a, b in zip(starts, edges)]
    shown["band"] = [labels[i] for i in band_id]
    shown["fill"] = [palette[i] for i in band_id]
    shown["search"] = shown["search"].round(3)
    half = cell / 2
    cells = gpd.GeoDataFrame(
        shown[["score", "search", "band", "fill"]],
        geometry=[box(px - half, py - half, px + half, py + half) for px, py in zip(shown["x"], shown["y"])],
        crs=crs,
    ).to_crs("EPSG:4326")
    union = cells.geometry.union_all() if hasattr(cells.geometry, "union_all") else cells.unary_union
    center = union.centroid
    m = folium.Map(location=[center.y, center.x], zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer(ESRI_TILES[tiles], attr=ESRI_ATTR, name="Esri basemap").add_to(m)
    folium.GeoJson(
        cells,
        name=f"Top {_pct(edges[-1])} by search rank",
        style_function=lambda feature: {
            "fillColor": feature["properties"]["fill"],
            "color": feature["properties"]["fill"],
            "fillOpacity": 0.8,
            "weight": 0,
        },
        tooltip=folium.GeoJsonTooltip(
            ["band", "search"], aliases=["Search band", "Share of the area"],
        ),
    ).add_to(m)
    _add_band_legend(m, list(zip(labels, palette)), MacroElement, Template)
    if crimes is not None:
        cxy = _xy(crimes, x, y)
        points = gpd.GeoSeries(gpd.points_from_xy(cxy[:, 0], cxy[:, 1]), crs=crs).to_crs("EPSG:4326")
        for p in points:
            folium.CircleMarker([p.y, p.x], radius=5, color="#08306b", fill=True, fill_opacity=0.9,
                                tooltip="Crime").add_to(m)
    if home is not None:
        hp = gpd.GeoSeries(gpd.points_from_xy([home[0]], [home[1]]), crs=crs).to_crs("EPSG:4326").iloc[0]
        folium.Marker([hp.y, hp.x], tooltip="Known home", icon=folium.Icon(color="green", icon="home")).add_to(m)
    folium.LayerControl().add_to(m)
    return m


def _add_band_legend(m, rows, macro_element, template):
    """A corner key: darkest is the area searched first."""
    items = "".join(
        f'<div><span style="background:{color}"></span>{label}</div>'
        for label, color in rows
    )
    legend = macro_element()
    legend._template = template(
        """
        {% macro html(this, kwargs) %}
        <style>
        .gp-bands {background:#fff; padding:6px 8px; font:12px/1.45 sans-serif;
                   border:1px solid #bbb; }
        .gp-bands span {display:inline-block; width:12px; height:12px; margin-right:6px;
                        vertical-align:middle; border:1px solid #666; }
        </style>
        {% endmacro %}
        {% macro script(this, kwargs) %}
        var legend = L.control({position: 'bottomleft'});
        legend.onAdd = function (map) {
            var div = L.DomUtil.create('div', 'gp-bands');
            div.innerHTML = '<div style="margin-bottom:2px">Searched first</div>ITEMS';
            return div;
        };
        legend.addTo({{this._parent.get_name()}});
        {% endmacro %}
        """.replace("ITEMS", items)
    )
    m.add_child(legend)


def profile_plot(profile, crimes=None, home=None, x=None, y=None, ax=None,
                 cmap="YlOrRd", circle=None):
    '''
    A static map of a geographic profile.

    profile : a geo_profile result
    crimes : the crimes, drawn as points (GeoDataFrame, DataFrame, or array)
    home : (x, y) of a known home
    circle : (center_x, center_y, radius), such as Canter's circle, drawn as an outline
    ax : matplotlib axes. A new figure is made when None.
    cmap : color scale for the cell scores

    Returns the axes. Every cell is drawn, so the whole surface is visible,
    not only the top of the ranked list. Coordinates stay in the profile's
    units (no basemap). For a static map on a street basemap, draw the cells
    with geopandas and pass the axes to crimepy.geo.esri_basemap.
    '''
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 6.2))
    xs = np.sort(profile["x"].unique())
    ys = np.sort(profile["y"].unique())
    cell = profile.attrs.get("cell")
    if cell is None:
        cell = float(np.min(np.diff(xs))) if len(xs) > 1 else 1.0
    grid = np.full((len(ys), len(xs)), np.nan)
    xi = np.searchsorted(xs, profile["x"].to_numpy())
    yi = np.searchsorted(ys, profile["y"].to_numpy())
    grid[yi, xi] = profile["score"].to_numpy()
    extent = [xs[0] - cell / 2, xs[-1] + cell / 2, ys[0] - cell / 2, ys[-1] + cell / 2]
    image = ax.imshow(grid, origin="lower", extent=extent, cmap=cmap,
                      aspect="equal", interpolation="nearest")
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Score (share of the profile)")
    if crimes is not None:
        cxy = _xy(crimes, x, y)
        ax.scatter(cxy[:, 0], cxy[:, 1], s=28, c="#08306b", zorder=3, label="Crime")
    if circle is not None:
        cx, cy, radius = circle
        ax.add_patch(Circle((cx, cy), radius, fill=False, ec="#252525", lw=1.0, ls="--",
                            label="Canter's circle"))
    if home is not None:
        ax.scatter([home[0]], [home[1]], marker="*", s=180, c="#238b45",
                   edgecolors="white", linewidths=0.6, zorder=4, label="Home")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    handles, _labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", framealpha=0.9)
    return ax
