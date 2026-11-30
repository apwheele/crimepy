"""Interactive network graphs for notebooks, drawn with Cytoscape.js.

    from crimepy.network import network_graph

    network_graph(G)                                     # a networkx graph
    network_graph(edges=edges, nodes=nodes,              # or tables of links and nodes
                  source="Source", target="Target", node_id="Id",
                  color="Gang", size="Arrests", label="Name")

End a notebook cell with the graph to show it. The page draws the graph with
Cytoscape.js: drag nodes, scroll to zoom, click a node for its details and links,
find a node by name, and change the layout. `graph.save("graph.html")` writes the
page as a file; it loads Cytoscape.js from the internet (jsDelivr) when opened.

`color`, `size`, `shape`, and `label` each take one node attribute (a column of
the nodes table) or a dict or pandas Series from node to value, such as
`nx.betweenness_centrality(G)`; `size` also takes "degree". `edge_color`,
`edge_width`, and `edge_label` take a link attribute. Links repeated between the
same two nodes are drawn as one line, thicker for more.

It needs only the standard library (networkx, when installed, places the nodes).
The code is the same as the Vulcan Veil desktop app's vv_network.py, which the
app stages beside each Python run and shows in its notebook and chat; the app
serves its own pinned copy of Cytoscape.js in place of the internet one.
"""

from __future__ import annotations

import html as _html
import json
import math
import numbers
import warnings

__all__ = ["NetworkGraph", "network_graph"]

# The page loads this file by its address. The app serves its own pinned copy in its place
# (scripts/vendor-folium.mjs in the Vulcan Veil repository), so a graph needs no internet there.
CYTOSCAPE_URL = "https://cdn.jsdelivr.net/npm/cytoscape@3.35.0/dist/cytoscape.min.js"

MAX_NODES = 5000
MAX_LINKS = 20000

# Tableau 10 without its grey, which marks "Other".
PALETTE = (
    "#4e79a7",
    "#f28e2b",
    "#e15759",
    "#76b7b2",
    "#59a14f",
    "#edc948",
    "#b07aa1",
    "#ff9da7",
    "#9c755f",
)
OTHER_COLOR = "#bab0ac"
BLANK_COLOR = "#e0e0e0"
NODE_COLOR = "#4e79a7"
LINK_COLOR = "#9a9a9a"
# Low to high, for a color by numbers (ColorBrewer's Blues).
SEQUENTIAL = ("#deebf7", "#9ecae1", "#4292c6", "#2171b5", "#08306b")
SHAPES = (
    "ellipse",
    "rectangle",
    "triangle",
    "diamond",
    "hexagon",
    "star",
    "vee",
    "pentagon",
    "round-rectangle",
)
NODE_SIZES = (14.0, 54.0)
NODE_SIZE = 24.0
LINK_WIDTHS = (1.0, 8.0)
LINK_WIDTH = 1.5
LAYOUTS = ("spring", "force", "circle", "concentric", "tree", "grid")

_SOURCE_NAMES = ("source", "from", "src", "sender", "caller", "node1", "start")
_TARGET_NAMES = ("target", "to", "dst", "receiver", "callee", "node2", "end")
_ID_NAMES = ("id", "node", "node_id", "name", "key")


class NetworkGraph:
    """An interactive network graph: shown when it ends a notebook cell or a chat's Python block."""

    def __init__(self, page: str, *, nodes: int, links: int, height: int) -> None:
        self._page = page
        self.nodes = nodes
        self.links = links
        self.height = height

    def to_html(self) -> str:
        """The graph's page, a whole HTML document."""
        return self._page

    def save(self, path) -> str:
        """Write the page as an HTML file (it loads Cytoscape.js from the internet when opened)."""
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self._page)
        return str(path)

    def _repr_html_(self) -> str:
        # Jupyter shows the page in a frame of its own, as folium shows a map.
        page = _html.escape(self._page, quote=True)
        return (
            f'<iframe srcdoc="{page}" sandbox="allow-scripts" title="Network graph" '
            f'style="width:100%;height:{self.height}px;border:1px solid #ddd"></iframe>'
        )

    def __repr__(self) -> str:
        return f"<Network graph: {self.nodes} nodes, {self.links} links>"


def network_graph(
    graph=None,
    *,
    nodes=None,
    edges=None,
    source: str | None = None,
    target: str | None = None,
    node_id: str | None = None,
    label=None,
    color=None,
    size=None,
    shape=None,
    edge_color=None,
    edge_width=None,
    edge_label=None,
    directed: bool | None = None,
    layout="spring",
    title: str | None = None,
    height: int = 600,
    seed: int = 1,
) -> NetworkGraph:
    """An interactive graph of `graph` (a networkx graph, or a table or list of links) or of
    `edges` and `nodes` tables (pandas DataFrames, or lists of dicts or tuples).

    source, target: the edges' columns for the two ends of each link (guessed when not given:
        source/target, from/to, ... or else the first two columns).
    node_id: the nodes' column that names each node (guessed: id, node, name, ... or the first).
    label: what each node shows: a column, or a list of columns joined (default: its "label"
        attribute, else its id). Every column shows in the panel a click on a node opens.
    color, shape: nodes colored or shaped by a category (or colored low to high by a number).
    size: nodes sized by a number, or "degree" (how many links each has).
    edge_color, edge_width, edge_label: links colored by a category, thicker for a bigger
        number, or labelled.
    directed: draw arrows (default: whether the networkx graph is directed).
    layout: "spring" (placed by networkx, the default), "force", "circle", "concentric", "tree",
        or "grid", or a dict of node to (x, y) such as nx.spring_layout's.
    title: shown above the graph. height: the frame's height in Jupyter, in pixels.
    """
    if graph is not None and _is_networkx(graph):
        if nodes is not None or edges is not None:
            raise ValueError("Give a networkx graph or nodes and edges tables, not both.")
        node_rows, link_rows = _from_networkx(graph)
        if directed is None:
            directed = bool(graph.is_directed())
    else:
        if graph is not None:
            if edges is not None:
                raise ValueError("Give the links once: as the first argument or as edges=.")
            edges = graph
        node_rows, link_rows = _from_tables(nodes, edges, source, target, node_id)
    directed = bool(directed)
    if len(node_rows) > MAX_NODES or len(link_rows) > MAX_LINKS:
        raise ValueError(
            f"This graph has {len(node_rows)} nodes and {len(link_rows)} links; the page draws "
            f"up to {MAX_NODES} nodes and {MAX_LINKS} links. Show a part of it, such as one "
            "component (nx.connected_components), the people within two links of someone "
            "(nx.ego_graph), or the nodes with the most links."
        )
    links = _merged_links(link_rows, directed)
    keys = list(node_rows)
    index = {key: number for number, key in enumerate(keys)}
    degree = {key: 0 for key in keys}
    for link in links:
        degree[link["source"]] += link["count"]
        degree[link["target"]] += link["count"]

    legend: list[dict] = []
    node_attrs = {key: node_rows[key] for key in keys}
    labels = _labels(label, node_attrs, keys)
    colors = _node_colors(color, node_attrs, keys, legend)
    sizes = _node_sizes(size, node_attrs, keys, degree, legend)
    shapes = _node_shapes(shape, node_attrs, keys, legend)
    link_colors = _link_colors(edge_color, links, legend)
    widths = _link_widths(edge_width, links, legend)
    link_labels = _link_labels(edge_label, links)

    initial = layout if isinstance(layout, str) else "spring"
    if initial not in LAYOUTS:
        raise ValueError(
            f"layout must be one of {', '.join(LAYOUTS)}, or a dict of node to (x, y)."
        )
    positions = _positions(layout, keys, links, seed)

    node_elements = []
    for number, key in enumerate(keys):
        x, y = positions[key]
        data = {
            "id": f"n{number}",
            "key": key,
            "label": labels[key],
            "color": colors[key],
            "size": round(sizes[key], 1),
            "shape": shapes[key],
            "links": degree[key],
            "attrs": _shown_attrs(node_attrs[key]),
        }
        node_elements.append({"data": data, "position": {"x": round(x, 1), "y": round(y, 1)}})
    link_elements = []
    for number, link in enumerate(links):
        data = {
            "id": f"e{number}",
            "source": f"n{index[link['source']]}",
            "target": f"n{index[link['target']]}",
            "color": link_colors[number],
            "width": round(widths[number], 1),
            "count": link["count"],
            "attrs": _shown_attrs(link["attrs"]),
        }
        if link_labels[number]:
            data["label"] = link_labels[number]
        link_elements.append({"data": data})

    payload = {
        "title": "" if title is None else str(title),
        "directed": directed,
        "layout": initial,
        "nodes": node_elements,
        "edges": link_elements,
        "legend": legend,
    }
    page = _page(payload)
    return NetworkGraph(
        page, nodes=len(node_elements), links=len(link_elements), height=int(height)
    )


# -- reading the input -------------------------------------------------------------------------


def _is_networkx(value) -> bool:
    return (
        callable(getattr(value, "is_directed", None))
        and hasattr(value, "nodes")
        and hasattr(value, "edges")
    )


def _is_table(value) -> bool:
    return hasattr(value, "columns") and callable(getattr(value, "to_dict", None))


def _missing(value) -> bool:
    """None, NaN, and pandas' NA and NaT: a blank cell."""
    if value is None or type(value).__name__ in ("NAType", "NaTType"):
        return True
    if isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral):
        try:
            return math.isnan(float(value))
        except (TypeError, ValueError):
            return False
    return False


def _key(value) -> str:
    """One name per node, so 7, 7.0, and "7" in different tables are the same node."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isfinite(number) and number.is_integer():
            return str(int(number))
        return repr(number)
    return str(value).strip()


def _records(table) -> tuple[list[str], list[dict]]:
    if _is_table(table):
        columns = [str(column) for column in table.columns]
        rows = [
            {str(name): value for name, value in row.items()} for row in table.to_dict("records")
        ]
        return columns, rows
    rows = list(table)
    columns: list[str] = []
    for row in rows:
        if isinstance(row, dict):
            for name in row:
                if str(name) not in columns:
                    columns.append(str(name))
    return columns, rows


def _column(
    columns: list[str], given: str | None, guesses: tuple[str, ...], fallback: int, what: str
) -> str:
    if given is not None:
        if given in columns:
            return given
        folded = [column for column in columns if column.lower() == str(given).lower()]
        if folded:
            return folded[0]
        raise ValueError(
            f"{what}={given!r} is not a column. The columns are: {', '.join(columns)}."
        )
    for guess in guesses:
        for column in columns:
            if column.strip().lower() == guess:
                return column
    if len(columns) <= fallback:
        raise ValueError(
            f"Name the {what} column ({what}=...). The columns are: {', '.join(columns) or 'none'}."
        )
    return columns[fallback]


def _from_tables(nodes, edges, source, target, node_id):
    node_rows: dict[str, dict] = {}
    if nodes is not None:
        columns, rows = _records(nodes)
        id_column = _column(columns, node_id, _ID_NAMES, 0, "node_id") if columns else None
        for row in rows:
            if isinstance(row, dict):
                value = row.get(id_column)
                if _missing(value):
                    continue
                attrs = {name: item for name, item in row.items() if name != id_column}
            else:
                value, attrs = row, {}
            node_rows.setdefault(_key(value), {}).update(attrs)
    link_rows = []
    skipped = 0
    if edges is not None:
        columns, rows = _records(edges)
        if columns:
            source_column = _column(columns, source, _SOURCE_NAMES, 0, "source")
            rest = [column for column in columns if column != source_column]
            target_column = _column(rest, target, _TARGET_NAMES, 0, "target")
        for row in rows:
            if isinstance(row, dict):
                a, b = row.get(source_column), row.get(target_column)
                attrs = {
                    name: item
                    for name, item in row.items()
                    if name not in (source_column, target_column)
                }
            else:
                row = tuple(row)
                if len(row) < 2:
                    raise ValueError("Each link needs two ends, such as (source, target).")
                a, b = row[0], row[1]
                attrs = dict(row[2]) if len(row) > 2 and isinstance(row[2], dict) else {}
            if _missing(a) or _missing(b):
                skipped += 1
                continue
            link_rows.append((_key(a), _key(b), attrs))
    if skipped:
        what = "1 link had" if skipped == 1 else f"{skipped} links had"
        warnings.warn(f"{what} no source or target, so the graph leaves them out.", stacklevel=3)
    for a, b, _ in link_rows:
        node_rows.setdefault(a, {})
        node_rows.setdefault(b, {})
    if not node_rows:
        raise ValueError("The graph has no nodes: give edges (links) or nodes.")
    return node_rows, link_rows


def _from_networkx(graph):
    node_rows: dict[str, dict] = {}
    for node, attrs in graph.nodes(data=True):
        node_rows.setdefault(_key(node), {}).update(dict(attrs))
    link_rows = []
    multi = callable(getattr(graph, "is_multigraph", None)) and graph.is_multigraph()
    edges = graph.edges(keys=False, data=True) if multi else graph.edges(data=True)
    for a, b, attrs in edges:
        link_rows.append((_key(a), _key(b), dict(attrs)))
    if not node_rows:
        raise ValueError("The graph has no nodes.")
    return node_rows, link_rows


def _merged_links(link_rows, directed: bool) -> list[dict]:
    """One line per pair of nodes (per direction, when directed), counting the links in it.

    An undirected list that names every link once each way (A to B and B to A, as an adjacency
    list often does) counts each pair once.
    """
    merged: dict[tuple[str, str], dict] = {}
    ways: dict[tuple[str, str], int] = {}
    for a, b, attrs in link_rows:
        pair = (a, b) if directed or a <= b else (b, a)
        ways[(a, b)] = ways.get((a, b), 0) + 1
        if pair in merged:
            merged[pair]["count"] += 1
        else:
            merged[pair] = {"source": a, "target": b, "attrs": attrs, "count": 1}
    pairs = [(a, b) for (a, b) in merged if a != b]
    if not directed and pairs and all(ways.get((a, b), 0) == ways.get((b, a), 0) for a, b in pairs):
        for (a, b), link in merged.items():
            if a != b:
                link["count"] //= 2
    return list(merged.values())


# -- styles ------------------------------------------------------------------------------------


def _values(spec, attrs: dict[str, dict], keys: list[str], what: str, kind: str = "node") -> dict:
    """Each key's value for a style: from a mapping (dict or Series) or an attribute name."""
    if isinstance(spec, (list, tuple, set)):
        first = next(iter(spec), "column")
        raise ValueError(
            f"{what}= takes one column, such as {what}={str(first)!r}. Every column shows in the "
            "panel that opens when a node is clicked."
        )
    if hasattr(spec, "items") and not isinstance(spec, str):
        mapping = {_key(name): value for name, value in spec.items()}
        return {key: mapping.get(key) for key in keys}
    name = str(spec)
    present = {attr for row in attrs.values() for attr in row}
    if name not in present:
        folded = [attr for attr in present if str(attr).lower() == name.lower()]
        if not folded:
            listed = ", ".join(sorted(map(str, present))[:30]) or "none"
            raise ValueError(
                f"{what}={name!r} is not a {kind} attribute. The {kind}s have: {listed}."
            )
        name = folded[0]
    return {key: attrs[key].get(name) for key in keys}


def _title(what: str, spec) -> str:
    """A legend heading: "Size: Arrests", or "Size" for an unnamed dict."""
    if hasattr(spec, "items") and not isinstance(spec, str):
        name = getattr(spec, "name", None)
        return f"{what}: {name}" if name else what
    return f"{what}: {spec}"


def _number(value) -> float | None:
    if _missing(value) or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _shown(value) -> str:
    if _missing(value):
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return f"{float(value):.4g}"
    if isinstance(value, (list, tuple, set, dict)):
        try:
            return json.dumps(
                value if not isinstance(value, set) else sorted(value, key=str), default=str
            )[:300]
        except (TypeError, ValueError):
            return str(value)[:300]
    return str(value)[:300]


def _shown_attrs(attrs: dict) -> list[list[str]]:
    return [[str(name)[:80], _shown(value)] for name, value in list(attrs.items())[:40]]


def _categories(values: dict, limit: int) -> tuple[list[str], dict]:
    """The categories, and each key's category: numbers in order, other values by how often
    they appear (then by name), so the commonest get the first colors."""
    counts: dict[str, int] = {}
    numeric: dict[str, float | None] = {}
    shown = {}
    for key, value in values.items():
        name = None if _missing(value) else _shown(value)
        shown[key] = name
        if name is not None:
            counts[name] = counts.get(name, 0) + 1
            numeric.setdefault(name, _number(value))
    if counts and all(number is not None for number in numeric.values()):
        order = sorted(counts, key=lambda name: numeric[name])
        if len(order) > limit:
            # Too many for their own colors: the commonest keep theirs, in order.
            kept = set(sorted(counts, key=lambda name: (-counts[name], numeric[name]))[:limit])
            order = [name for name in order if name in kept]
    else:
        order = sorted(counts, key=lambda name: (-counts[name], name))
    return order[:limit], shown


def _hex(value) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    return (
        text.startswith("#")
        and len(text) in (4, 7)
        and all(c in "0123456789abcdefABCDEF" for c in text[1:])
    )


def _scale(colors: tuple[str, ...], share: float) -> str:
    share = min(1.0, max(0.0, share))
    place = share * (len(colors) - 1)
    low = int(math.floor(place))
    high = min(len(colors) - 1, low + 1)
    part = place - low
    a = [int(colors[low][i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(colors[high][i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * part):02x}" for x, y in zip(a, b, strict=True))


def _colors_for(values: dict, title: str, legend: list[dict], default: str) -> dict:
    present = [value for value in values.values() if not _missing(value)]
    if not present:
        return {key: default for key in values}
    if all(_hex(value) for value in present):
        return {key: value.strip() if _hex(value) else BLANK_COLOR for key, value in values.items()}
    numbers_only = [_number(value) for value in present]
    distinct = {_shown(value) for value in present}
    if all(number is not None for number in numbers_only) and len(distinct) > len(PALETTE):
        low, high = min(numbers_only), max(numbers_only)
        spread = (high - low) or 1.0
        legend.append(
            {
                "title": title,
                "kind": "scale",
                "low": _shown(low),
                "high": _shown(high),
                "colors": [SEQUENTIAL[0], SEQUENTIAL[-1]],
            }
        )
        return {
            key: BLANK_COLOR
            if _number(value) is None
            else _scale(SEQUENTIAL, (_number(value) - low) / spread)
            for key, value in values.items()
        }
    order, shown = _categories(values, len(PALETTE))
    color_of = {name: PALETTE[number] for number, name in enumerate(order)}
    items = [{"label": name, "color": color_of[name]} for name in order]
    if any(name is not None and name not in color_of for name in shown.values()):
        items.append({"label": "Other", "color": OTHER_COLOR})
    if any(name is None for name in shown.values()):
        items.append({"label": "(blank)", "color": BLANK_COLOR})
    legend.append({"title": title, "kind": "colors", "items": items})
    return {
        key: BLANK_COLOR if name is None else color_of.get(name, OTHER_COLOR)
        for key, name in shown.items()
    }


def _labels(spec, attrs, keys) -> dict:
    if spec is None:
        named = next(
            (attr for row in attrs.values() for attr in row if str(attr).lower() == "label"), None
        )
        if named is None:
            return {key: key for key in keys}
        spec = named
    if isinstance(spec, (list, tuple)):
        # Several columns, each node's values joined: label=["Name", "Gang"] shows "Ann · North".
        columns = [_values(name, attrs, keys, "label") for name in spec]
        joined = {
            key: " \u00b7 ".join(
                _shown(values[key]) for values in columns if not _missing(values[key])
            )
            for key in keys
        }
        return {key: (text or key)[:120] for key, text in joined.items()}
    values = _values(spec, attrs, keys, "label")
    return {key: key if _missing(value) else _shown(value)[:120] for key, value in values.items()}


def _node_colors(spec, attrs, keys, legend) -> dict:
    if spec is None:
        return {key: NODE_COLOR for key in keys}
    return _colors_for(
        _values(spec, attrs, keys, "color"), _title("Color", spec), legend, NODE_COLOR
    )


def _sized(
    values: dict,
    sizes: tuple[float, float],
    plain: float,
    title: str,
    legend: list[dict],
    what: str,
    area: bool,
) -> dict:
    numbers_of = {key: _number(value) for key, value in values.items()}
    present = [number for number in numbers_of.values() if number is not None]
    if not present:
        if any(not _missing(value) for value in values.values()):
            raise ValueError(f"{what} needs numbers.")
        return {key: plain for key in values}
    low, high = min(present), max(present)
    legend.append({"title": title, "kind": "range", "low": _shown(low), "high": _shown(high)})
    if high == low:
        return {
            key: plain if number is None else (sizes[0] + sizes[1]) / 2
            for key, number in numbers_of.items()
        }
    smallest, largest = sizes
    result = {}
    for key, number in numbers_of.items():
        if number is None:
            result[key] = smallest
            continue
        share = (number - low) / (high - low)
        if area:
            # Area grows with the number, so a node twice the value does not look four times bigger.
            result[key] = math.sqrt(smallest**2 + share * (largest**2 - smallest**2))
        else:
            result[key] = smallest + share * (largest - smallest)
    return result


def _node_sizes(spec, attrs, keys, degree, legend) -> dict:
    if spec is None:
        return {key: NODE_SIZE for key in keys}
    if (
        isinstance(spec, str)
        and spec.lower() == "degree"
        and not any(str(a).lower() == "degree" for row in attrs.values() for a in row)
    ):
        return _sized(dict(degree), NODE_SIZES, NODE_SIZE, "Size: links", legend, "size", True)
    return _sized(
        _values(spec, attrs, keys, "size"),
        NODE_SIZES,
        NODE_SIZE,
        _title("Size", spec),
        legend,
        "size",
        True,
    )


def _node_shapes(spec, attrs, keys, legend) -> dict:
    if spec is None:
        return {key: SHAPES[0] for key in keys}
    values = _values(spec, attrs, keys, "shape")
    order, shown = _categories(values, len(SHAPES) - 1)
    shape_of = {name: SHAPES[number] for number, name in enumerate(order)}
    items = [{"label": name, "shape": shape_of[name]} for name in order]
    if any(name is not None and name not in shape_of for name in shown.values()):
        items.append({"label": "Other", "shape": SHAPES[-1]})
    legend.append({"title": _title("Shape", spec), "kind": "shapes", "items": items})
    return {
        key: SHAPES[0] if name is None else shape_of.get(name, SHAPES[-1])
        for key, name in shown.items()
    }


def _link_values(spec, links, what) -> list:
    if hasattr(spec, "items") and not isinstance(spec, str):
        raise ValueError(f"{what} takes a link attribute's name.")
    name = str(spec)
    present = {attr for link in links for attr in link["attrs"]}
    if name not in present:
        folded = [attr for attr in present if str(attr).lower() == name.lower()]
        if not folded:
            listed = ", ".join(sorted(map(str, present))[:30]) or "none"
            raise ValueError(f"{what}={name!r} is not a link attribute. The links have: {listed}.")
        name = folded[0]
    return [link["attrs"].get(name) for link in links]


def _link_colors(spec, links, legend) -> list:
    if spec is None:
        return [LINK_COLOR] * len(links)
    values = dict(enumerate(_link_values(spec, links, "edge_color")))
    colors = _colors_for(values, _title("Line color", spec), legend, LINK_COLOR)
    return [colors[number] for number in range(len(links))]


def _link_widths(spec, links, legend) -> list:
    if spec is None:
        counts = [link["count"] for link in links]
        if counts and max(counts) > min(counts):
            values = dict(enumerate(counts))
            widths = _sized(
                values,
                LINK_WIDTHS,
                LINK_WIDTH,
                "Line width: links between the two",
                legend,
                "edge_width",
                False,
            )
            return [widths[number] for number in range(len(links))]
        return [LINK_WIDTH] * len(links)
    values = dict(enumerate(_link_values(spec, links, "edge_width")))
    widths = _sized(
        values,
        LINK_WIDTHS,
        LINK_WIDTH,
        _title("Line width", spec),
        legend,
        "edge_width",
        False,
    )
    return [widths[number] for number in range(len(links))]


def _link_labels(spec, links) -> list:
    if spec is None:
        return [""] * len(links)
    return [_shown(value)[:80] for value in _link_values(spec, links, "edge_label")]


# -- placing the nodes -------------------------------------------------------------------------


LINK_LENGTH = 90.0
PART_GAP = 70.0


def _positions(layout, keys: list[str], links: list[dict], seed: int) -> dict:
    spread = 60.0 * math.sqrt(len(keys)) + 120.0
    if isinstance(layout, dict) or hasattr(layout, "items"):
        given = {_key(name): value for name, value in layout.items()}
        missing = [key for key in keys if key not in given]
        if missing:
            raise ValueError(
                f"layout has no position for {len(missing)} node(s), such as {missing[0]!r}."
            )
        points = {key: (float(given[key][0]), float(given[key][1])) for key in keys}
        xs = [point[0] for point in points.values()]
        ys = [point[1] for point in points.values()]
        size = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
        # y grows downward on the page, upward in networkx.
        return {
            key: ((x - min(xs)) / size * 2 * spread, (max(ys) - y) / size * 2 * spread)
            for key, (x, y) in points.items()
        }
    try:
        import networkx as nx
    except ImportError:
        nx = None
    if nx is None or not keys:
        # Without networkx: a circle.
        count = max(1, len(keys))
        return {
            key: (
                spread * math.cos(2 * math.pi * number / count),
                spread * math.sin(2 * math.pi * number / count),
            )
            for number, key in enumerate(keys)
        }
    simple = nx.Graph()
    simple.add_nodes_from(keys)
    simple.add_edges_from(
        (link["source"], link["target"]) for link in links if link["source"] != link["target"]
    )
    # Each connected part on its own, then the parts packed in rows, biggest first: placed
    # together, networkx pushes the parts far apart and the main one ends up small and crowded.
    order = {key: number for number, key in enumerate(keys)}
    parts = sorted(
        nx.connected_components(simple), key=lambda part: (-len(part), min(order[n] for n in part))
    )
    shapes = [_part_positions(nx, simple.subgraph(part), seed) for part in parts]
    return _packed(shapes)


def _part_positions(nx, part, seed: int) -> dict:
    """One connected part's positions in page pixels, a link about LINK_LENGTH long."""
    nodes = list(part)
    if len(nodes) == 1:
        return {nodes[0]: (0.0, 0.0)}
    if len(nodes) == 2:
        return {nodes[0]: (0.0, 0.0), nodes[1]: (LINK_LENGTH, 0.0)}
    if len(nodes) <= 120:
        # Kamada-Kawai keeps a small network's distances: two nodes three links apart are about
        # three links' length apart.
        raw = nx.kamada_kawai_layout(part)
    else:
        raw = nx.spring_layout(part, seed=seed, iterations=100 if len(nodes) <= 500 else 50)
    lengths = sorted(
        math.dist(raw[a], raw[b]) for a, b in part.edges() if a != b and math.dist(raw[a], raw[b])
    )
    middle = lengths[len(lengths) // 2] if lengths else 1.0
    factor = LINK_LENGTH / middle
    return {node: (float(raw[node][0]) * factor, -float(raw[node][1]) * factor) for node in nodes}


def _packed(shapes: list[dict]) -> dict:
    """The parts side by side in rows about as wide as the whole is tall."""
    boxes = []
    for points in shapes:
        xs = [point[0] for point in points.values()]
        ys = [point[1] for point in points.values()]
        boxes.append((min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)))
    area = sum((width + PART_GAP) * (height + PART_GAP) for _, _, width, height in boxes)
    row_width = max(max(width for _, _, width, _ in boxes), math.sqrt(area) * 1.2)
    result: dict = {}
    x = y = row_height = 0.0
    for points, (left, top, width, height) in zip(shapes, boxes, strict=True):
        if x > 0 and x + width > row_width:
            x = 0.0
            y += row_height + PART_GAP
            row_height = 0.0
        for node, (px, py) in points.items():
            result[node] = (px - left + x, py - top + y)
        x += width + PART_GAP
        row_height = max(row_height, height)
    return result


# -- the page ----------------------------------------------------------------------------------


def _json_for_script(value) -> str:
    # Safe inside a <script> element whatever the data holds.
    text = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _page(payload: dict) -> str:
    title = _html.escape(payload["title"] or "Network graph")
    return (
        _PAGE.replace("__TITLE__", title)
        .replace("__CYTOSCAPE__", CYTOSCAPE_URL)
        .replace("__DATA__", _json_for_script(payload))
    )


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="vv-network-graph">
<title>__TITLE__</title>
<script src="__CYTOSCAPE__"></script>
<style>
html, body { height: 100%; margin: 0; }
body {
  display: flex; flex-direction: column; color: #222; background: #fff;
  font: 13px/1.35 system-ui, -apple-system, "Segoe UI", sans-serif;
}
#bar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px;
  padding: 6px 8px; border-bottom: 1px solid #ddd; background: #fafafa;
}
#bar strong { font-size: 14px; margin-right: 4px; }
#bar label { display: inline-flex; align-items: center; gap: 4px; color: #555; }
#bar select, #bar input, #bar button {
  font: inherit; padding: 2px 6px; border: 1px solid #bbb; border-radius: 3px;
  background: #fff; color: #222;
}
#bar button { cursor: pointer; }
#bar input.notfound { border-color: #c0392b; }
#count { margin-left: auto; color: #666; }
#main { position: relative; flex: 1; min-height: 0; }
#cy { position: absolute; inset: 0; }
#legend {
  display: flex; flex-wrap: wrap; align-items: center; gap: 4px 18px; max-height: 30%;
  overflow: auto; padding: 5px 8px; border-top: 1px solid #ddd; background: #fafafa;
  font-size: 12px;
}
#legend:empty { display: none; }
.legend-part { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; }
.legend-part b { font-weight: 600; }
.legend-item { display: inline-flex; align-items: center; gap: 4px; }
.swatch {
  display: inline-block; width: 11px; height: 11px; border-radius: 50%;
  border: 1px solid rgba(0,0,0,.25);
}
.ramp { display: inline-block; width: 70px; height: 9px; border: 1px solid rgba(0,0,0,.2); }
#info {
  position: absolute; right: 8px; top: 8px; width: 250px; max-height: calc(100% - 16px);
  overflow: auto; padding: 8px 10px; background: #fff; border: 1px solid #ccc;
  border-radius: 4px; box-shadow: 0 2px 8px rgba(0,0,0,.12);
}
#info[hidden] { display: none; }
#info h3 { margin: 0 22px 2px 0; font-size: 14px; overflow-wrap: anywhere; }
#info .sub { margin: 0 0 6px; color: #666; }
#info table { border-collapse: collapse; width: 100%; margin: 4px 0 6px; }
#info td {
  padding: 2px 4px; border-top: 1px solid #eee; vertical-align: top; overflow-wrap: anywhere;
}
#info td:first-child { color: #666; width: 40%; }
#info .near { display: flex; flex-wrap: wrap; gap: 4px; }
#info .near button {
  font: inherit; font-size: 12px; padding: 1px 6px; border: 1px solid #ccc;
  border-radius: 10px; background: #f6f6f6; cursor: pointer;
}
#close {
  position: absolute; right: 6px; top: 4px; border: 0; background: none;
  font-size: 18px; line-height: 1; cursor: pointer; color: #666;
}
#problem { padding: 12px; color: #c0392b; }
@media (max-width: 560px) {
  body { font-size: 12px; }
  #bar { gap: 4px 6px; padding: 4px 6px; }
  #bar strong { font-size: 13px; flex-basis: 100%; }
  #find { width: 8em; }
  #count { display: none; }
  #legend { font-size: 11px; padding: 4px 6px; gap: 3px 12px; }
  #info { width: auto; left: 8px; max-height: 60%; }
}
</style></head>
<body>
<div id="bar">
  <strong id="title"></strong>
  <label title="Rings: most links in the middle. Tree: from the chosen node.">Layout
  <select id="layout">
    <option value="spring">Spring</option>
    <option value="force">Force</option>
    <option value="circle">Circle</option>
    <option value="concentric">Rings</option>
    <option value="tree">Tree</option>
    <option value="grid">Grid</option>
  </select></label>
  <input id="find" type="search" placeholder="Find a node" list="names" aria-label="Find a node">
  <datalist id="names"></datalist>
  <button id="fit" type="button">Fit</button>
  <label><input id="labels" type="checkbox" checked> Labels</label>
  <span id="count"></span>
</div>
<div id="main"><div id="cy"></div>
<div id="info" hidden>
<button id="close" type="button" aria-label="Close">&times;</button><div id="details"></div>
</div></div>
<div id="legend"></div>
<script id="vv-network-data" type="application/json">__DATA__</script>
<script>
(function () {
  "use strict";
  var data = JSON.parse(document.getElementById("vv-network-data").textContent);
  var $ = function (id) { return document.getElementById(id); };
  function make(tag, text, className) {
    var element = document.createElement(tag);
    if (text !== undefined && text !== null) element.textContent = String(text);
    if (className) element.className = className;
    return element;
  }
  function plural(n, one, many) { return n + " " + (n === 1 ? one : many); }
  $("title").textContent = data.title;
  $("count").textContent =
    plural(data.nodes.length, "node", "nodes") + ", " + plural(data.edges.length, "link", "links");
  if (!window.cytoscape) {
    var problem = make("p", "The graph library (Cytoscape.js) did not load, so there is no graph.");
    problem.id = "problem";
    $("main").textContent = "";
    $("main").appendChild(problem);
    return;
  }
  var big = data.nodes.length > 400;
  var start = {};
  data.nodes.forEach(function (node) { start[node.data.id] = node.position; });
  var cy = cytoscape({
    container: $("cy"),
    elements: { nodes: data.nodes, edges: data.edges },
    layout: { name: "preset", fit: true, padding: 30 },
    minZoom: 0.05,
    maxZoom: 6,
    style: [
      { selector: "node", style: {
        "background-color": "data(color)", shape: "data(shape)",
        width: "data(size)", height: "data(size)",
        "border-width": 1, "border-color": "rgba(0,0,0,.45)",
        label: "data(label)", "font-size": 12, color: "#222",
        "text-valign": "bottom", "text-margin-y": 3,
        "text-outline-color": "#fff", "text-outline-width": 2,
        "text-wrap": "ellipsis", "text-max-width": "130px",
        "min-zoomed-font-size": big ? 9 : 0 } },
      { selector: "edge", style: {
        width: "data(width)", "line-color": "data(color)", "curve-style": "bezier", opacity: 0.8,
        "target-arrow-shape": data.directed ? "triangle" : "none",
        "target-arrow-color": "data(color)", "arrow-scale": 0.9 } },
      { selector: "edge[label]", style: {
        label: "data(label)", "font-size": 9, color: "#444", "text-rotation": "autorotate",
        "text-background-color": "#fff", "text-background-opacity": 0.85,
        "text-background-padding": "1px", "min-zoomed-font-size": big ? 9 : 0 } },
      { selector: "node.hidelabel, edge.hidelabel", style: { label: "" } },
      { selector: ".faded", style: { opacity: 0.12 } },
      { selector: "node:selected", style: { "border-width": 3, "border-color": "#111" } },
      { selector: "edge:selected", style: {
        opacity: 1, "line-color": "#111", "target-arrow-color": "#111" } }
    ]
  });

  // Each part of the tree starts at the chosen node, or else at its node with the most links.
  function roots() {
    var chosen = cy.nodes(":selected");
    var list = cy.collection();
    cy.elements().components().forEach(function (part) {
      var picked = part.nodes().intersection(chosen);
      if (picked.length) {
        list = list.union(picked);
        return;
      }
      var best = null;
      part.nodes().forEach(function (node) {
        if (!best || node.degree() > best.degree()) best = node;
      });
      if (best) list = list.union(best);
    });
    return list;
  }
  function layoutOf(name) {
    var common = { fit: true, padding: 30, animate: !big, animationDuration: 400 };
    var options = { name: "grid", avoidOverlap: true };
    if (name === "spring") {
      options = { name: "preset", positions: function (node) { return start[node.id()]; } };
    } else if (name === "force") {
      options = {
        name: "cose", randomize: false, numIter: 1500,
        nodeRepulsion: function () { return 9000; },
        idealEdgeLength: function () { return 70; }
      };
    } else if (name === "circle") {
      options = { name: "circle" };
    } else if (name === "concentric") {
      options = {
        name: "concentric", minNodeSpacing: 12,
        concentric: function (node) { return node.degree(); },
        levelWidth: function () { return 2; }
      };
    } else if (name === "tree") {
      options = {
        name: "breadthfirst", directed: data.directed, roots: roots(), spacingFactor: 1.1
      };
    }
    return Object.assign(common, options);
  }
  function runLayout(name) { cy.layout(layoutOf(name)).run(); }
  $("layout").value = data.layout;
  if (data.layout !== "spring") runLayout(data.layout);
  $("layout").addEventListener("change", function () { runLayout(this.value); });
  $("fit").addEventListener("click", function () {
    cy.animate({ fit: { eles: cy.elements(), padding: 30 } }, { duration: 300 });
  });
  // A big graph starts without labels; they still show on zooming in (min-zoomed-font-size).
  function labelsOff(off) { cy.elements().toggleClass("hidelabel", off); }
  $("labels").addEventListener("change", function () { labelsOff(!this.checked); });
  if (big) {
    $("labels").checked = false;
    labelsOff(true);
  }

  if (data.nodes.length <= 3000) {
    var seen = {};
    data.nodes.forEach(function (node) {
      var label = node.data.label;
      if (seen[label]) return;
      seen[label] = true;
      var option = make("option");
      option.value = label;
      $("names").appendChild(option);
    });
  }

  function clear() {
    cy.elements().removeClass("faded");
    cy.elements().unselect();
    $("info").hidden = true;
  }
  function attrTable(box, attrs) {
    if (!attrs || !attrs.length) return;
    var table = make("table");
    attrs.forEach(function (pair) {
      var line = table.insertRow();
      line.insertCell().textContent = pair[0];
      line.insertCell().textContent = pair[1];
    });
    box.appendChild(table);
  }
  function byLabel(a, b) { return String(a.data("label")).localeCompare(String(b.data("label"))); }
  function focusNode(node, center) {
    cy.elements().unselect();
    node.select();
    cy.elements().addClass("faded");
    node.closedNeighborhood().removeClass("faded");
    var box = $("details");
    box.textContent = "";
    box.appendChild(make("h3", node.data("label")));
    var sub = plural(node.data("links"), "link", "links");
    if (node.data("key") !== node.data("label")) sub = "ID " + node.data("key") + " · " + sub;
    box.appendChild(make("p", sub, "sub"));
    attrTable(box, node.data("attrs"));
    var others = node.neighborhood("node").sort(byLabel);
    if (others.length) {
      box.appendChild(make("p", "Linked to", "sub"));
      var list = make("div", null, "near");
      others.slice(0, 150).forEach(function (other) {
        var button = make("button", other.data("label"));
        button.type = "button";
        button.addEventListener("click", function () { focusNode(other, true); });
        list.appendChild(button);
      });
      box.appendChild(list);
    }
    $("info").hidden = false;
    if (center) {
      cy.animate({ center: { eles: node }, zoom: Math.max(cy.zoom(), 1.2) }, { duration: 300 });
    }
  }
  function focusEdge(edge) {
    cy.elements().unselect();
    edge.select();
    cy.elements().addClass("faded");
    edge.union(edge.connectedNodes()).removeClass("faded");
    var box = $("details");
    box.textContent = "";
    var arrow = data.directed ? " → " : " — ";
    box.appendChild(make("h3", edge.source().data("label") + arrow + edge.target().data("label")));
    if (edge.data("count") > 1) {
      box.appendChild(make("p", edge.data("count") + " links between the two", "sub"));
    }
    attrTable(box, edge.data("attrs"));
    $("info").hidden = false;
  }
  cy.on("tap", "node", function (event) { focusNode(event.target, false); });
  cy.on("tap", "edge", function (event) { focusEdge(event.target); });
  cy.on("tap", function (event) { if (event.target === cy) clear(); });
  $("close").addEventListener("click", clear);

  function find() {
    var input = $("find");
    var wanted = input.value.trim().toLowerCase();
    input.classList.remove("notfound");
    if (!wanted) return;
    var named = function (node) {
      return String(node.data("label")).toLowerCase() === wanted ||
        String(node.data("key")).toLowerCase() === wanted;
    };
    var part = function (node) {
      return String(node.data("label")).toLowerCase().indexOf(wanted) >= 0;
    };
    var found = cy.nodes().filter(named);
    if (!found.length) found = cy.nodes().filter(part);
    if (!found.length) {
      input.classList.add("notfound");
      return;
    }
    focusNode(found[0], true);
  }
  $("find").addEventListener("change", find);
  $("find").addEventListener("keydown", function (event) { if (event.key === "Enter") find(); });

  // The legend, from the page's own data: text only, never HTML.
  var GLYPHS = {
    ellipse: "●", rectangle: "■", triangle: "▲", diamond: "◆",
    hexagon: "⬢", star: "★", vee: "▼", pentagon: "⬟",
    "round-rectangle": "▢"
  };
  // Each part of the legend in a row under the graph, so it never covers a node.
  data.legend.forEach(function (part) {
    var group = make("span", null, "legend-part");
    group.appendChild(make("b", part.title));
    var item = function (parts) {
      var one = make("span", null, "legend-item");
      parts.forEach(function (piece) { one.appendChild(piece); });
      group.appendChild(one);
    };
    if (part.kind === "colors") {
      part.items.forEach(function (entry) {
        var swatch = make("span", null, "swatch");
        swatch.style.background = entry.color;
        item([swatch, make("span", entry.label)]);
      });
    } else if (part.kind === "shapes") {
      part.items.forEach(function (entry) {
        item([make("span", GLYPHS[entry.shape] || "\u25cf"), make("span", entry.label)]);
      });
    } else if (part.kind === "scale") {
      var ramp = make("span", null, "ramp");
      ramp.style.background =
        "linear-gradient(to right, " + part.colors[0] + ", " + part.colors[1] + ")";
      item([make("span", part.low), ramp, make("span", part.high)]);
    } else {
      item([make("span", part.low + " to " + part.high)]);
    }
    $("legend").appendChild(group);
  });

  // A picture of what is on screen, with the title, and the legend in a band below, for the
  // app's exports and for a model that reads images: the app asks with { type: "map-capture" },
  // as for a map.
  function legendTokens() {
    var tokens = [];
    data.legend.forEach(function (part, number) {
      tokens.push({ text: part.title, bold: true, gap: number ? 18 : 0 });
      if (part.kind === "colors") {
        part.items.forEach(function (entry) {
          tokens.push({ text: entry.label, color: entry.color });
        });
      } else if (part.kind === "shapes") {
        part.items.forEach(function (entry) {
          tokens.push({ text: (GLYPHS[entry.shape] || "\u25cf") + " " + entry.label });
        });
      } else if (part.kind === "scale") {
        tokens.push({ text: part.low });
        tokens.push({ text: "", ramp: part.colors });
        tokens.push({ text: part.high });
      } else {
        tokens.push({ text: part.low + " to " + part.high });
      }
    });
    return tokens;
  }
  // Lays the legend out in rows across `width` from `top`, drawing it when `draw` is true, and
  // returns the height it takes either way.
  function flowLegend(context, scale, width, top, draw) {
    var tokens = legendTokens();
    if (!tokens.length) return 0;
    var size = 12 * scale, step = 18 * scale, pad = 8 * scale;
    var font = function (token) {
      return (token.bold ? "bold " : "") + size + "px system-ui, sans-serif";
    };
    var x = pad, y = top + pad;
    tokens.forEach(function (token) {
      context.font = font(token);
      var marks = (token.color ? 16 : 0) + (token.ramp ? 40 : 0);
      var span = context.measureText(token.text).width + marks * scale;
      if (x > pad) x += (token.gap || 0) * scale;
      if (x > pad && x + span > width - pad) {
        x = pad;
        y += step;
      }
      if (draw) {
        var middle = y + step / 2;
        var left = x;
        if (token.color) {
          context.fillStyle = token.color;
          context.beginPath();
          context.arc(left + 5 * scale, middle, 5 * scale, 0, 2 * Math.PI);
          context.fill();
          left += 16 * scale;
        }
        if (token.ramp) {
          var gradient = context.createLinearGradient(left, 0, left + 36 * scale, 0);
          gradient.addColorStop(0, token.ramp[0]);
          gradient.addColorStop(1, token.ramp[1]);
          context.fillStyle = gradient;
          context.fillRect(left, middle - 4 * scale, 36 * scale, 8 * scale);
          left += 40 * scale;
        }
        context.font = font(token);
        context.fillStyle = "#222";
        context.textBaseline = "middle";
        context.fillText(token.text, left, middle);
      }
      x += span + 8 * scale;
    });
    return y + step + pad - top;
  }
  function snapshot() {
    var scale = 2;
    var url = cy.png({ full: false, scale: scale, bg: "#ffffff" });
    return new Promise(function (resolve) {
      var image = new Image();
      image.onload = function () {
        var canvas = document.createElement("canvas");
        var band = flowLegend(canvas.getContext("2d"), scale, image.width, 0, false);
        canvas.width = image.width;
        canvas.height = image.height + band;
        var context = canvas.getContext("2d");
        context.fillStyle = "#ffffff";
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.drawImage(image, 0, 0);
        if (data.title) {
          context.font = "bold " + 14 * scale + "px system-ui, sans-serif";
          context.fillStyle = "#222";
          context.textBaseline = "top";
          context.fillText(data.title, 8 * scale, 8 * scale);
        }
        if (band) {
          context.fillStyle = "#fafafa";
          context.fillRect(0, image.height, canvas.width, band);
          context.fillStyle = "#dddddd";
          context.fillRect(0, image.height, canvas.width, scale);
          flowLegend(context, scale, image.width, image.height, true);
        }
        resolve(canvas.toDataURL("image/png"));
      };
      image.onerror = function () { resolve(url); };
      image.src = url;
    });
  }
  addEventListener("message", function (event) {
    var message = event.data;
    if (event.source !== parent || !message || message.type !== "map-capture") return;
    snapshot().then(function (image) {
      parent.postMessage({ type: "map-captured", image: image }, "*");
    }, function (error) {
      var text = String((error && error.message) || error);
      parent.postMessage({ type: "map-captured", error: text }, "*");
    });
  });
})();
</script>
</body></html>
"""
