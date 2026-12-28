"""Build and query a lightweight NetworkX Knowledge Graph from processed OSDR studies.

Usage:
    python3 -m src.graph_builder
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import networkx as nx

from config import PROCESSED_DATA_PATH

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Higher priority wins when the same entity appears as multiple types.
_NODE_TYPE_PRIORITY: dict[str, int] = {
    "concept": 1,
    "assay": 2,
    "factor": 3,
    "organism": 4,
    "study": 5,
}


def normalize_key(value: Any) -> str:
    """Return a canonical lowercase key for merging duplicate entities."""
    if value is None:
        return ""
    text = _WHITESPACE_RE.sub(" ", str(value)).strip().lower()
    return text


def clean_display_label(value: Any) -> str:
    """Return a whitespace-normalized display label preserving original casing."""
    if value is None:
        return ""
    return _WHITESPACE_RE.sub(" ", str(value)).strip()


def normalize_relation(value: Any) -> str:
    """Normalize an edge relation label to short lowercase snake_case."""
    text = normalize_key(value)
    if not text:
        return "related_to"
    return _NON_ALNUM_RE.sub("_", text).strip("_") or "related_to"


def load_processed_studies(path: Path = PROCESSED_DATA_PATH) -> list[dict[str, Any]]:
    """Load processed study records from JSON."""
    if not path.exists():
        raise FileNotFoundError(
            f"Processed studies file not found at {path}. "
            "Run `python3 -m src.nlp_pipeline` first."
        )
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(data).__name__}.")
    return data


def _upsert_node(
    G: nx.DiGraph,
    node_id: str,
    label: str,
    node_type: str,
    study_id: str | None = None,
    **attrs: Any,
) -> None:
    """Insert or update a node while preserving the most specific node_type."""
    if not node_id:
        return

    if not G.has_node(node_id):
        node_attrs: dict[str, Any] = {
            "label": label or node_id,
            "node_type": node_type,
            "study_ids": [study_id] if study_id else [],
        }
        node_attrs.update(attrs)
        G.add_node(node_id, **node_attrs)
        return

    existing = G.nodes[node_id]
    current_prio = _NODE_TYPE_PRIORITY.get(existing.get("node_type", "concept"), 0)
    new_prio = _NODE_TYPE_PRIORITY.get(node_type, 0)
    if new_prio > current_prio:
        existing["node_type"] = node_type
        if label:
            existing["label"] = label
    elif not existing.get("label") and label:
        existing["label"] = label

    if study_id:
        sids = existing.setdefault("study_ids", [])
        if study_id not in sids:
            sids.append(study_id)

    for key, val in attrs.items():
        if val not in (None, "", []):
            existing[key] = val


def _upsert_edge(
    G: nx.DiGraph,
    source_id: str,
    target_id: str,
    relation: str,
    study_id: str,
    edge_source: str,
) -> None:
    """Insert or update a directed edge, retaining multi-study provenance."""
    if not source_id or not target_id or source_id == target_id:
        return

    rel = normalize_relation(relation)
    if not G.has_edge(source_id, target_id):
        G.add_edge(
            source_id,
            target_id,
            relation=rel,
            relations=[rel],
            study_id=study_id,
            study_ids=[study_id] if study_id else [],
            weight=1,
            source=edge_source,
        )
        return

    edge = G.edges[source_id, target_id]
    rels = edge.setdefault("relations", [])
    if rel not in rels:
        rels.append(rel)
    sids = edge.setdefault("study_ids", [])
    if study_id and study_id not in sids:
        sids.append(study_id)
    edge["weight"] = max(int(edge.get("weight", 1)), len(sids))
    if edge.get("source") != edge_source:
        edge["source"] = "both"


def _iter_str_list(value: Any) -> list[str]:
    """Safely iterate over a list-or-string metadata field."""
    if isinstance(value, list):
        return [clean_display_label(item) for item in value if clean_display_label(item)]
    if isinstance(value, str):
        cleaned = clean_display_label(value)
        return [cleaned] if cleaned else []
    return []


def build_knowledge_graph(studies: list[dict[str, Any]]) -> nx.DiGraph:
    """Build a directed Knowledge Graph from structured metadata and LLM triplets."""
    G = nx.DiGraph()

    for study in studies:
        if not isinstance(study, dict):
            continue
        study_id = clean_display_label(study.get("id")).upper()
        if not study_id:
            continue

        _upsert_node(
            G,
            node_id=study_id,
            label=study_id,
            node_type="study",
            study_id=study_id,
            title=clean_display_label(study.get("title")),
            summary=clean_display_label(study.get("summary")),
            url=clean_display_label(study.get("url")),
            release_date=clean_display_label(study.get("release_date")),
            mission=clean_display_label(study.get("mission")),
        )

        # Structured metadata links
        for organism in _iter_str_list(study.get("organism")):
            org_key = normalize_key(organism)
            _upsert_node(G, org_key, organism, "organism", study_id=study_id)
            _upsert_edge(G, study_id, org_key, "studies_organism", study_id, "metadata")

        for factor in _iter_str_list(study.get("factor")):
            factor_key = normalize_key(factor)
            _upsert_node(G, factor_key, factor, "factor", study_id=study_id)
            _upsert_edge(G, study_id, factor_key, "exposed_to_factor", study_id, "metadata")

        for assay in _iter_str_list(study.get("assay_type")):
            assay_key = normalize_key(assay)
            _upsert_node(G, assay_key, assay, "assay", study_id=study_id)
            _upsert_edge(G, study_id, assay_key, "uses_assay", study_id, "metadata")

        # LLM-extracted triplets
        triplets = study.get("triplets")
        if isinstance(triplets, list):
            for triplet in triplets:
                if not isinstance(triplet, dict):
                    continue
                subj_label = clean_display_label(triplet.get("subject"))
                obj_label = clean_display_label(triplet.get("object"))
                relation = triplet.get("relation")
                subj_key = normalize_key(subj_label)
                obj_key = normalize_key(obj_label)
                if not (subj_key and obj_key):
                    continue

                # If a triplet references the study ID itself, merge into the study node.
                if subj_key == study_id.lower():
                    subj_key = study_id
                if obj_key == study_id.lower():
                    obj_key = study_id

                _upsert_node(G, subj_key, subj_label, "concept", study_id=study_id)
                _upsert_node(G, obj_key, obj_label, "concept", study_id=study_id)
                _upsert_edge(G, subj_key, obj_key, relation, study_id, "llm")

    # Sort provenance lists for deterministic outputs.
    for _, attrs in G.nodes(data=True):
        if "study_ids" in attrs:
            attrs["study_ids"] = sorted(set(attrs["study_ids"]))
    for _, _, attrs in G.edges(data=True):
        if "study_ids" in attrs:
            attrs["study_ids"] = sorted(set(attrs["study_ids"]))
        if "relations" in attrs:
            attrs["relations"] = sorted(set(attrs["relations"]))

    return G


def get_graph_stats(G: nx.DiGraph) -> dict[str, Any]:
    """Compute summary statistics and top 10 most-connected entities."""
    type_counts: Counter[str] = Counter()
    for _, attrs in G.nodes(data=True):
        type_counts[attrs.get("node_type", "concept")] += 1

    centrality = nx.degree_centrality(G) if G.number_of_nodes() > 0 else {}
    non_study_nodes = [
        node for node, attrs in G.nodes(data=True) if attrs.get("node_type") != "study"
    ]
    candidates = non_study_nodes if non_study_nodes else list(G.nodes())

    ranked = sorted(
        candidates,
        key=lambda n: (G.degree(n), centrality.get(n, 0.0), str(n)),
        reverse=True,
    )[:10]

    top_entities = [
        {
            "id": node,
            "label": G.nodes[node].get("label", str(node)),
            "node_type": G.nodes[node].get("node_type", "concept"),
            "degree": int(G.degree(node)),
            "centrality": round(float(centrality.get(node, 0.0)), 4),
        }
        for node in ranked
    ]

    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "study_count": type_counts.get("study", 0),
        "node_type_counts": dict(type_counts),
        "top_entities": top_entities,
    }


def get_research_gaps(
    G: nx.DiGraph,
    studies: list[dict[str, Any]],
    max_gaps: int = 25,
) -> list[dict[str, Any]]:
    """Identify under-researched organism x factor combinations (0 or 1 study).

    Prioritizes pairs involving the most frequently studied organisms and factors,
    since missing/sparse intersections of prominent topics are the strongest gaps.
    """
    org_labels: dict[str, str] = {}
    factor_labels: dict[str, str] = {}
    org_counts: Counter[str] = Counter()
    factor_counts: Counter[str] = Counter()
    pair_studies: dict[tuple[str, str], set[str]] = defaultdict(set)

    for study in studies:
        if not isinstance(study, dict):
            continue
        study_id = clean_display_label(study.get("id")).upper()
        if not study_id:
            continue

        orgs = []
        for org in _iter_str_list(study.get("organism")):
            key = normalize_key(org)
            org_labels.setdefault(key, org)
            orgs.append(key)
        for key in set(orgs):
            org_counts[key] += 1

        factors = []
        for factor in _iter_str_list(study.get("factor")):
            key = normalize_key(factor)
            factor_labels.setdefault(key, factor)
            factors.append(key)
        for key in set(factors):
            factor_counts[key] += 1

        for org_key in set(orgs):
            for factor_key in set(factors):
                pair_studies[(org_key, factor_key)].add(study_id)

    # Fall back to graph topology if studies list is empty.
    if not org_labels or not factor_labels:
        for node, attrs in G.nodes(data=True):
            ntype = attrs.get("node_type")
            if ntype == "organism":
                org_labels[node] = attrs.get("label", str(node))
                org_counts[node] = G.degree(node)
            elif ntype == "factor":
                factor_labels[node] = attrs.get("label", str(node))
                factor_counts[node] = G.degree(node)

    # Focus on the top organisms and factors so gaps are meaningful and fast on CPU.
    top_orgs = [key for key, _ in org_counts.most_common(15)]
    top_factors = [key for key, _ in factor_counts.most_common(15)]

    gaps: list[dict[str, Any]] = []
    for org_key in top_orgs:
        for factor_key in top_factors:
            matched = sorted(pair_studies.get((org_key, factor_key), set()))
            count = len(matched)
            if count > 1:
                continue
            org_name = org_labels[org_key]
            factor_name = factor_labels[factor_key]
            gap_type = "unexplored" if count == 0 else "under_researched"
            description = (
                f"No studies combine '{org_name}' with '{factor_name}'."
                if count == 0
                else f"Only 1 study ({matched[0]}) explores '{org_name}' under '{factor_name}'."
            )
            gaps.append(
                {
                    "organism": org_name,
                    "factor": factor_name,
                    "study_count": count,
                    "studies": matched,
                    "gap_type": gap_type,
                    "priority_score": org_counts[org_key] + factor_counts[factor_key],
                    "description": description,
                }
            )

    gaps.sort(
        key=lambda g: (g["study_count"], -g["priority_score"], g["organism"].lower(), g["factor"].lower())
    )
    return gaps[:max_gaps] if max_gaps > 0 else gaps


def get_subgraph_for_query(
    G: nx.DiGraph,
    query: str = "",
    node_types: list[str] | None = None,
    max_nodes: int = 80,
) -> nx.DiGraph:
    """Return a readable subgraph filtered by search query, node types, and size limit."""
    if G.number_of_nodes() == 0 or max_nodes <= 0:
        return nx.DiGraph()

    allowed_types = (
        {t.strip().lower() for t in node_types if t and t.strip()}
        if node_types
        else None
    )

    def _type_ok(node: str) -> bool:
        if allowed_types is None:
            return True
        return str(G.nodes[node].get("node_type", "concept")).lower() in allowed_types

    eligible = [n for n in G.nodes() if _type_ok(n)]
    if not eligible:
        return nx.DiGraph()

    q = normalize_key(query)
    if not q:
        selected = sorted(eligible, key=lambda n: G.degree(n), reverse=True)[:max_nodes]
        return G.subgraph(selected).copy()

    # Match query against node ID, label, title, and summary.
    seeds: list[str] = []
    for node in eligible:
        attrs = G.nodes[node]
        haystack = " ".join(
            str(attrs.get(field, "")) for field in ("label", "title", "summary")
        ).lower()
        if q in str(node).lower() or q in haystack:
            seeds.append(node)

    if not seeds:
        return nx.DiGraph()

    seeds.sort(key=lambda n: G.degree(n), reverse=True)
    selected_set: set[str] = set(seeds[:max_nodes])

    if len(selected_set) < max_nodes:
        neighbors: set[str] = set()
        for seed in seeds:
            for nb in G.predecessors(seed):
                if nb not in selected_set and _type_ok(nb):
                    neighbors.add(nb)
            for nb in G.successors(seed):
                if nb not in selected_set and _type_ok(nb):
                    neighbors.add(nb)

        ranked_neighbors = sorted(neighbors, key=lambda n: G.degree(n), reverse=True)
        for nb in ranked_neighbors:
            if len(selected_set) >= max_nodes:
                break
            selected_set.add(nb)

    return G.subgraph(selected_set).copy()


def get_related_studies(G: nx.DiGraph, entity: str) -> list[str]:
    """Return sorted unique study IDs connected to a given entity node."""
    if not entity or G.number_of_nodes() == 0:
        return []

    target_key = normalize_key(entity)
    matched_nodes: list[str] = []

    if G.has_node(entity):
        matched_nodes.append(entity)
    elif G.has_node(entity.upper()):
        matched_nodes.append(entity.upper())
    elif G.has_node(target_key):
        matched_nodes.append(target_key)
    else:
        for node, attrs in G.nodes(data=True):
            label_key = normalize_key(attrs.get("label"))
            if target_key == normalize_key(node) or target_key == label_key:
                matched_nodes.append(node)

    related: set[str] = set()
    for node in matched_nodes:
        attrs = G.nodes[node]
        if attrs.get("node_type") == "study":
            related.add(str(node))
        for sid in attrs.get("study_ids", []) or []:
            if sid:
                related.add(str(sid))
        for nb in list(G.predecessors(node)) + list(G.successors(node)):
            if G.nodes[nb].get("node_type") == "study":
                related.add(str(nb))
        for _, _, eattrs in list(G.in_edges(node, data=True)) + list(G.out_edges(node, data=True)):
            for sid in eattrs.get("study_ids", []) or []:
                if sid:
                    related.add(str(sid))

    return sorted(related)


def main() -> None:
    """CLI smoke test for the Knowledge Graph builder."""
    try:
        studies = load_processed_studies(PROCESSED_DATA_PATH)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    G = build_knowledge_graph(studies)
    stats = get_graph_stats(G)
    gaps = get_research_gaps(G, studies, max_gaps=5)

    print(f"Loaded {len(studies)} processed studies from {PROCESSED_DATA_PATH}")
    print("\n=== Knowledge Graph Stats ===")
    print(f"Total nodes : {stats['total_nodes']}")
    print(f"Total edges : {stats['total_edges']}")
    print(f"Study nodes : {stats['study_count']}")
    print(f"By type     : {stats['node_type_counts']}")

    print("\n=== Top 10 Most-Connected Entities ===")
    for rank, ent in enumerate(stats["top_entities"], start=1):
        print(
            f"{rank:2d}. {ent['label']} [{ent['node_type']}] "
            f"(degree={ent['degree']}, centrality={ent['centrality']:.4f})"
        )

    print("\n=== Top 5 Under-Researched Gaps (Organism x Factor) ===")
    if not gaps:
        print("No gaps found.")
    for rank, gap in enumerate(gaps, start=1):
        print(
            f"{rank}. [{gap['gap_type']}] {gap['organism']} x {gap['factor']} "
            f"(studies={gap['study_count']}) — {gap['description']}"
        )


if __name__ == "__main__":
    main()
