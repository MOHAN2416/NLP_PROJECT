"""NASA Bioscience Publications Dashboard (Streamlit + PyVis).

Usage:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
from typing import Any

import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from config import PROCESSED_DATA_PATH
from src.graph_builder import (
    build_knowledge_graph,
    get_graph_stats,
    get_related_studies,
    get_research_gaps,
    get_subgraph_for_query,
)

st.set_page_config(
    page_title="NASA Bioscience Knowledge Graph",
    layout="wide",
)

NODE_TYPES: list[str] = ["study", "organism", "factor", "assay", "concept"]

NODE_COLORS: dict[str, str] = {
    "study": "#3B82F6",     # blue
    "organism": "#22C55E",  # green
    "factor": "#F97316",    # orange
    "assay": "#A855F7",     # purple
    "concept": "#14B8A6",   # teal
}

NODE_SHAPES: dict[str, str] = {
    "study": "box",
    "organism": "dot",
    "factor": "diamond",
    "assay": "triangle",
    "concept": "dot",
}

PYVIS_OPTIONS = json.dumps(
    {
        "interaction": {
            "hover": True,
            "tooltipDelay": 120,
            "navigationButtons": True,
            "keyboard": True,
        },
        "physics": {
            "solver": "barnesHut",
            "barnesHut": {
                "gravitationalConstant": -3200,
                "centralGravity": 0.25,
                "springLength": 130,
                "springConstant": 0.04,
                "damping": 0.12,
                "avoidOverlap": 0.4,
            },
            "stabilization": {
                "enabled": True,
                "iterations": 120,
                "updateInterval": 25,
            },
        },
        "edges": {
            "arrows": {"to": {"enabled": True, "scaleFactor": 0.55}},
            "smooth": {"type": "dynamic"},
            "color": {"color": "#64748B", "highlight": "#38BDF8", "hover": "#93C5FD"},
            "font": {"color": "#CBD5E1", "size": 9, "strokeWidth": 0, "align": "middle"},
        },
        "nodes": {
            "borderWidth": 1.5,
            "font": {"size": 12, "color": "#FFFFFF"},
        },
    }
)


@st.cache_data(show_spinner=False)
def load_studies(path_str: str, mtime: float) -> list[dict[str, Any]]:
    """Load processed studies from disk, invalidated when the file mtime changes."""
    _ = mtime  # Included in cache key so edits to the JSON refresh automatically.
    with open(path_str, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else []


@st.cache_data(show_spinner=False)
def cached_build_graph(studies: list[dict[str, Any]]) -> nx.DiGraph:
    """Build and cache the NetworkX Knowledge Graph."""
    return build_knowledge_graph(studies)


def _snippet(text: str, max_len: int = 220) -> str:
    """Shorten long text cleanly for tooltips."""
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _study_matches_query(study: dict[str, Any], query: str) -> bool:
    """Return True if a study matches the keyword search across key text fields."""
    if not query:
        return True
    q = query.strip().lower()
    if not q:
        return True

    parts = [
        str(study.get("id", "")),
        str(study.get("title", "")),
        str(study.get("summary", "")),
        str(study.get("description", "")),
        str(study.get("mission", "")),
    ]
    for field in ("organism", "factor", "assay_type", "key_takeaways"):
        val = study.get(field, [])
        if isinstance(val, list):
            parts.extend(str(item) for item in val)
        elif val:
            parts.append(str(val))
    for triplet in study.get("triplets", []) or []:
        if isinstance(triplet, dict):
            parts.extend(
                str(triplet.get(k, "")) for k in ("subject", "relation", "object")
            )
    return q in " ".join(parts).lower()


def filter_studies(
    studies: list[dict[str, Any]],
    query: str,
    selected_organisms: list[str],
    selected_factors: list[str],
) -> list[dict[str, Any]]:
    """Filter studies using sidebar search, organism, and experimental factor selections."""
    org_set = {o.lower() for o in selected_organisms}
    factor_set = {f.lower() for f in selected_factors}

    filtered: list[dict[str, Any]] = []
    for study in studies:
        if not isinstance(study, dict):
            continue
        if org_set:
            study_orgs = {str(o).strip().lower() for o in (study.get("organism") or [])}
            if not (study_orgs & org_set):
                continue
        if factor_set:
            study_factors = {str(f).strip().lower() for f in (study.get("factor") or [])}
            if not (study_factors & factor_set):
                continue
        if not _study_matches_query(study, query):
            continue
        filtered.append(study)
    return filtered


def render_legend() -> None:
    """Render a compact color legend for graph node types."""
    items = []
    for ntype in NODE_TYPES:
        color = NODE_COLORS[ntype]
        label = html.escape(ntype.capitalize())
        items.append(
            f"<span style='display:inline-flex;align-items:center;margin-right:16px;font-size:0.88rem;'>"
            f"<span style='width:11px;height:11px;border-radius:50%;background:{color};"
            f"display:inline-block;margin-right:6px;'></span>{label}</span>"
        )
    st.markdown(
        f"<div style='padding:6px 0 10px 0;'>{''.join(items)}</div>",
        unsafe_allow_html=True,
    )


def render_badges(study: dict[str, Any]) -> None:
    """Render compact HTML metadata badges for a study card."""
    badge_specs: list[tuple[str, str, str]] = []
    for org in (study.get("organism") or [])[:4]:
        badge_specs.append(("Organism", str(org), NODE_COLORS["organism"]))
    for fac in (study.get("factor") or [])[:4]:
        badge_specs.append(("Factor", str(fac), NODE_COLORS["factor"]))
    for assay in (study.get("assay_type") or [])[:3]:
        badge_specs.append(("Assay", str(assay), NODE_COLORS["assay"]))
    if study.get("release_date"):
        badge_specs.append(("Released", str(study["release_date"]), NODE_COLORS["study"]))
    if study.get("mission"):
        badge_specs.append(("Mission", str(study["mission"]), "#64748B"))

    if not badge_specs:
        return

    chips = []
    for prefix, value, color in badge_specs:
        safe_prefix = html.escape(prefix)
        safe_val = html.escape(value)
        chips.append(
            f"<span style='display:inline-block;margin:2px 6px 4px 0;padding:3px 9px;"
            f"border-radius:999px;font-size:0.8rem;border:1px solid {color};"
            f"background:{color}22;'><strong>{safe_prefix}:</strong> {safe_val}</span>"
        )
    st.markdown("".join(chips), unsafe_allow_html=True)


def build_pyvis_html(subgraph: nx.DiGraph) -> str:
    """Convert a NetworkX subgraph into an interactive PyVis HTML string."""
    net = Network(
        height="550px",
        width="100%",
        directed=True,
        bgcolor="#0E1117",
        font_color="white",
    )
    net.set_options(PYVIS_OPTIONS)

    for node, attrs in subgraph.nodes(data=True):
        ntype = str(attrs.get("node_type", "concept")).lower()
        color = NODE_COLORS.get(ntype, NODE_COLORS["concept"])
        shape = NODE_SHAPES.get(ntype, "dot")
        label = str(attrs.get("label", node))
        short_label = label if len(label) <= 28 else label[:27] + "…"
        degree = subgraph.degree(node)
        size = 14 + min(degree * 2.5, 22)

        if ntype == "study":
            title_lines = [f"{label} — {attrs.get('title', 'Untitled')}"]
            if attrs.get("release_date"):
                title_lines.append(f"Released: {attrs['release_date']}")
            if attrs.get("summary"):
                title_lines.append(f"\n{_snippet(attrs['summary'], 240)}")
            tooltip = "\n".join(title_lines)
        else:
            study_count = len(attrs.get("study_ids") or [])
            tooltip = (
                f"{label}\n"
                f"Type: {ntype}\n"
                f"Connections: {degree} | Linked studies: {study_count}"
            )

        net.add_node(
            str(node),
            label=short_label,
            title=tooltip,
            color=color,
            shape=shape,
            size=size,
        )

    for src, dst, attrs in subgraph.edges(data=True):
        relations = attrs.get("relations") or [attrs.get("relation", "related_to")]
        rel_text = ", ".join(str(r) for r in relations[:2])
        study_ids = attrs.get("study_ids") or []
        src_label = subgraph.nodes[src].get("label", src)
        dst_label = subgraph.nodes[dst].get("label", dst)

        tooltip = f"{src_label} --[{', '.join(str(r) for r in relations)}]--> {dst_label}"
        if study_ids:
            shown = ", ".join(str(sid) for sid in study_ids[:6])
            suffix = f" (+{len(study_ids) - 6} more)" if len(study_ids) > 6 else ""
            tooltip += f"\nStudies: {shown}{suffix}"

        weight = max(1, int(attrs.get("weight", 1)))
        net.add_edge(
            str(src),
            str(dst),
            label=rel_text,
            title=tooltip,
            value=min(weight, 5),
        )

    return net.generate_html()


def main() -> None:
    """Render the Streamlit dashboard."""
    st.title("NASA Bioscience Publications Dashboard")
    st.caption(
        "Interactive Knowledge Graph and AI summaries built from NASA Open Science Data Repository (OSDR) studies."
    )

    if not PROCESSED_DATA_PATH.exists():
        st.warning(
            f"Processed dataset not found at `{PROCESSED_DATA_PATH}`. "
            "Run the ingestion and NLP pipeline first:\n\n"
            "```bash\n"
            "python3 -m src.fetch_nasa --limit 10\n"
            "python3 -m src.nlp_pipeline --limit 5\n"
            "```"
        )
        st.stop()

    try:
        studies = load_studies(
            str(PROCESSED_DATA_PATH),
            PROCESSED_DATA_PATH.stat().st_mtime,
        )
    except (OSError, json.JSONDecodeError) as exc:
        st.warning(
            f"Could not read `{PROCESSED_DATA_PATH}` ({exc}). "
            "Re-run `python3 -m src.fetch_nasa` and `python3 -m src.nlp_pipeline` to regenerate it."
        )
        st.stop()

    if not studies:
        st.warning(
            f"`{PROCESSED_DATA_PATH}` is empty. "
            "Run `python3 -m src.fetch_nasa` and `python3 -m src.nlp_pipeline` to populate it."
        )
        st.stop()

    full_graph = cached_build_graph(studies)
    studies_by_id = {
        str(s["id"]).upper(): s for s in studies if isinstance(s, dict) and s.get("id")
    }

    # --- Sidebar Filters ---
    st.sidebar.header("Filters")
    search_query = st.sidebar.text_input(
        "Keyword search",
        placeholder="e.g., microgravity, liver, RNA-seq",
        help="Matches study title, summary, organism, factor, assay, or KG entity.",
    )

    selected_node_types = st.sidebar.multiselect(
        "Node Types (Graph)",
        options=NODE_TYPES,
        default=NODE_TYPES,
        help="Choose which node categories appear in the Knowledge Graph view.",
    )

    all_organisms = sorted(
        {
            str(org).strip()
            for s in studies
            for org in (s.get("organism") or [])
            if str(org).strip()
        }
    )
    selected_organisms = st.sidebar.multiselect(
        "Organism",
        options=all_organisms,
        default=[],
    )

    all_factors = sorted(
        {
            str(fac).strip()
            for s in studies
            for fac in (s.get("factor") or [])
            if str(fac).strip()
        }
    )
    selected_factors = st.sidebar.multiselect(
        "Experimental Factor",
        options=all_factors,
        default=[],
    )

    max_nodes = st.sidebar.slider(
        "Max Graph Nodes",
        min_value=20,
        max_value=150,
        value=60,
        step=5,
        help="Caps visible nodes so PyVis stays fast and readable on CPU.",
    )

    filtered_studies = filter_studies(
        studies=studies,
        query=search_query,
        selected_organisms=selected_organisms,
        selected_factors=selected_factors,
    )
    st.sidebar.caption(f"Showing **{len(filtered_studies)}** of **{len(studies)}** studies")

    # Use cached full graph when no study-level filter is active.
    if len(filtered_studies) == len(studies):
        active_graph = full_graph
    else:
        active_graph = cached_build_graph(filtered_studies)

    stats = get_graph_stats(active_graph)
    top_entity = stats["top_entities"][0] if stats["top_entities"] else None

    # --- Top KPI Row ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Studies", len(filtered_studies))
    col2.metric("Total Graph Nodes", stats["total_nodes"])
    col3.metric("Total Graph Edges", stats["total_edges"])
    if top_entity:
        col4.metric(
            "Top Connected Entity",
            _snippet(top_entity["label"], 26),
            delta=f"{top_entity['degree']} links ({top_entity['node_type']})",
            delta_color="off",
        )
    else:
        col4.metric("Top Connected Entity", "—")

    if not filtered_studies:
        st.info("No studies match the current filters. Try clearing or broadening your search.")
        st.stop()

    # --- Main Tabs ---
    tab_graph, tab_studies, tab_gaps = st.tabs(
        [
            "Knowledge Graph Explorer",
            "AI Summaries & Study Explorer",
            "Research Gaps & Insights",
        ]
    )

    # --- Tab 1: Knowledge Graph Explorer ---
    with tab_graph:
        st.subheader("Interactive Knowledge Graph")
        render_legend()

        if not selected_node_types:
            st.info("Select at least one node type in the sidebar to display the graph.")
        else:
            subgraph = get_subgraph_for_query(
                active_graph,
                query=search_query,
                node_types=selected_node_types,
                max_nodes=max_nodes,
            )

            if subgraph.number_of_nodes() == 0:
                st.info("No graph nodes match the selected keyword and node types.")
            else:
                st.caption(
                    f"Displaying **{subgraph.number_of_nodes()}** nodes and "
                    f"**{subgraph.number_of_edges()}** edges "
                    f"(capped at {max_nodes} nodes)."
                )
                graph_html = build_pyvis_html(subgraph)
                components.html(graph_html, height=580, scrolling=False)

                st.divider()
                st.markdown("#### Explore Connected Studies by Entity")

                entity_options = sorted(
                    (
                        (
                            f"{attrs.get('label', node)} [{attrs.get('node_type', 'concept')}]",
                            node,
                        )
                        for node, attrs in subgraph.nodes(data=True)
                        if attrs.get("node_type") != "study"
                    ),
                    key=lambda item: item[0].lower(),
                )

                if not entity_options:
                    st.caption("Include non-study node types to inspect connected studies.")
                else:
                    label_to_node = {disp: nid for disp, nid in entity_options}
                    selected_display = st.selectbox(
                        "Select an entity",
                        options=[disp for disp, _ in entity_options],
                        index=0,
                    )
                    selected_node = label_to_node[selected_display]
                    connected_ids = get_related_studies(active_graph, selected_node)

                    if not connected_ids:
                        st.caption("No linked studies found for this entity.")
                    else:
                        st.write(f"**{len(connected_ids)}** connected study/studies:")
                        for sid in connected_ids:
                            st_rec = studies_by_id.get(sid.upper())
                            if not st_rec:
                                st.markdown(f"- **{sid}**")
                                continue
                            title = st_rec.get("title") or "Untitled study"
                            url = st_rec.get("url", "")
                            summary = _snippet(st_rec.get("summary", ""), 200)
                            link_md = f"[{sid}]({url})" if url else f"**{sid}**"
                            st.markdown(f"- {link_md} — **{title}**  \n  {summary}")

    # --- Tab 2: AI Summaries & Study Explorer ---
    with tab_studies:
        st.subheader(f"Study Explorer ({len(filtered_studies)} studies)")
        for idx, study in enumerate(filtered_studies):
            sid = str(study.get("id", "Unknown"))
            title = str(study.get("title") or "Untitled study")
            with st.expander(f"{sid} — {title}", expanded=(idx == 0)):
                render_badges(study)

                st.markdown("**AI Summary**")
                st.write(study.get("summary") or "No AI summary available.")

                takeaways = study.get("key_takeaways") or []
                if takeaways:
                    st.markdown("**Key Takeaways**")
                    for bullet in takeaways:
                        st.markdown(f"- {bullet}")

                triplets = study.get("triplets") or []
                if triplets:
                    st.markdown("**Extracted Knowledge Graph Triplets**")
                    trip_df = pd.DataFrame(
                        [
                            {
                                "Subject": t.get("subject", ""),
                                "Relation": t.get("relation", ""),
                                "Object": t.get("object", ""),
                            }
                            for t in triplets
                            if isinstance(t, dict)
                        ]
                    )
                    st.dataframe(trip_df, use_container_width=True, hide_index=True)

                url = study.get("url")
                if url:
                    st.link_button("Open on NASA OSDR", url)

    # --- Tab 3: Research Gaps & Insights ---
    with tab_gaps:
        st.subheader("Top 10 Most-Connected Entities")
        top_entities = stats.get("top_entities") or []
        if top_entities:
            top_df = pd.DataFrame(top_entities)[["label", "node_type", "degree", "centrality"]]
            chart_df = top_df.set_index("label")[["degree"]].rename(
                columns={"degree": "Connections (Degree)"}
            )
            st.bar_chart(chart_df, horizontal=True)
            st.dataframe(
                top_df.rename(
                    columns={
                        "label": "Entity",
                        "node_type": "Type",
                        "degree": "Degree",
                        "centrality": "Degree Centrality",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No entity statistics available for the current filter selection.")

        st.divider()
        st.subheader("Under-Researched Gaps (Organism × Factor)")
        st.caption(
            "Highlights prominent organism and experimental factor combinations with **0 studies** "
            "(`unexplored`) or **1 study** (`under_researched`). Pairs involving frequently studied "
            "organisms and factors are prioritized first as candidate opportunities for future research."
        )

        gaps = get_research_gaps(active_graph, filtered_studies)
        if not gaps:
            st.info("No under-researched organism × factor gaps detected in the current selection.")
        else:
            gaps_df = pd.DataFrame(
                [
                    {
                        "Organism": g["organism"],
                        "Factor": g["factor"],
                        "Gap Type": g["gap_type"].replace("_", " ").title(),
                        "Study Count": g["study_count"],
                        "Existing Studies": ", ".join(g["studies"]) if g["studies"] else "—",
                        "Interpretation": g["description"],
                    }
                    for g in gaps
                ]
            )
            st.dataframe(gaps_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
