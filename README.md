# NASA Bioscience Publications Dashboard

An interactive, CPU-friendly **Knowledge Graph and AI Summarization dashboard** built on public data from the [NASA Open Science Data Repository (OSDR)](https://osdr.nasa.gov/). It fetches NASA space-biology study metadata, uses the OpenAI-compatible **NVIDIA NIM** free-tier API to generate concise summaries and semantic triplets, builds a NetworkX Knowledge Graph, and serves everything through a **Streamlit + PyVis** web app.

---

## Key Features

- **Automated OSDR Ingestion (`src/fetch_nasa.py`)** — Fetches and normalizes public NASA OSDR study metadata into clean JSON with polite rate limiting, timeouts, and retry logic (no NASA API key required).
- **AI Summarization & Triplet Extraction (`src/nlp_pipeline.py`)** — Generates 2–3 sentence summaries, key takeaways, and 4–8 normalized `(subject, relation, object)` Knowledge Graph triplets per study using NVIDIA NIM (`meta/llama-3.1-8b-instruct`). Supports incremental saving and safe `--resume` restarts.
- **Knowledge Graph Engine (`src/graph_builder.py`)** — Combines structured metadata links (`studies_organism`, `exposed_to_factor`, `uses_assay`) with LLM-extracted triplets into a directed NetworkX graph, merges duplicate entity labels case-insensitively, calculates centrality, and detects under-researched `organism × factor` gaps.
- **Interactive Dashboard (`app.py`)** — Lightweight Streamlit + PyVis app featuring:
  - **KPI Summary Row**: Total studies, graph nodes, graph edges, and top connected entity.
  - **Tab 1 — Knowledge Graph Explorer**: Color-coded interactive PyVis graph with hover tooltips, sidebar filtering, and connected-study lookup by entity.
  - **Tab 2 — AI Summaries & Study Explorer**: Expandable study cards with metadata badges, AI summary, key takeaways, extracted triplet table, and direct NASA OSDR links.
  - **Tab 3 — Research Gaps & Insights**: Bar chart of the top 10 most-connected entities and a table of unexplored (`0` studies) or under-researched (`1` study) `organism × factor` combinations.

---

## Data Pipeline

```mermaid
flowchart LR
    A["NASA OSDR Public API"] --> B["src/fetch_nasa.py"]
    B --> C["data/nasa_studies.json"]
    C --> D["src/nlp_pipeline.py<br/>(NVIDIA NIM API)"]
    D --> E["data/processed_studies.json"]
    E --> F["src/graph_builder.py<br/>(NetworkX DiGraph)"]
    F --> G["app.py<br/>(Streamlit + PyVis)"]
```

---

## Project Structure

```text
NLP_PROJECT/
├── app.py                   # Streamlit + PyVis interactive dashboard
├── config.py                # Centralized config & .env loader
├── requirements.txt         # Minimal, CPU-only Python dependencies
├── .env.example             # Template for environment variables
├── .gitignore               # Ignores venv, .env, caches, and generated artifacts
├── data/
│   ├── nasa_studies.json        # Raw normalized NASA OSDR studies (generated)
│   └── processed_studies.json   # AI summaries & KG triplets (generated)
└── src/
    ├── __init__.py          # Package marker
    ├── fetch_nasa.py        # Phase 2: OSDR API fetcher & normalizer
    ├── nlp_pipeline.py      # Phase 3: NVIDIA NIM summarizer & triplet extractor
    └── graph_builder.py     # Phase 4: NetworkX Knowledge Graph builder & analytics
```

---

## Prerequisites

- **OS**: Ubuntu Linux (or macOS / Windows with minor venv activation differences).
- **Hardware**: CPU-only machine (no GPU required).
- **Python**: Python 3.10+ (3.11 or 3.12 recommended for smoothest wheel compatibility).
- **API Key**: A free-tier **NVIDIA NIM** API key (`nvapi-...`) from [build.nvidia.com](https://build.nvidia.com/) — only needed for Phase 3 (`src/nlp_pipeline.py`).

---

## Local Installation & Setup

Run the following commands step by step in your terminal.

### 1. Clone the repository and enter the project folder

```bash
git clone https://github.com/MOHAN2416/NLP_PROJECT.git NLP_PROJECT
cd NLP_PROJECT
```

| Command | One-liner explanation |
| :--- | :--- |
| `git clone https://github.com/MOHAN2416/NLP_PROJECT.git NLP_PROJECT` | Downloads a local copy of the project repository into a folder named `NLP_PROJECT`. |
| `cd NLP_PROJECT` | Changes your terminal's current working directory into the project folder. |

> If you already have the project folder locally, simply run `cd /path/to/NLP_PROJECT`.

### 2. Create and activate a Python virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

| Command | One-liner explanation |
| :--- | :--- |
| `python3 -m venv .venv` | Creates an isolated Python virtual environment in `.venv` so project packages don't conflict with system Python. |
| `source .venv/bin/activate` | Activates the `.venv` environment (on Windows PowerShell, use `.venv\Scripts\Activate.ps1`). |

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

| Command | One-liner explanation |
| :--- | :--- |
| `pip install --upgrade pip` | Updates the package installer to the latest version to avoid wheel/build issues. |
| `pip install -r requirements.txt` | Installs all lightweight, CPU-friendly libraries required by the pipeline and dashboard. |

### 4. Configure environment variables

```bash
cp .env.example .env
```

| Command | One-liner explanation |
| :--- | :--- |
| `cp .env.example .env` | Copies the template config file to `.env` where you place your secret API key. |

Open `.env` in any editor and replace `your_nvapi_key_here` with your real NVIDIA NIM key:

```env
NVIDIA_API_KEY=nvapi-your-actual-key
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=meta/llama-3.1-8b-instruct
NASA_OSDR_API_BASE=https://osdr.nasa.gov/osdr/data/osd
```

Verify configuration loads cleanly:

```bash
python3 -c "import config; config.validate_config(); print('Config OK:', config.NVIDIA_MODEL)"
```

- **One-liner explanation**: Imports `config.py` and confirms `NVIDIA_API_KEY` is set to a non-placeholder value.

---

## Steps to Run / Activate the Program

### Option A — Quick Start (if `data/processed_studies.json` already exists)

```bash
source .venv/bin/activate
streamlit run app.py
```

| Command | One-liner explanation |
| :--- | :--- |
| `source .venv/bin/activate` | Reactivates the project's virtual environment in a new terminal session. |
| `streamlit run app.py` | Starts the local web server and opens the interactive dashboard in your browser (default: `http://localhost:8501`). |

### Option B — Full Pipeline from Scratch

```bash
python3 -m src.fetch_nasa --limit 10
python3 -m src.nlp_pipeline --limit 5
python3 -m src.graph_builder
streamlit run app.py
```

| Command | One-liner explanation |
| :--- | :--- |
| `python3 -m src.fetch_nasa --limit 10` | Downloads and normalizes 10 public NASA OSDR studies into `data/nasa_studies.json` (no API key needed). |
| `python3 -m src.nlp_pipeline --limit 5` | Summarizes 5 pending studies and extracts Knowledge Graph triplets into `data/processed_studies.json` using NVIDIA NIM. |
| `python3 -m src.graph_builder` | Builds the NetworkX graph and prints node/edge counts, top 10 entities, and top 5 research gaps to verify the data. |
| `streamlit run app.py` | Launches the interactive Streamlit + PyVis dashboard in your browser. |

### Scaling Up to a Larger Dataset

```bash
python3 -m src.fetch_nasa --limit 200 --start-id 1
python3 -m src.nlp_pipeline --resume
```

| Command | One-liner explanation |
| :--- | :--- |
| `python3 -m src.fetch_nasa --limit 200 --start-id 1` | Fetches up to 200 studies starting from the first OSDR search result (or sequential OSD ID on fallback). |
| `python3 -m src.nlp_pipeline --resume` | Processes only studies not yet saved in `data/processed_studies.json`, preserving prior API progress. |

### Stopping & Deactivating

- Press `Ctrl + C` in the terminal to stop the Streamlit server.
- Run `deactivate` to exit the Python virtual environment.

---

## CLI Reference

| Script | Flag | Default | Description |
| :--- | :--- | :--- | :--- |
| `src/fetch_nasa.py` | `--limit` | `50` | Maximum number of valid studies to fetch. |
| `src/fetch_nasa.py` | `--start-id` | `1` | Starting 1-based pagination offset (or numeric OSD ID on meta fallback). |
| `src/nlp_pipeline.py` | `--limit` | `None` | Optional max number of pending studies to process in the current run. |
| `src/nlp_pipeline.py` | `--resume` / `--no-resume` | `True` | Skip already processed study IDs saved in `data/processed_studies.json`. |

---

## Troubleshooting

- **`ValueError: NVIDIA_API_KEY is not configured`**: Make sure you copied `.env.example` to `.env` and replaced `your_nvapi_key_here` with a real key.
- **Dashboard warns `processed_studies.json` is missing or empty**: Run `python3 -m src.fetch_nasa --limit 10` followed by `python3 -m src.nlp_pipeline --limit 5`.
- **Rate-limit / HTTP 429 warnings during NLP processing**: The script automatically paces requests (`1.6s` delay) and retries up to 3 times with exponential backoff. If interrupted, re-run `python3 -m src.nlp_pipeline --resume` to continue where it left off.
- **Package wheel errors on very new Python versions (e.g., 3.14)**: Create `.venv` with Python 3.11 or 3.12 instead (e.g., `python3.12 -m venv .venv`).
