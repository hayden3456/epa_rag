# Title 40 CFR \u2014 Clean Air Act Tabular Review

AI-powered tabular review of the Code of Federal Regulations Title\u00a040 (Protection of Environment) using the [Isaacus](https://docs.isaacus.com) legal AI stack.

## What it does

- **Streams** the `hjconstas/title40` HuggingFace dataset (4.3\u202fm rows of raw CFR text)
- **Parses** rows into complete CFR sections using PART / Subpart / \u00a7 markers
- **Enriches** each section into an [ILGS knowledge graph](https://docs.isaacus.com/ilgs/introduction) via `kanon-2-enricher`
- **Indexes** each section with `kanon-2-embedder` + in-memory Qdrant
- **Serves** a modern tabular review UI where you can:
  - Browse, search, and filter all CFR sections by part / keyword
  - Add natural-language query columns (e.g. \u201cWhat emission limits are defined?\u201d)
  - Click any row to read the full annotated text with highlighted entities
  - See extracted persons, organizations, locations, and dates per section

## Quick start \u2014 Docker (recommended)

```bash
cp .env.example .env
# edit .env and set ISAACUS_API_KEY
docker compose up --build
```

Open **http://localhost:8000**

## Quick start \u2014 local

```bash
# Automated
chmod +x setup.sh && ./setup.sh

# Manual
cp .env.example .env        # then set ISAACUS_API_KEY
pip install -r requirements.txt
python run.py
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `ISAACUS_API_KEY` | **required** | Your Isaacus API key |
| `MAX_SECTIONS` | `200` | Max CFR sections to load and enrich |
| `PARTS_FILTER` | *(all)* | Comma-separated part numbers, e.g. `50,51,52,60` |
| `CACHE_DIR` | `./cache` | Disk cache for enriched ILGS documents |

**Tip:** Start with `MAX_SECTIONS=50` for a fast first run. Enriched documents are cached so restarts are instant.

To focus on core Clean Air Act standards:
```
PARTS_FILTER=50,51,52,60,61,63,68,70
```

## How it works

```
HuggingFace dataset (4.3M rows)
        |
        v
loader.py  \u2014 stream + group lines into CFR sections (PART/\u00a7 markers)
        |
        v
kanon-2-enricher  \u2014 build ILGS knowledge graph per section
        |              (persons, orgs, locations, dates, segments)
        v
cache/  \u2014 JSON cache to avoid re-enrichment on restart
        |
        v
kanon-2-embedder  \u2014 embed ILGS segments \u2192 Qdrant in-memory index
        |
        v
FastAPI server  \u2014 REST API + viewer.html
        |
        v
Browser  \u2014 tabular review, column queries, entity inspector
```

## Column query types

| Type | Model | Returns |
|---|---|---|
| **Span** | kanon-2-embedder | Most relevant text excerpt per section, with similarity score |
| **Entity** | kanon-answer-extractor | Extracted entities linked to your query |

## API endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Viewer UI |
| `GET /api/status` | Ingestion progress |
| `GET /api/docs` | List sections (supports `offset`, `limit`, `search`, `part`) |
| `GET /api/docs/{id}` | Full section with ILGS document |
| `POST /api/column-query` | Run a column query across selected sections |
| `DELETE /api/docs/{id}` | Remove a section |
