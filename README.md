# DocuMind

Lokaler RAG-Chatbot für PDFs: Dokumente werden inkrementell in einen Chroma-Vektorspeicher indexiert und per Ollama beantwortet – mit Quellenangaben.

## Getting Started (Entwickler)

### Voraussetzungen

- Python ≥ 3.14
- [uv](https://docs.astral.sh/uv/)
- Laufendes [Ollama](https://ollama.com/) (Standard: `http://localhost:11434`)

### Setup

```bash
# 1. Abhängigkeiten installieren
uv sync

# 2. Ollama-Modelle laden
ollama pull nomic-embed-text
ollama pull llama3.2:3b

# 3. Ollama starten (falls nicht als Dienst aktiv)
ollama serve
```

### Index aufbauen

PDFs in `docs/` ablegen und den Index inkrementell synchronisieren:

```bash
uv run python ingest.py
```

Nach Änderungen an PDFs reicht ein erneuter Aufruf – nur neue, geänderte oder entfernte Dateien werden verarbeitet. Ein kompletter Neuaufbau ist mit `--force` möglich.

### Chat starten

```bash
uv run python chat.py
```

Beispiel:

```text
Du: Wie funktioniert die inkrementelle Indexierung?
DocuMind: ...
Quellen: docs/handout.pdf (S. 3)
```

`exit`, `quit` oder Enter beendet den Chat.

### Wichtige Ingest-Optionen

```bash
uv run python ingest.py \
  --docs-dir docs \
  --db-dir db_chroma \
  --manifest manifest.json \
  --chunk-size 1000 \
  --chunk-overlap 200 \
  --batch-size 64 \
  --embedding-model nomic-embed-text \
  --force
```

### Hinweise

- `db_chroma/`, `manifest.json` und `.env` sind generierte bzw. lokale Dateien und werden nicht versioniert.
- Das Antwortmodell wird in `rag_chain.py` konfiguriert (`ChatOllama(model="llama3.2:3b", ...)`), das Embedding-Modell in `ingest.py` bzw. `rag_chain.py`.
- Vor dem Chat muss mindestens einmal `ingest.py` gelaufen sein.

## Geplante Struktur:
1. Titel & Kurzbeschreibung – DocuMind als lokaler RAG-Chatbot für PDFs.
2. Features – inkrementelles Ingest mit Manifest, Chroma-Vektorspeicher, Ollama-Embeddings, Antworten mit Quellenangaben, CLI-Ingest.
3. Voraussetzungen – Python ≥3.14, uv, laufendes Ollama.
4. Installation – uv sync sowie ollama pull nomic-embed-text und ollama pull llama3.2:3b.
5. Verwendung – python ingest.py (einmalig bzw. nach Änderungen), python chat.py, Beispiel-Fragen.
6. Ingest-Optionen – --docs-dir, --db-dir, --manifest, --chunk-size, --chunk-overlap, --batch-size, --embedding-model, --force.
7. Projektstruktur – kurze Übersicht über ingest.py, rag_chain.py, chat.py, docs/, db_chroma/, manifest.json.
8. Funktionsweise – kurze Pipeline: PDF laden → Chunking → Embeddings → Chroma → Ähnlichkeitssuche → Prompt → Antwort.
9. Hinweise – .env/db_chroma//manifest.json sind generiert bzw. ignoriert; Modellwechsel in rag_chain.py anpassbar.