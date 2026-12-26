Geplante Struktur:
1. Titel & Kurzbeschreibung – DocuMind als lokaler RAG-Chatbot für PDFs.
2. Features – inkrementelles Ingest mit Manifest, Chroma-Vektorspeicher, Ollama-Embeddings, Antworten mit Quellenangaben, CLI-Ingest.
3. Voraussetzungen – Python ≥3.14, uv, laufendes Ollama.
4. Installation – uv sync sowie ollama pull nomic-embed-text und ollama pull llama3.2:3b.
5. Verwendung – python ingest.py (einmalig bzw. nach Änderungen), python chat.py, Beispiel-Fragen.
6. Ingest-Optionen – --docs-dir, --db-dir, --manifest, --chunk-size, --chunk-overlap, --batch-size, --embedding-model, --force.
7. Projektstruktur – kurze Übersicht über ingest.py, rag_chain.py, chat.py, docs/, db_chroma/, manifest.json.
8. Funktionsweise – kurze Pipeline: PDF laden → Chunking → Embeddings → Chroma → Ähnlichkeitssuche → Prompt → Antwort.
9. Hinweise – .env/db_chroma//manifest.json sind generiert bzw. ignoriert; Modellwechsel in rag_chain.py anpassbar.