# LangChain & Ollama

**Lokale LLM-Anwendungen mit Python bauen**

Workshop-Handout · Praxis & Projekt  
Lernziel: Ein eigener RAG-Chatbot auf dem eigenen Rechner  
Starkes Tool: 100 % lokal, 100 % offline-fähig, 0 € API-Kosten  
Technologie-Versionen: LangChain 1.x · langchain-ollama 1.x · Ollama v0.40.x · Python 3.11+  
Version 1.0 · Dezember 2026

## 1. Einführung & Lernziele

### Warum LangChain und Ollama?

LangChain ist das weltweit am weitesten verbreitete Open-Source-Framework zum Bauen von LLM-Anwendungen in Python. Ollama macht es trivial einfach, Open-Source-Modelle (Llama 3.x, Mistral, Qwen, Gemma …) lokal auf dem eigenen Rechner zu betreiben – ohne Cloud, ohne API-Schlüssel, ohne Datentransfer. Zusammen ergeben beide den idealen Stack für datenschutzhafte KI-Prototypen und Firmenprojekte.

### Lernziele des Workshops

- Die Kernkonzepte von LangChain (Models, Prompts, Chains, RAG, Agents) verstehen
- Ollama installieren, konfigurieren und Modelle verwalten
- Mit LCEL (LangChain Expression Language) eigene Pipelines bauen
- Ein echtes Projekt umsetzen: RAG-Chatbot „DocuMind“ für eigene Dokumente
- Agents & Tools: Das LLM-Antworten mit echten Funktionen/Rechnern ausstatten
- Typische Fehler verstehen und Performance-Tipps anwenden

Für wen ist dieser Workshop? Für Entwickler:innen mit Python-Grundkenntnissen. Vorkenntnisse in KI/ML sind hilfreich, aber nicht erforderlich. Hardware: 8 GB RAM Minimum, 16 GB+ empfohlen (GPU optional, beschleunigt stark).

### Architektur-Überblick

Unser Ziel-Stack sieht so aus: Ollama läuft als lokaler Server (Port 11434) und stellt Modell-Inferenzen bereit. LangChain orchestriert in der Python-App: Prompt-Vorlagen, Ausgabe-Parser, Retriever, Vektordatenbank und Chat-Memory. Die Python-App redet per HTTP mit Ollama – komplett lokal.

| Komponente | Rolle | Technologie |
|---|---|---|
| LLM-Server | Lädt Modelle, Inferenz auf CPU/GPU | Ollama v0.40.x |
| Orchestrierung | Chains, Prompts, Parser, RAG, Agents | LangChain 1.x (langchain-core) |
| Ollama-Anbindung | ChatOllama, OllamaEmbeddings | langchain-ollama 1.x |
| Vektor-Store | Persistente Embeddings, Ähnlichkeitssuche | Chroma |
| Interface | Chat-Frontend im Terminal | Python / Streamlit (optional) |

## 2. Setup & Installation

### Schritt 1: Ollama installieren

Ollama gibt es für Windows, macOS und Linux: ollama.com/download. Nach der Installation läuft der Ollama-Server automatisch als Hintergrunddienst auf http://localhost:11434.

**Listing 1 · Ollama installieren und Modelle laden**

```bash
# Linux (eine Zeile im Terminal):
curl -fsSL https://ollama.com/install.sh | sh

# Modelle herunterladen (ca. 2–5 GB je Modell, einmalig):
ollama pull llama3.1:8b        # Mainstream-Chat-Modell, gut balanciert (~4.7 GB)
ollama pull qwen2.5:3b         # Klein & schnell, gut für schwache Rechner (~2 GB)
ollama pull nomic-embed-text   # Embedding-Modell für RAG (~275 MB)

# Kontrolle:
ollama list                    # installierte Modelle anzeigen
ollama ps                      # aktuell geladene Modelle + RAM-Verbrauch
ollama run llama3.1:8b "Sag Hallo auf Deutsch"   # Schnelltest
```

### Schritt 2: Python-Projekt einrichten

Wir nutzen ein virtuelles Environment, um Abhängigkeiten sauber zu halten:

**Listing 2 · Python-Umgebung & Abhängigkeiten**

```bash
# Projektordner anlegen
mkdir workshop-langchain && cd workshop-langchain
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Pakete installieren (Versionen Stand Dezember 2026):
pip install langchain langchain-ollama langchain-text-splitters \
            langchain-chroma chromadb python-dotenv pypdf

# Prüfen:
pip list | grep langchain
# langchain-x.x  langchain-core-x.x  langchain-ollama-x.x
```

### Modellwahl nach Hardware

| Hardware | Empfohlenes Modell | RAM-Bedarf |
|---|---|---|
| 8 GB RAM, nur CPU | qwen2.5:3b oder llama3.2:3b | ~3–4 GB |
| 16 GB RAM, CPU/Mac M1–M3 | llama3.1:8b | ~6–8 GB |
| 32 GB RAM / GPU 8 GB+ VRAM | llama3.1:8b, mistral-small oder qwen2.5:14b | ~9–14 GB |

## 3. LangChain-Kernkonzepte in 10 Minuten

### 3.1 Das Fundament: Runnables & LCEL

Alles in modernem LangChain ist ein Runnable – ein Baustein mit der Methode invoke() (einzelner Aufruf) und stream() (Streaming). Runnables verbindet man mit dem Pipe-Operator | zu einer Chain. Das ist die LangChain Expression Language (LCEL). Beispiel:

**Listing 3 · Die erste LCEL-Chain**

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.1:8b", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Du bist ein knapper, präziser Assistent."),
    ("human", "{frage}"),
])

# Chain bauen – liest sich wie eine Pipeline:
chain = prompt | llm | StrOutputParser()

antwort = chain.invoke({"frage": "Was ist ein Embedding?"})
print(antwort)
```

Merksatz: prompt | llm | parser – dieses Muster taucht in fast jeder LangChain-Anwendung auf. LCEL liefert gratis: Streaming, Parallelität (RunnableParallel), Retry-Logik und Async-Support.

### 3.2 Chat-Modelle & Messages

ChatOllama ist die Ollama-Klasse für Chat-Modelle. Nachrichten haben Rollen: system (Verhalten), human (Nutzer), ai (Assistent). Wichtige Parameter: temperature (Kreativität 0–1), num_ctx (Kontextfenster, Standard oft nur 4096 – für RAG hochsetzen!), num_predict (max. Tokens).

**Listing 4 · ChatOllama & Message-Rollen**

```python
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

llm = ChatOllama(model="llama3.1:8b", temperature=0.7, num_ctx=8192)

result = llm.invoke([
    SystemMessage(content="Antworte auf Deutsch, maximal 3 Sätze."),
    HumanMessage(content="Erkläre RAG in einem Satz."),
])
print(result.content)        # Text
print(result.response_metadata)  # u. a. Token-Zähler
```

### 3.3 Strukturierte Ausgaben

LLM-Ausgaben sind roher Text – Apps brauchen aber JSON, Datenklassen oder Enums. LangChain erzwingt das per with_structured_output() (technisch: JSON-Schema / Tool-Calling via Ollama).

**Listing 5 · Pydantic-Objekte statt freiem Text**

```python
from pydantic import BaseModel
from langchain_ollama import ChatOllama

class Rezept(BaseModel):
    name: str
    zutaten: list[str]
    zeit_minuten: int

llm = ChatOllama(model="llama3.1:8b", temperature=0)
struktur = llm.with_structured_output(Rezept)

rezept = struktur.invoke("Ein schnelles Pasta-Gericht für 2 Personen.")
print(rezept.name, rezept.zutaten, rezept.zeit_minuten)
# -> z. B. 'Aglio e Olio' [...] 15
```

### 3.4 Prompt-Vorlagen

ChatPromptTemplate fasst System-Verhalten, Beispiele (Few-Shot) und Variablen zusammen. Faustregel: je kleiner das Modell, desto expliziter der Prompt.

**Listing 6 · Prompt-Template mit Variablen**

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "Du bist ein Senior-Python-Entwickler. Antworte kurz, mit Code."),
    ("human", "Aufgabe: {aufgabe}\nConstraints: {constraints}"),
])
# invoke({"aufgabe": ..., "constraints": ...})
```

## 4. Echtprojekt „DocuMind“ – RAG-Chatbot für eigene Dokumente

### 4.1 Was ist RAG – und warum?

Retrieval-Augmented Generation kombiniert zwei Welten: die Sprachkraft eines LLM mit dem aktuellen Wissen aus Ihren eigenen Dokumenten. Statt das Modell zu trainieren, holen wir bei jeder Frage die relevantesten Textabschnitte aus einer Vektordatenbank und stecken sie in den Prompt. Vorteile: kein Halluzinieren über Fakten, jederzeit aktualisierbar, 100 % lokal – perfekt für interne Wikis, Handbücher, Verträge.

### Pipeline im Überblick

Offline (Indexierung): PDF laden → in Chunks teilen → Embeddings berechnen → in Chroma speichern.

Online (Frage): Frage → Embedding → Top-k ähnliche Chunks → in Prompt → Antwort mit Quellen.

### 4.2 Projektstruktur

**Listing 7 · Aufbau des Beispielprojekts**

```text
documind/
├── .venv/
├── docs/               # Ihre PDFs/Texte (Wissensbasis)
│   └── handbuch.pdf
├── .env
├── ingest.py           # Indexierung: Dokumente → Chroma
├── rag_chain.py        # RAG-Chain + Quellen-Ausgabe
├── chat.py             # Interaktive Terminal-Chat-Schleife
└── requirements.txt
```

### 4.3 Schritt A: Dokumente indexieren (ingest.py)

**Listing 8 · ingest.py – komplette Indexierung**

```python
"""ingest.py — lädt PDFs aus docs/ und baut den Chroma-Index."""
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

DOCS = Path("docs")
DB_DIR = "db_chroma"

# 1) Embeddings: lokal über Ollama
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 2) Chunking: an Überschriften/Absätzen trennen, Überlappung behält Kontext
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

chunks = []
for pdf in DOCS.glob("*.pdf"):
    pages = PyPDFLoader(str(pdf)).load()          # jedes PDF -> Document-Objekte
    chunks += splitter.split_documents(pages)    # -> kleine, suchbare Stücke
    print(f"{pdf.name}: {len(pages)} Seiten verarbeitet")

# 3) Vektor-Store persistent anlegen
db = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
print(f"Fertig: {len(chunks)} Chunks in '{DB_DIR}' gespeichert.")
```

### 4.4 Schritt B: RAG-Chain bauen (rag_chain.py)

**Listing 9 · rag_chain.py – Retrieval, Prompt & Chain**

```python
"""rag_chain.py — RAG-Chain: Frage -> Retrieval -> Kontext -> Antwort."""
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

db = Chroma(
    persist_directory="db_chroma",
    embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
)

# Relevante Textstücke holen + Quellenangabe formatieren
def retrieve(frage: str):
    docs = db.similarity_search(frage, k=4)
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    quellen = sorted({f"{d.metadata.get('source','?')} (S. {d.metadata.get('page','?')})"
                      for d in docs})
    return {"context": context, "frage": frage, "quellen": quellen}

SYSTEM = """Du bist DocuMind, ein Assistent für interne Dokumente.
Antworte AUSSCHLIESSLICH mit Fakten aus dem folgenden Kontext.
Wenn die Antwort nicht im Kontext steht, sage ehrlich: 'Das steht nicht in den Dokumenten.'

KONTEXT:
{context}"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM), ("human", "{frage}"),
])

llm = ChatOllama(model="llama3.1:8b", temperature=0, num_ctx=8192)

rag_chain = (
    RunnableLambda(retrieve)
    | prompt
    | llm
    | StrOutputParser()
)

def ask(frage: str):
    docs_result_holder = retrieve(frage)  # Quellen separat für Ausgabe
    antwort = rag_chain.invoke(frage)
    return antwort, docs_result_holder["quellen"]
```

### 4.5 Schritt C: Interaktiver Chat (chat.py)

**Listing 10 · chat.py – interaktive Schleife**

```python
"""chat.py — Terminal-Chat mit Quellenangaben."""
from rag_chain import rag_chain, retrieve

print("DocuMind bereit. 'exit' beendet.\n")
while True:
    frage = input("Du: ").strip()
    if frage.lower() in {"exit", "quit", ""}:
        break
    retrieved = retrieve(frage)
    antwort = rag_chain.invoke(frage)
    print(f"\nDocuMind: {antwort}\n")
    print(f"Quellen: {', '.join(retrieved['quellen'])}\n" + "-"*60)
```

### 4.6 Ausführen & Testen

**Listing 11 · Start & Test des RAG-Bots**

```bash
# Terminal 1: Sicherstellen, dass Ollama läuft (startet i. d. R. automatisch)
ollama serve

# Terminal 2: Projekt starten
python ingest.py     # einmalig (bzw. nach Dokument-Änderungen)
python chat.py       # Fragen stellen!

# Beispiel-Fragen zum Testen:
# 'Was steht im Handbuch zu Urlaubsanspruch?'
# 'Zusammenfass die wichtigsten Punkte von Kapitel 2.'
```

Qualitäts-Check RAG: Stellen Sie eine Frage, deren Antwort nicht in den Dokumenten steht – der Bot muss ehrlich ablehnen. Wenn er halluziniert: k reduzieren (z. B. 3), chunk_size anpassen, oder das System-Prompt verschärfen.

## 5. Gesprächsgedächtnis (Chat-History)

Chat-Modelle sind zustandslos – der Verlauf muss mitgeschickt werden. In LangChain 1.x nutzt man dafür RunnableWithMessageHistory oder einfache Nachrichtenlisten. Für Produktion: Verlauf in Redis/DB speichern.

**Listing 12 · Session-basierter Chat-Verlauf**

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

store = {}  # session_id -> Verlauf
def get_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

chain_with_history = RunnableWithMessageHistory(
    chain, get_history, input_messages_key="frage",
    history_messages_key="history",
)
# Aufruf – dieselbe session_id = zusammenhängendes Gespräch:
chain_with_history.invoke(
    {"frage": "Mein Name ist Alex."},
    config={"configurable": {"session_id": "user-42"}},
)
```

## 6. Agents & Tools – das LLM handeln lassen

Ein Agent lässt das LLM selbst entscheiden, welche Werkzeuge (Python-Funktionen, APIs, Rechner) es wann nutzt – in einer Denkschleife bis das Problem gelöst ist. In LangChain 1.x: create_agent + @tool-Dekorator. Ollama-Modelle ab 8B können einfache Tools zuverlässig bedienen.

**Listing 13 · Agent mit eigenen Tools**

```python
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

@tool
def addiere(a: float, b: float) -> float:
    """Addiert zwei Zahlen."""
    return a + b

@tool
def heute_warm(tageszeit: str) -> bool:
    """Sagt, ob es gerade warm ist (Tageszeit: 'morgens'/'mittags'/'abends')."""
    return tageszeit == "mittags"

tools = [addiere, heute_warm]
llm = ChatOllama(model="llama3.1:8b", temperature=0)

agent = create_agent(llm, tools)
result = agent.invoke({"messages": [("user",
    "Ist es mittags warm? Und addiere 12,5 und 7,5.")]})
for m in result["messages"]:
    print(m.type, "->", getattr(m, "content", "")[:120])
```

## 7. Vom Prototyp zur App

Damit der Chatbot nutzbar wird, packen wir die Chain in einen kleinen Webservice. Zwei bewährte Wege:

| Weg | Geeignet für | Aufwand |
|---|---|---|
| Streamlit-Frontend | Demos, Fachabteilungen | niedrig |
| FastAPI-Endpunkt (POST /chat) | Integration in bestehende Apps | mittel |
| Docker-Container (app + Ollama) | Server-Betrieb, Skalierung | höher |

**Listing 14 · REST-API in 15 Zeilen**

```python
# Minimaler FastAPI-Endpunkt (api.py):
from fastapi import FastAPI
from pydantic import BaseModel
from rag_chain import rag_chain, retrieve

app = FastAPI(title="DocuMind API")

class Frage(BaseModel):
    text: str

@app.post("/chat")
def chat(f: Frage):
    quellen = retrieve(f.text)["quellen"]
    antwort = rag_chain.invoke(f.text)
    return {"antwort": antwort, "quellen": quellen}

# Start:  uvicorn api:app --reload
```

## 8. Troubleshooting & Performance

| Problem | Ursache | Lösung |
|---|---|---|
| Antwort sehr langsam (CPU) | Modell zu groß / num_ctx zu hoch | Kleineres Modell (3B), OLLAMA_NUM_PARALLEL=1, quantisiert (q4) |
| Connection refused auf 11434 | Ollama-Dienst läuft nicht | ollama serve manuell starten |
| RAG-Antworten falsch / halluziniert | Schlechte Chunks, k zu groß | chunk_size 800–1200, overlap 150–250, k=3–4, präzises Prompt |
| Antwort bricht mitten im Satz ab | num_predict zu klein | num_predict erhöhen (z. B. 1024) |
| Modell „vergisst“ Kontext | num_ctx zu klein, Text abgeschnitten | num_ctx=8192 setzen (RAM!) |
| Umlaute kaputt in PDFs | PDF-Extraktion | pypdf/PyPDFLoader nutzen, PDF prüfen |
| Chroma-Index leer | ingest.py nie gelaufen / falscher Pfad | python ingest.py, persist_directory prüfen |

### Performance-Tipps

- Modell im RAM halten: Ollama hält Modelle 5 Min. geladen (OLLAMA_KEEP_ALIVE, z. B. 30m)
- Streaming nutzen: chain.stream() macht die App subjektiv 3–5× schneller
- Kleines Modell für Klassifikation, großes nur fürs Schreiben: Router-Chain spart Zeit
- Embeddings sind billig: nomic-embed-text läuft auch auf schwacher CPU flott
- GPU: Nvidia-Treiber installieren → Ollama nutzt CUDA automatisch

## 9. Übungsaufgaben

| # | Aufgabe | Ziel |
|---|---|---|
| 1 | Quickstart: Listing 3 zum Laufen bringen, temperature variieren (0 / 0.7 / 1.2) und Ausgaben vergleichen. | Gefühl für Parameter |
| 2 | DocuMind mit eigenen 2–3 PDFs aufsetzen (z. B. Wikipedia-Artikel ausgedruckt). | RAG-Pipeline komplett |
| 3 | chunk_size von 500 bis 2000 variieren und 5 Testfragen bewerten. | Chunking-Intuition |
| 4 | Mit with_structured_output() aus Kundenmails Felder (Name, Anliegen, Dringlichkeit) extrahieren. | Strukturierte Ausgaben |
| 5 | Den Agenten aus Listing 13 um ein Tool wetter_mock(stadt) erweitern. | Agent/Tool-Bau |
| 6 | Chat-Verlauf (Kap. 5) in DocuMind integrieren, sodass Rückfragen möglich sind. | Multi-Turn-RAG |

## 10. Referenz & Weiterführendes

| Thema | Quelle |
|---|---|
| LangChain-Doku (Python) | docs.langchain.com/oss/python |
| Ollama-Integration in LangChain | docs.langchain.com/oss/python/integrations/chat/ollama |
| Ollama Download & Modelle | ollama.com · ollama.com/search |
| API-Referenz langchain-ollama | reference.langchain.com/python/langchain-ollama |
| Chroma Vector DB | docs.trychroma.com |
| Projekt-Code dieses Workshops | Beiliegendes ZIP: documind.zip |

Nächste Schritte nach dem Workshop: Re-Ranking (Cross-Encoder), Multi-Query-Retrieval, Evaluation mit RAGAS, LangGraph für komplexe Agent-Workflows, Multi-Modell-Setup (Router). Viel Erfolg beim Bauen!
