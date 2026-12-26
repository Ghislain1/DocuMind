from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama, OllamaEmbeddings


class RagChain:
    def __init__(
        self, embedding_model: str = "nomic-embed-text", db_dir: str = "db_chroma"
    ):
        self.db = Chroma(
            persist_directory=db_dir,
            embedding_function=OllamaEmbeddings(model=embedding_model),
        )

    def initialize_chain(self):
        SYSTEM = """Du bist DocuMind, ein Assistent für interne Dokumente.
Antworte AUSSCHLIESSLICH mit Fakten aus dem folgenden Kontext.
Wenn die Antwort nicht im Kontext steht, sage ehrlich: 'Das steht nicht in den Dokumenten.'

KONTEXT:
{context}"""

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM),
                ("human", "{frage}"),
            ]
        )

        llm = ChatOllama(model="llama3.2:3b", temperature=0, num_ctx=8192)
        self.answer_chain = prompt | llm | StrOutputParser()
        self.rag_chain = RunnableLambda(self.retrieve) | self.answer_chain

    # Relevante Textstücke holen + Quellenangabe formatieren
    def retrieve(self, frage: str):
        docs = self.db.similarity_search(frage, k=4)
        context = "\n\n---\n\n".join(d.page_content for d in docs)
        quellen = sorted(
            {
                f"{d.metadata.get('source', '?')} (S. {d.metadata.get('page', '?')})"
                for d in docs
            }
        )
        return {"context": context, "frage": frage, "quellen": quellen}

    def ask(self, frage: str):
        retrieved = self.retrieve(frage)
        antwort = self.answer_chain.invoke(retrieved)
        return antwort, retrieved["quellen"]
