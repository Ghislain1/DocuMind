#  chat.py    - Interaktive Terminal-Chat-Schleife

"""chat.py — Terminal-Chat mit Quellenangaben."""

from rag_chain import RagChain


def execute(rag_chain: RagChain, frage: str):
    antwort, quellen = rag_chain.ask(frage)
    print(f"\nDocuMind: {antwort}\n")
    print(f"Quellen: {', '.join(quellen)}\n" + "-" * 60)


if "__main__" == __name__:
    print("DocuMind bereit. 'exit' beendet.\n")
    rag_chain = RagChain()
    rag_chain.initialize_chain()
    while True:
        frage = input("Du: ").strip()
        if frage.lower() in {"exit", "quit", ""}:
            break
        execute(rag_chain=rag_chain, frage=frage)
