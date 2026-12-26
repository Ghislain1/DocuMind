from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel


def die_erste_LCEL_Chain():
    # Template vorbereiten mit 2 items aus from_messages
    prompt = ChatPromptTemplate.from_messages(
        [("system", "Du bist ein knapper, preziser Assistent"), ("human", "{frage}")]
    )
    # Model erstellen
    llm = ChatOllama(model="qwen3:1.7b", temperature=0)

    # Chain bauem mit Pipe Operator
    chain = prompt | llm | StrOutputParser()  # LangChain Expression Language (LCEL)

    result = chain.invoke({"frage": "Erklaere  in einen Satz was Python?"})
    print(result)


# 3.2 Chat Model & Message-Rolle
def chat_model_message_rolle():
    msgs = [
        SystemMessage(content="Antworte auf Deutsch und Macimal 3 Saetze"),
        HumanMessage(content="Erkläre BIAS in einer Satz"),
    ]

    llm2 = ChatOllama(model="qwen3:1.7b", temperature=0.3)
    result = llm2.invoke(msgs)
    print(result.content)  # Text
    # print(result.response_metadata)  # u. a. Token-Zähler


# Listing 6 · Prompt-Template mit Variablen
def prompt_template_mit_variablen():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Du bist ein Senior-Python-Entwickler. Antworte kurz, mit Code.",
            ),
            ("human", "Aufgabe: {aufgabe}\nConstraints: {constraints}"),
        ]
    )
    llm3 = ChatOllama(model="qwen3:1.7b", temperature=0.1)

    result3 = llm3.invoke(
        {
            "aufgabe": "Wie viel Token hast Du verwendet um mich zu beantworten",
            "constraints": "mit erklaerun mit jder  Sequenz",
        }
    )
    print(result3.content)


# prompt_template_mit_variablen()


# 3.3 Strukturierte Ausgaben
class Rezept(BaseModel):
    name: str
    zutaten: list[str]
    zeit_minuten: int


def strukturierte_ausgaben():
    llm3 = ChatOllama(model="qwen3:1.7b", temperature=0.3)
    struktur = llm3.with_structured_output(Rezept)  # output von model must strukturiert
    result = struktur.invoke(
        "Gib ein schnelles Pasta-Gericht für 2 Personen."
    )  # Pydantic-Objekte statt freiem Text
    print(f"\n name = {result.name}")
    print(f"\n zutaten = {result.zutaten}")
    print(f"\n zeit = {result.zeit_minuten}")
