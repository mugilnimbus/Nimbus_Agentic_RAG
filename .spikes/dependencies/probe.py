from flashrank import Ranker
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, TokenTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from typing_extensions import TypedDict


class State(TypedDict):
    value: int


def step(state: State) -> State:
    return {"value": state["value"] + 1}


class Rewrite(BaseModel):
    query: str


graph = StateGraph(State)
graph.add_node("step", step)
graph.add_edge(START, "step")
graph.add_edge("step", END)
print(graph.compile().invoke({"value": 1}))
print(ChatOpenAI, OpenAIEmbeddings, Ranker, BM25Retriever, Document, MarkdownHeaderTextSplitter, TokenTextSplitter, Rewrite)
