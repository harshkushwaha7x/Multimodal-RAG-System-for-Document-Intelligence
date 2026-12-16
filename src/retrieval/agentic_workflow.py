"""Agentic query workflow with retrieval, routing, and optional web search.

The workflow is deliberately provider-neutral.  LangGraph is used when installed;
the small synchronous fallback keeps local tests and offline deployments usable.
"""

from typing import Any, Dict, List, TypedDict
from html import unescape
import os
import re
import requests


class WorkflowState(TypedDict, total=False):
    question: str
    route: str
    retrieved: List[Any]
    web_results: List[Dict[str, str]]
    answer: str
    trace_id: str


def _readable_text(html: str) -> str:
    """Remove markup/navigation noise before web content reaches generation."""
    text = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", html, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    return re.sub(r"\s+", " ", text).strip()[:1200]


def web_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Search the web through DuckDuckGo's public endpoint (no key required)."""
    if os.getenv("RAG_ENABLE_WEB_SEARCH", "true").lower() in {"0", "false", "no"}:
        return []
    try:
        response = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json"},
            timeout=float(os.getenv("WEB_SEARCH_TIMEOUT_SECONDS", "4")),
        )
        response.raise_for_status()
        data = response.json()
        rows = []
        for item in data.get("RelatedTopics", []):
            if isinstance(item, dict) and item.get("Text"):
                url = item.get("FirstURL", "")
                content = ""
                if url:
                    try:
                        page = requests.get(url, timeout=3)
                        page.raise_for_status()
                        content = _readable_text(page.text)
                    except requests.RequestException:
                        content = ""
                rows.append({"title": item.get("Text", ""), "url": url, "content": content})
            if len(rows) >= max_results:
                break
        return rows
    except Exception:
        return []


class AgenticRAGWorkflow:
    """Routes document questions to retrieval and current/open questions to web search."""

    def __init__(self, retriever=None, answer_fn=None, enable_web_search: bool = False):
        self.retriever = retriever
        self.answer_fn = answer_fn
        self.enable_web_search = enable_web_search
        self.graph = self._build_graph()

    def _route(self, state: WorkflowState) -> WorkflowState:
        q = state["question"].lower()
        current = ("latest", "today", "current", "news", "recent", "price", "weather")
        # Deterministic local classifier: current-information intent plus an
        # explicit web provider setting is required for web routing.
        current_intent = any(x in q for x in current) or q.startswith(("who is", "what happened"))
        state["route"] = "web" if self.enable_web_search and current_intent else "documents"
        return state

    def _retrieve(self, state: WorkflowState) -> WorkflowState:
        state["retrieved"] = (
            (self.retriever.retrieve(state["question"]) or []) if self.retriever else []
        )
        return state

    def _search(self, state: WorkflowState) -> WorkflowState:
        state["web_results"] = web_search(state["question"]) or []
        return state

    def _answer(self, state: WorkflowState) -> WorkflowState:
        if self.answer_fn:
            state["answer"] = self.answer_fn(state)
        else:
            docs = [getattr(x, "document", x).text for x in (state.get("retrieved") or [])]
            web = [
                f"{item.get('content') or item.get('title', '')}\nSource: {item.get('url', '')}"
                for item in (state.get("web_results") or [])
                if item.get("content") or item.get("title")
            ]
            state["answer"] = (
                "\n".join(docs + web) or "I don't have enough information to answer this question."
            )
        return state

    def _build_graph(self):
        try:
            from langgraph.graph import END, StateGraph

            graph = StateGraph(WorkflowState)
            graph.add_node("route_question", self._route)
            graph.add_node("retrieve", self._retrieve)
            graph.add_node("web_search", self._search)
            graph.add_node("generate_answer", self._answer)
            graph.set_entry_point("route_question")
            graph.add_conditional_edges(
                "route_question",
                lambda s: s.get("route"),
                {"documents": "retrieve", "web": "web_search"},
            )
            graph.add_edge("retrieve", "generate_answer")
            graph.add_edge("web_search", "generate_answer")
            graph.add_edge("generate_answer", END)
            return graph.compile()
        except ImportError:
            return None

    def invoke(self, question: str) -> WorkflowState:
        state: WorkflowState = {"question": question}
        if self.graph:
            return self.graph.invoke(state)
        state = self._route(state)
        state = self._retrieve(state) if state["route"] == "documents" else self._search(state)
        return self._answer(state)
