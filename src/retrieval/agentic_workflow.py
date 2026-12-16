"""
Agentic query workflow powered by LangGraph ReAct tool calling and checkpointing.

When a tool-capable chat model (via LLMProvider or explicit chat_model) is
available, the workflow runs a full StateGraph ReAct loop with bind_tools(),
ToolNode-compatible tool execution, tools_condition routing, max tool-call
safeguards, persistent checkpointing, and streaming events.

When no LLM/chat model is configured (e.g., offline unit tests), it falls back
to a small deterministic LangGraph/synchronous pipeline so local tests remain
self-contained.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import inspect
import json
from typing import Annotated, Any, Dict, Iterator, List, Optional, TypedDict
import uuid

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from .agent_tools import build_document_tools, web_search
from ..utils import get_logger

logger = get_logger(__name__)

DOCUMENT_ONLY_POLICY = (
    "You are an enterprise Document Intelligence agent. You MUST answer strictly "
    "from the user's uploaded documents using the provided document, table, image, "
    "comparison, summarization, and citation verification tools. Do NOT use external "
    "knowledge or fabricate citations. If the documents do not contain enough evidence, "
    "state clearly that there is insufficient evidence."
)

HYBRID_AGENT_POLICY = (
    "You are an enterprise Document Intelligence agent. Prefer the user's uploaded "
    "documents first using document, table, image, comparison, summarization, and "
    "citation verification tools. Use web search or webpage reading tools only when "
    "the question requires current or external information not present in the documents. "
    "Verify citations before presenting final claims."
)


class WorkflowState(TypedDict, total=False):
    question: str
    route: str
    retrieved: List[Any]
    web_results: List[Dict[str, str]]
    tool_calls_made: List[Dict[str, Any]]
    tool_call_count: int
    answer: str
    citations: List[Dict[str, Any]]
    trace_id: str
    thread_id: str
    model_used: str


class ReActAgentState(WorkflowState, total=False):
    messages: Annotated[List[BaseMessage], add_messages]


def _tools_condition(state: WorkflowState) -> str:
    """Route to 'tools' when the latest AIMessage requests tool calls, else END."""
    messages = state.get("messages") or []
    if not messages:
        return END
    last = messages[-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    if tool_calls:
        return "tools"
    return END


class SafeToolNode:
    """
    ToolNode-compatible executor for LangGraph 0.0.51+.

    Executes AIMessage.tool_calls with per-tool timeouts, structured error
    handling, and audit collection for retrieved documents and web results.
    """

    def __init__(self, tools: List[Any], timeout_seconds: float = 15.0):
        self.tools_by_name = {tool.name: tool for tool in tools}
        self.timeout_seconds = timeout_seconds

    def __call__(self, state: WorkflowState) -> Dict[str, Any]:
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        tool_calls = getattr(last, "tool_calls", None) or []

        tool_messages: List[ToolMessage] = []
        recorded_calls = list(state.get("tool_calls_made") or [])
        retrieved = list(state.get("retrieved") or [])
        web_results = list(state.get("web_results") or [])
        count = int(state.get("tool_call_count") or 0)

        for call in tool_calls:
            name = call.get("name", "")
            args = call.get("args") or {}
            call_id = call.get("id") or f"call_{uuid.uuid4().hex[:8]}"
            count += 1

            tool = self.tools_by_name.get(name)
            if tool is None:
                output_str = json.dumps({"error": f"Unknown tool: {name}"})
                tool_messages.append(
                    ToolMessage(content=output_str, name=name, tool_call_id=call_id)
                )
                recorded_calls.append({"tool": name, "args": args, "status": "error"})
                continue

            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(tool.invoke, args)
                    raw_output = future.result(timeout=self.timeout_seconds)
                output_str = raw_output if isinstance(raw_output, str) else json.dumps(raw_output)
                status = "ok"
            except FutureTimeoutError:
                output_str = json.dumps(
                    {"error": f"Tool '{name}' timed out after {self.timeout_seconds}s"}
                )
                status = "timeout"
            except Exception as exc:
                output_str = json.dumps({"error": f"Tool '{name}' failed: {exc}"})
                status = "error"

            self._collect_artifacts(name, output_str, retrieved, web_results)
            recorded_calls.append({"tool": name, "args": args, "status": status})
            tool_messages.append(ToolMessage(content=output_str, name=name, tool_call_id=call_id))

        return {
            "messages": tool_messages,
            "tool_calls_made": recorded_calls,
            "tool_call_count": count,
            "retrieved": retrieved,
            "web_results": web_results,
        }

    @staticmethod
    def _collect_artifacts(
        tool_name: str,
        output_str: str,
        retrieved: List[Any],
        web_results: List[Dict[str, str]],
    ) -> None:
        try:
            payload = json.loads(output_str)
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        for key in ("results", "tables", "images"):
            if isinstance(payload.get(key), list):
                retrieved.extend(payload[key])
        if isinstance(payload.get("chunks"), list):
            retrieved.extend(payload["chunks"])
        if isinstance(payload.get("web_results"), list):
            web_results.extend(payload["web_results"])
        if tool_name == "read_webpage" and payload.get("content"):
            web_results.append(
                {
                    "title": payload.get("url", ""),
                    "url": payload.get("url", ""),
                    "content": payload.get("content", ""),
                }
            )


class AgenticRAGWorkflow:
    """
    LangGraph ReAct agent workflow for Document Intelligence.

    Uses LLM tool calling (bind_tools + SafeToolNode/ToolNode + tools_condition)
    when a chat model or LLMProvider is available, and supports persistent
    LangGraph checkpointing plus token/event streaming.
    """

    def __init__(
        self,
        retriever=None,
        answer_fn=None,
        enable_web_search: bool = False,
        filter_metadata: Optional[Dict[str, Any]] = None,
        chat_model: Any = None,
        llm_provider: Any = None,
        vector_store: Any = None,
        checkpointer: Any = None,
        max_tool_calls: int = 6,
        tool_timeout_seconds: float = 15.0,
        visual_retriever: Any = None,
    ):
        self.retriever = retriever
        self.answer_fn = answer_fn
        self.enable_web_search = enable_web_search
        self.filter_metadata = filter_metadata
        self.llm_provider = llm_provider
        self.vector_store = vector_store
        self.visual_retriever = visual_retriever
        self.checkpointer = checkpointer
        self.max_tool_calls = max_tool_calls
        self.tool_timeout_seconds = tool_timeout_seconds

        self.chat_model = chat_model
        if self.chat_model is None and self.llm_provider is not None:
            try:
                self.chat_model = self.llm_provider.get_chat_model()
            except Exception as exc:
                logger.warning(f"Could not initialize chat model from provider: {exc}")

        self.tools = build_document_tools(
            retriever=self.retriever,
            vector_store=self.vector_store,
            filter_metadata=self.filter_metadata,
            enable_web_search=self.enable_web_search,
            web_search_fn=web_search,
            visual_retriever=self.visual_retriever,
        )
        self.is_react = self.chat_model is not None and hasattr(self.chat_model, "bind_tools")
        self._bound_chat_model = self.chat_model.bind_tools(self.tools) if self.is_react else None
        self.graph = self._build_graph()

    def _system_prompt(self) -> str:
        return HYBRID_AGENT_POLICY if self.enable_web_search else DOCUMENT_ONLY_POLICY

    def _agent_node(self, state: ReActAgentState) -> Dict[str, Any]:
        messages = list(state.get("messages") or [])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=self._system_prompt()), *messages]

        tool_count = int(state.get("tool_call_count") or 0)
        if tool_count >= self.max_tool_calls:
            # Force final synthesis without further tool calls once budget is exhausted.
            limit_note = SystemMessage(
                content="Tool call limit reached. Provide your best grounded final answer now."
            )
            response = self.chat_model.invoke([*messages, limit_note])
            if hasattr(response, "tool_calls"):
                response = AIMessage(content=str(getattr(response, "content", "")))
        else:
            response = self._bound_chat_model.invoke(messages)

        text = str(getattr(response, "content", "") or "")
        return {
            "messages": [response],
            "answer": text,
            "route": "react",
            "model_used": getattr(self.chat_model, "model_name", None)
            or getattr(self.chat_model, "model", None)
            or getattr(self.llm_provider, "model", "chat_model"),
        }

    # --- Fallback deterministic nodes when no chat model is configured ---
    def _route(self, state: WorkflowState) -> WorkflowState:
        q = state["question"].lower()
        current = ("latest", "today", "current", "news", "recent", "price", "weather")
        current_intent = any(x in q for x in current) or q.startswith(("who is", "what happened"))
        state["route"] = "web" if self.enable_web_search and current_intent else "documents"
        return state

    def _retrieve(self, state: WorkflowState) -> WorkflowState:
        if not self.retriever:
            state["retrieved"] = []
            return state
        params = inspect.signature(self.retriever.retrieve).parameters
        if "filter_metadata" in params and self.filter_metadata is not None:
            state["retrieved"] = (
                self.retriever.retrieve(state["question"], filter_metadata=self.filter_metadata)
                or []
            )
        else:
            state["retrieved"] = self.retriever.retrieve(state["question"]) or []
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
        if self.is_react:
            graph = StateGraph(ReActAgentState)
            tool_node = SafeToolNode(self.tools, timeout_seconds=self.tool_timeout_seconds)
            graph.add_node("agent", self._agent_node)
            graph.add_node("tools", tool_node)
            graph.set_entry_point("agent")
            graph.add_conditional_edges(
                "agent",
                lambda s: (
                    END
                    if int(s.get("tool_call_count") or 0) >= self.max_tool_calls
                    else _tools_condition(s)
                ),
                {"tools": "tools", END: END},
            )
            graph.add_edge("tools", "agent")
            return graph.compile(checkpointer=self.checkpointer)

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
        return graph.compile(checkpointer=self.checkpointer)

    def _initial_state(self, question: str, thread_id: Optional[str] = None) -> WorkflowState:
        tid = thread_id or str(uuid.uuid4())
        if self.is_react:
            return {
                "question": question,
                "messages": [HumanMessage(content=question)],
                "tool_call_count": 0,
                "tool_calls_made": [],
                "retrieved": [],
                "web_results": [],
                "thread_id": tid,
            }
        return {"question": question, "thread_id": tid}

    def _run_config(self, thread_id: Optional[str]) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {"recursion_limit": max(10, self.max_tool_calls * 3 + 4)}
        if self.checkpointer is not None:
            cfg["configurable"] = {"thread_id": thread_id or str(uuid.uuid4())}
        return cfg

    def invoke(self, question: str, thread_id: Optional[str] = None) -> WorkflowState:
        """Execute the LangGraph workflow synchronously and return final state."""
        tid = thread_id or str(uuid.uuid4())
        state = self._initial_state(question, thread_id=tid)
        if self.graph:
            result = self.graph.invoke(state, config=self._run_config(tid))
            result.setdefault("thread_id", tid)
            return result
        state = self._route(state)
        state = self._retrieve(state) if state["route"] == "documents" else self._search(state)
        return self._answer(state)

    def stream(self, question: str, thread_id: Optional[str] = None) -> Iterator[Dict[str, Any]]:
        """Stream structured tool execution and answer token events."""
        tid = thread_id or str(uuid.uuid4())
        state = self._initial_state(question, thread_id=tid)
        run_cfg = self._run_config(tid)

        if not self.graph:
            final_state = self.invoke(question, thread_id=tid)
            answer = final_state.get("answer", "")
            for word in answer.split(" "):
                if word:
                    yield {"type": "token", "content": word + " "}
            yield {"type": "done", "state": final_state}
            return

        if not self.is_react:
            final_state = self.graph.invoke(state, config=run_cfg)
            answer = final_state.get("answer", "")
            for word in answer.split(" "):
                if word:
                    yield {"type": "token", "content": word + " "}
            yield {"type": "done", "state": final_state}
            return

        final_answer = ""
        tool_calls_made: List[Dict[str, Any]] = []
        retrieved: List[Any] = []
        web_results: List[Dict[str, str]] = []
        model_used = ""

        for update in self.graph.stream(state, config=run_cfg):
            if isinstance(update, dict):
                if "agent" in update:
                    agent_out = update["agent"]
                    model_used = agent_out.get("model_used", model_used)
                    msgs = agent_out.get("messages") or []
                    last_msg = msgs[-1] if msgs else None
                    pending_calls = getattr(last_msg, "tool_calls", None) or []
                    for tc in pending_calls:
                        yield {
                            "type": "tool_start",
                            "tool": tc.get("name", ""),
                            "args": tc.get("args", {}),
                        }
                    if not pending_calls and agent_out.get("answer"):
                        final_answer = agent_out["answer"]
                if "tools" in update:
                    tools_out = update["tools"]
                    new_calls = tools_out.get("tool_calls_made") or []
                    for tc in new_calls[len(tool_calls_made) :]:
                        yield {
                            "type": "tool_end",
                            "tool": tc.get("tool", ""),
                            "status": tc.get("status", "ok"),
                        }
                    tool_calls_made = list(new_calls)
                    retrieved = list(tools_out.get("retrieved") or retrieved)
                    web_results = list(tools_out.get("web_results") or web_results)

        if final_answer:
            for chunk in _chunk_for_sse(final_answer):
                yield {"type": "token", "content": chunk}

        yield {
            "type": "done",
            "state": {
                "question": question,
                "route": "react",
                "answer": final_answer,
                "tool_calls_made": tool_calls_made,
                "retrieved": retrieved,
                "web_results": web_results,
                "thread_id": tid,
                "model_used": model_used,
            },
        }


def _chunk_for_sse(text: str, words_per_chunk: int = 4) -> List[str]:
    words = text.split(" ")
    chunks = []
    for idx in range(0, len(words), words_per_chunk):
        piece = " ".join(words[idx : idx + words_per_chunk])
        if idx + words_per_chunk < len(words):
            piece += " "
        chunks.append(piece)
    return chunks
