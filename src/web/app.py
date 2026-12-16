"""
Gradio Web UI for Multimodal RAG System.
Thin HTTP client that communicates exclusively with the FastAPI backend
and supports real-time SSE streaming and persistent conversation threads.
"""

from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Dict, Iterator, List, Optional, Tuple

import gradio as gr
import requests

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils import get_logger

logger = get_logger(__name__)

SUPPORTED_UPLOAD_EXTENSIONS = [".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"]
current_model = os.getenv("LLM_MODEL", "qwen2")


def get_api_base_url() -> str:
    """Return configured FastAPI backend URL."""
    return os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")


def _auth_headers(api_key: Optional[str] = None) -> Dict[str, str]:
    """Build authentication headers from explicit key or environment."""
    key = (api_key or "").strip() or os.getenv("RAG_API_KEY", "").strip()
    if not key:
        return {}
    if key.startswith("Bearer "):
        return {"Authorization": key}
    return {"X-API-Key": key}


def _extract_error(response: requests.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except Exception:
        pass
    return response.text or f"HTTP {response.status_code}"


def _format_sources(sources: List[dict]) -> str:
    if not sources:
        return ""
    lines = ["\n\n---\n**Sources:**"]
    for i, source in enumerate(sources[:5], 1):
        snippet = (source.get("text") or "")[:150].replace("\n", " ")
        label = source.get("source_file") or "document"
        if source.get("page"):
            label += f" (p.{source['page']})"
        visual_ref = source.get("page_image_path") or source.get("image_path")
        if visual_ref:
            label += f" [visual: `{Path(visual_ref).name}`]"
        lines.append(f"[{i}] **{label}**: {snippet}...")
    return "\n".join(lines)


def get_current_model() -> str:
    """Get the currently selected model name."""
    return current_model


def set_model(model_name: str, api_key: str = "", provider: str = "") -> str:
    """Initialize/switch the backend model and optional provider via FastAPI."""
    global current_model
    current_model = model_name

    params: Dict[str, str] = {"model": model_name}
    if provider and provider != "auto":
        params["provider"] = provider

    try:
        resp = requests.post(
            f"{get_api_base_url()}/initialize",
            params=params,
            headers=_auth_headers(api_key),
            timeout=60,
        )
        if resp.status_code == 200:
            data = resp.json()
            backend = data.get("backend", "vector store")
            prov = data.get("provider", "local")
            return f"[OK] {data.get('message', f'Model set to {model_name}')} ({backend}, {prov})"
        return f"[ERROR] Failed to set model: {_extract_error(resp)}"
    except requests.RequestException as exc:
        logger.warning(f"API unreachable while setting model: {exc}")
        return f"[OK] Selected {model_name} (API unreachable at {get_api_base_url()})"


def ingest_documents(files: List[object], api_key: str = "") -> str:
    """Upload PDFs and images to FastAPI for ingestion and shared indexing."""
    if not files:
        return "[ERROR] No files uploaded!"

    opened_handles = []
    multipart_files = []
    try:
        for file in files:
            file_path = Path(getattr(file, "name", str(file)))
            handle = open(file_path, "rb")
            opened_handles.append(handle)
            multipart_files.append(("files", (file_path.name, handle)))

        resp = requests.post(
            f"{get_api_base_url()}/ingest/upload",
            files=multipart_files,
            headers=_auth_headers(api_key),
            timeout=300,
        )
        if resp.status_code != 200:
            return f"[ERROR] Ingestion failed: {_extract_error(resp)}"

        data = resp.json()
        status = data.get("status", "success")
        chunks = data.get("chunks_created", 0)
        processed = ", ".join(data.get("files_processed", []))
        if status == "already_indexed":
            return f"[OK] Already indexed: {processed}"
        return f"[OK] Ingested {chunks} chunks from {processed}"
    except requests.RequestException as exc:
        logger.error(f"API request failed during ingestion: {exc}")
        return f"[ERROR] Could not reach FastAPI backend: {exc}"
    finally:
        for handle in opened_handles:
            handle.close()


def query_rag(
    message: str,
    history: List[Tuple[str, str]],
    top_k: int = 5,
    api_key: str = "",
) -> str:
    """Query the shared FastAPI RAG pipeline synchronously."""
    if not message or not message.strip():
        return "[ERROR] Please enter a question!"

    try:
        resp = requests.post(
            f"{get_api_base_url()}/query",
            json={"question": message, "top_k": int(top_k)},
            headers=_auth_headers(api_key),
            timeout=120,
        )
        if resp.status_code != 200:
            return f"[ERROR] {_extract_error(resp)}"

        data = resp.json()
        answer = data.get("answer", "")
        return answer + _format_sources(data.get("sources") or [])
    except requests.RequestException as exc:
        logger.error(f"API query failed: {exc}")
        return f"[ERROR] Could not reach FastAPI backend: {exc}"


def stream_query_rag(
    message: str,
    top_k: int = 5,
    api_key: str = "",
    use_agentic: bool = True,
    use_web_search: bool = False,
    thread_id: Optional[str] = None,
) -> Iterator[Tuple[str, str]]:
    """
    Stream partial answers and active thread_id from FastAPI SSE endpoints.

    Yields (partial_markdown, thread_id) tuples.
    """
    if not message or not message.strip():
        yield "[ERROR] Please enter a question!", thread_id or ""
        return

    endpoint = "/query/agentic/stream" if use_agentic else "/query/stream"
    payload: Dict = {"question": message, "top_k": int(top_k)}
    if use_agentic:
        payload["use_web_search"] = bool(use_web_search)
        if thread_id:
            payload["thread_id"] = thread_id

    active_thread = thread_id or ""
    buffer = ""
    sources: List[dict] = []
    tool_status: List[str] = []

    try:
        with requests.post(
            f"{get_api_base_url()}{endpoint}",
            json=payload,
            headers=_auth_headers(api_key),
            timeout=180,
            stream=True,
        ) as resp:
            if resp.status_code != 200:
                yield f"[ERROR] {_extract_error(resp)}", active_thread
                return

            current_event = "message"
            for raw_line in resp.iter_lines(decode_unicode=True):
                if raw_line is None:
                    continue
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                try:
                    data = json.loads(data_str)
                except ValueError:
                    continue

                if current_event == "thread":
                    active_thread = data.get("thread_id", active_thread)
                elif current_event == "tool_start":
                    tool_status.append(f"*Running `{data.get('tool', 'tool')}`...*")
                    yield "\n".join(tool_status), active_thread
                elif current_event == "tool_end":
                    tool_status.append(
                        f"*Completed `{data.get('tool', 'tool')}` ({data.get('status', 'ok')})*"
                    )
                elif current_event == "sources":
                    sources = data.get("sources") or []
                elif current_event == "token":
                    buffer += data.get("content", "")
                    yield buffer, active_thread
                elif current_event == "done":
                    active_thread = data.get("thread_id", active_thread)
                    final_answer = data.get("answer") or buffer
                    final_sources = data.get("sources") or sources
                    yield final_answer + _format_sources(final_sources), active_thread
                elif current_event == "error":
                    yield f"[ERROR] {data.get('detail', 'Streaming failed')}", active_thread
                    return
    except requests.RequestException as exc:
        logger.error(f"SSE streaming failed: {exc}")
        yield f"[ERROR] Could not reach FastAPI backend: {exc}", active_thread


def list_conversations(api_key: str = "") -> List[Tuple[str, str]]:
    """Fetch user-owned conversation threads as (label, thread_id) choices."""
    try:
        resp = requests.get(
            f"{get_api_base_url()}/conversations",
            headers=_auth_headers(api_key),
            timeout=15,
        )
        if resp.status_code != 200:
            return []
        threads = resp.json().get("conversations", [])
        return [
            (f"{t.get('title', 'Conversation')} ({t.get('message_count', 0)} msgs)", t["thread_id"])
            for t in threads
        ]
    except requests.RequestException:
        return []


def load_conversation_history(thread_id: str, api_key: str = "") -> List[Tuple[str, str]]:
    """Restore Gradio chat history tuples from a persisted FastAPI thread."""
    if not thread_id:
        return []
    try:
        resp = requests.get(
            f"{get_api_base_url()}/conversations/{thread_id}",
            headers=_auth_headers(api_key),
            timeout=15,
        )
        if resp.status_code != 200:
            return []
        messages = resp.json().get("messages", [])
        tuples: List[Tuple[str, str]] = []
        pending_user: Optional[str] = None
        for msg in messages:
            if msg.get("role") == "user":
                pending_user = msg.get("content", "")
            elif msg.get("role") == "assistant":
                tuples.append((pending_user or "", msg.get("content", "")))
                pending_user = None
        return tuples
    except requests.RequestException:
        return []


def query_visual_rag(query: str, top_k: int = 5, api_key: str = "") -> str:
    """Query the backend visual index (text-to-image / page retrieval)."""
    if not query or not query.strip():
        return "[ERROR] Please enter a visual search query!"
    try:
        resp = requests.post(
            f"{get_api_base_url()}/query/visual",
            json={"question": query, "top_k": int(top_k)},
            headers=_auth_headers(api_key),
            timeout=60,
        )
        if resp.status_code != 200:
            return f"[ERROR] {_extract_error(resp)}"
        rows = resp.json().get("results", [])
        if not rows:
            return "No matching visual pages or figures found."
        return "\n".join(
            f"- **{r.get('source_file', 'unknown')} (p.{r.get('page', '?')})** "
            f"[{r.get('content_type', 'visual')}, score={r.get('score', 0):.3f}]: "
            f"`{r.get('image_path', '')}`"
            for r in rows
        )
    except requests.RequestException as exc:
        return f"[ERROR] Could not reach FastAPI backend: {exc}"


def list_indexed_documents(api_key: str = "") -> str:
    """Fetch documents owned by the caller from FastAPI."""
    try:
        resp = requests.get(
            f"{get_api_base_url()}/documents",
            headers=_auth_headers(api_key),
            timeout=15,
        )
        if resp.status_code != 200:
            return f"[ERROR] {_extract_error(resp)}"
        docs = resp.json().get("documents", [])
        if not docs:
            return "No documents indexed yet."
        return "\n".join(
            f"- {doc.get('source_file', 'unknown')} (id={doc.get('document_id')}, chunks={doc.get('chunks', 0)})"
            for doc in docs
        )
    except requests.RequestException as exc:
        return f"[ERROR] Could not reach FastAPI backend: {exc}"


def load_existing_index(index_path: str, api_key: str = "") -> str:
    """Ask FastAPI to load an existing index from disk."""
    try:
        resp = requests.post(
            f"{get_api_base_url()}/ingest/load",
            json={"index_path": index_path},
            headers=_auth_headers(api_key),
            timeout=120,
        )
        if resp.status_code != 200:
            return f"[ERROR] {_extract_error(resp)}"
        data = resp.json()
        return (
            f"[OK] Loaded index from {data.get('index_path', index_path)} "
            f"({data.get('documents_count', 0)} chunks)"
        )
    except requests.RequestException as exc:
        return f"[ERROR] Could not reach FastAPI backend: {exc}"


def export_conversation(history: List[dict]) -> str:
    """Export conversation history to markdown."""
    if not history:
        return "No conversation to export."

    markdown = "# RAG Conversation Export\n\n"
    markdown += f"*Exported on: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n\n"
    markdown += "---\n\n"

    for msg in history:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        heading = "Question" if role == "user" else "Answer"
        markdown += f"## {heading}\n\n{content}\n\n---\n\n"

    return markdown


def save_export(history: List[dict]) -> str:
    """Save conversation export to file."""
    markdown = export_conversation(history)
    filename = f"rag_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    filepath = Path(tempfile.gettempdir()) / filename
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(markdown)
    return str(filepath)


def create_ui():
    """Create the Gradio interface with SSE streaming and persistent threads."""
    with gr.Blocks(title="Multimodal RAG System") as demo:
        thread_state = gr.State("")

        gr.Markdown("""
        # Multimodal RAG System
        ### Agentic Document Intelligence with Streaming & Persistent Memory
        """)

        with gr.Tab("Chat"):
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(label="Conversation", height=500)
                    msg = gr.Textbox(
                        label="Your Question",
                        placeholder="Ask a question about your documents...",
                        lines=2,
                    )
                    with gr.Row():
                        submit_btn = gr.Button("Send", variant="primary")
                        clear_btn = gr.Button("New Conversation")

                with gr.Column(scale=1):
                    gr.Markdown("### Settings")
                    api_key_input = gr.Textbox(
                        label="API Key / Bearer Token (optional)",
                        type="password",
                        placeholder="Uses RAG_API_KEY env if blank",
                    )
                    agentic_toggle = gr.Checkbox(
                        label="Use LangGraph ReAct Agent",
                        value=True,
                    )
                    web_toggle = gr.Checkbox(
                        label="Allow Web Search Tool",
                        value=False,
                    )
                    top_k = gr.Slider(
                        minimum=1, maximum=10, value=5, step=1, label="Number of Sources"
                    )
                    provider_select = gr.Dropdown(
                        choices=["auto", "groq", "openrouter", "openai", "ollama"],
                        value="auto",
                        label="LLM Provider",
                    )
                    model_select = gr.Dropdown(
                        choices=[
                            "llama-3.1-8b-instant",
                            "llama-3.3-70b-versatile",
                            "openai/gpt-4o-mini",
                            "qwen2",
                            "flan-t5",
                            "flan-t5-base",
                            "gemma2",
                            "phi3",
                        ],
                        value="qwen2",
                        allow_custom_value=True,
                        label="LLM Model",
                    )
                    apply_model_btn = gr.Button("Apply Provider / Model")
                    model_status = gr.Textbox(
                        label="Model Status",
                        interactive=False,
                        value=f"Backend: {get_api_base_url()}",
                    )
                    gr.Markdown("### Conversations")
                    thread_dropdown = gr.Dropdown(
                        choices=[],
                        label="Saved Threads",
                        interactive=True,
                    )
                    with gr.Row():
                        refresh_threads_btn = gr.Button("Refresh")
                        resume_thread_btn = gr.Button("Resume")

            def respond_stream(
                message,
                chat_history,
                top_k_val,
                api_key_val,
                use_agentic,
                use_web,
                active_thread,
            ):
                chat_history = list(chat_history or [])
                chat_history.append((message, ""))
                latest_thread = active_thread or ""
                for partial, tid in stream_query_rag(
                    message,
                    top_k=top_k_val,
                    api_key=api_key_val,
                    use_agentic=use_agentic,
                    use_web_search=use_web,
                    thread_id=latest_thread,
                ):
                    latest_thread = tid or latest_thread
                    chat_history[-1] = (message, partial)
                    yield "", chat_history, latest_thread

            def new_conversation():
                return [], ""

            def refresh_threads(api_key_val):
                return gr.Dropdown(choices=list_conversations(api_key_val))

            def resume_thread(selected_tid, api_key_val):
                history = load_conversation_history(selected_tid, api_key_val)
                return history, selected_tid or ""

            submit_btn.click(
                respond_stream,
                [
                    msg,
                    chatbot,
                    top_k,
                    api_key_input,
                    agentic_toggle,
                    web_toggle,
                    thread_state,
                ],
                [msg, chatbot, thread_state],
            )
            msg.submit(
                respond_stream,
                [
                    msg,
                    chatbot,
                    top_k,
                    api_key_input,
                    agentic_toggle,
                    web_toggle,
                    thread_state,
                ],
                [msg, chatbot, thread_state],
            )
            clear_btn.click(new_conversation, None, [chatbot, thread_state])
            apply_model_btn.click(
                set_model, [model_select, api_key_input, provider_select], [model_status]
            )
            refresh_threads_btn.click(refresh_threads, [api_key_input], [thread_dropdown])
            resume_thread_btn.click(
                resume_thread, [thread_dropdown, api_key_input], [chatbot, thread_state]
            )

        with gr.Tab("Documents"):
            gr.Markdown("### Upload PDFs or Images")
            gr.Markdown(
                f"*Uploads are indexed in the shared FastAPI backend ({get_api_base_url()})*"
            )

            file_upload = gr.File(
                label="Upload PDFs or Images",
                file_types=SUPPORTED_UPLOAD_EXTENSIONS,
                file_count="multiple",
            )
            upload_btn = gr.Button("Process Documents", variant="primary")
            upload_status = gr.Textbox(label="Upload Status", interactive=False)
            upload_btn.click(ingest_documents, [file_upload, api_key_input], [upload_status])

            refresh_docs_btn = gr.Button("Refresh Indexed Documents")
            docs_list = gr.Textbox(label="Your Indexed Documents", interactive=False, lines=5)
            refresh_docs_btn.click(list_indexed_documents, [api_key_input], [docs_list])

            gr.Markdown("---")
            gr.Markdown("### Visual Page & Figure Search (CLIP/SigLIP)")
            visual_query = gr.Textbox(
                label="Visual Search Query",
                placeholder="e.g., Find the chart that shows revenue growth...",
            )
            visual_btn = gr.Button("Search Visual Pages")
            visual_results = gr.Textbox(label="Visual Matches", interactive=False, lines=5)
            visual_btn.click(
                query_visual_rag, [visual_query, top_k, api_key_input], [visual_results]
            )

            gr.Markdown("---")
            gr.Markdown("### Or Load Existing FAISS Index (Admin)")
            index_path = gr.Textbox(
                label="Index Path",
                value="artifacts/index",
                placeholder="Path to saved FAISS index on API server",
            )
            load_btn = gr.Button("Load Index")
            load_status = gr.Textbox(label="Load Status", interactive=False)
            load_btn.click(load_existing_index, [index_path, api_key_input], [load_status])

        with gr.Tab("About"):
            gr.Markdown(f"""
            ## About This System

            This UI communicates with the shared **FastAPI** backend at `{get_api_base_url()}`.

            ### Features
            - **LLM-Driven LangGraph ReAct Agent** - Dynamic tool selection with persistent SQLite checkpoints
            - **Multi-Provider Inference** - Groq, OpenRouter, OpenAI-compatible, Ollama, and local HuggingFace
            - **SSE Token Streaming** - Live response streaming in Chat
            - **Tenant-Isolated Hybrid Search** - Combines dense vectors + BM25 per user
            """)

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
