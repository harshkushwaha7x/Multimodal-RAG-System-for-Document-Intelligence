"""
Persistent conversation memory and LangGraph checkpointing.

Provides durable SQLite checkpointing (surviving application restarts) alongside
strictly user/tenant-owned conversation metadata and message history.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Optional
import uuid

from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class ConversationRecord:
    """Metadata for a persisted user conversation thread."""

    thread_id: str
    owner_id: str
    tenant_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "owner_id": self.owner_id,
            "tenant_id": self.tenant_id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "message_count": self.message_count,
        }


class ConversationManager:
    """
    Manages persistent LangGraph checkpoints and user-owned conversation threads.
    """

    def __init__(self, db_path: Optional[str | Path] = None):
        resolved = db_path or os.getenv(
            "CHECKPOINT_DB_PATH", "artifacts/checkpoints/conversations.db"
        )
        self.db_path = Path(resolved)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self.checkpointer = self._init_checkpointer()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    thread_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    message_count INTEGER NOT NULL DEFAULT 0
                )
                """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversations_owner
                ON conversations (tenant_id, owner_id, updated_at DESC)
                """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (thread_id) REFERENCES conversations(thread_id) ON DELETE CASCADE
                )
                """)
            self._conn.commit()

    def _init_checkpointer(self):
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver

            saver = SqliteSaver(self._conn)
            if hasattr(saver, "setup"):
                saver.setup()
            return saver
        except Exception as exc:
            logger.warning(f"SqliteSaver unavailable ({exc}), falling back to MemorySaver")
            from langgraph.checkpoint.memory import MemorySaver

            return MemorySaver()

    def ensure_thread(
        self,
        owner_id: str,
        tenant_id: str,
        thread_id: Optional[str] = None,
        title: Optional[str] = None,
    ) -> str:
        """Return an owned thread_id (creating it if new; rejecting cross-tenant access)."""
        tid = (thread_id or "").strip() or str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        with self._lock:
            row = self._conn.execute(
                "SELECT owner_id, tenant_id FROM conversations WHERE thread_id = ?",
                (tid,),
            ).fetchone()
            if row is not None:
                if row["owner_id"] != owner_id or row["tenant_id"] != tenant_id:
                    raise PermissionError("Conversation belongs to another user or tenant")
                return tid

            self._conn.execute(
                """
                INSERT INTO conversations
                    (thread_id, owner_id, tenant_id, title, created_at, updated_at, message_count)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (tid, owner_id, tenant_id, (title or "New Conversation")[:120], now, now),
            )
            self._conn.commit()
        return tid

    def record_turn(
        self,
        thread_id: str,
        owner_id: str,
        tenant_id: str,
        question: str,
        answer: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist a user+assistant exchange and refresh thread metadata."""
        self.ensure_thread(owner_id, tenant_id, thread_id=thread_id, title=question[:80])
        now = datetime.now(timezone.utc).isoformat()
        meta_json = json.dumps(metadata or {}, default=str)

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conversation_messages (thread_id, role, content, metadata, created_at)
                VALUES (?, 'user', ?, '{}', ?)
                """,
                (thread_id, question, now),
            )
            self._conn.execute(
                """
                INSERT INTO conversation_messages (thread_id, role, content, metadata, created_at)
                VALUES (?, 'assistant', ?, ?, ?)
                """,
                (thread_id, answer, meta_json, now),
            )
            self._conn.execute(
                """
                UPDATE conversations
                SET updated_at = ?,
                    message_count = message_count + 2,
                    title = CASE WHEN message_count = 0 THEN ? ELSE title END
                WHERE thread_id = ?
                """,
                (now, question[:80], thread_id),
            )
            self._conn.commit()

    def list_threads(self, owner_id: str, tenant_id: str) -> List[ConversationRecord]:
        """List conversations owned by the given user and tenant."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT thread_id, owner_id, tenant_id, title, created_at, updated_at, message_count
                FROM conversations
                WHERE owner_id = ? AND tenant_id = ?
                ORDER BY updated_at DESC
                """,
                (owner_id, tenant_id),
            ).fetchall()
        return [
            ConversationRecord(
                thread_id=r["thread_id"],
                owner_id=r["owner_id"],
                tenant_id=r["tenant_id"],
                title=r["title"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                message_count=r["message_count"],
            )
            for r in rows
        ]

    def get_messages(
        self, thread_id: str, owner_id: str, tenant_id: str
    ) -> Optional[List[Dict[str, Any]]]:
        """Return persisted messages for an owned thread, or None if not found."""
        with self._lock:
            row = self._conn.execute(
                "SELECT owner_id, tenant_id FROM conversations WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is None:
                return None
            if row["owner_id"] != owner_id or row["tenant_id"] != tenant_id:
                raise PermissionError("Conversation belongs to another user or tenant")

            rows = self._conn.execute(
                """
                SELECT role, content, metadata, created_at
                FROM conversation_messages
                WHERE thread_id = ?
                ORDER BY id ASC
                """,
                (thread_id,),
            ).fetchall()

        return [
            {
                "role": r["role"],
                "content": r["content"],
                "metadata": json.loads(r["metadata"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_thread(self, thread_id: str, owner_id: str, tenant_id: str) -> bool:
        """Delete an owned conversation and its checkpoints."""
        with self._lock:
            row = self._conn.execute(
                "SELECT owner_id, tenant_id FROM conversations WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is None:
                return False
            if row["owner_id"] != owner_id or row["tenant_id"] != tenant_id:
                raise PermissionError("Conversation belongs to another user or tenant")

            self._conn.execute(
                "DELETE FROM conversation_messages WHERE thread_id = ?", (thread_id,)
            )
            self._conn.execute("DELETE FROM conversations WHERE thread_id = ?", (thread_id,))
            for table in ("checkpoints", "writes"):
                exists = self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)
                ).fetchone()
                if exists:
                    self._conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))
            self._conn.commit()
        return True

    def close(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None


_conversation_manager: Optional[ConversationManager] = None


def get_conversation_manager() -> ConversationManager:
    """Return the global persistent ConversationManager instance."""
    global _conversation_manager
    if _conversation_manager is None:
        _conversation_manager = ConversationManager()
    return _conversation_manager
