"""
Persistent object storage and durable background ingestion job queue.

Stores uploaded documents on durable local/volume storage (or optional S3) and
tracks ingestion jobs in SQLite (with optional Redis queue dispatch) so uploads
can be processed asynchronously with tenant-isolated status polling.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Dict, List, Optional
import uuid

from ..utils import get_logger

logger = get_logger(__name__)


class ObjectStorage:
    """Stores uploaded document binaries durably on disk (with optional S3 mirror)."""

    def __init__(self, root_dir: Optional[str | Path] = None):
        self.root_dir = Path(root_dir or os.getenv("OBJECT_STORAGE_DIR", "artifacts/uploads"))
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.s3_bucket = os.getenv("S3_BUCKET", "").strip()

    @staticmethod
    def _safe_segment(value: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)
        return cleaned.strip("._") or "item"

    def save(
        self,
        tenant_id: str,
        owner_id: str,
        document_id: str,
        filename: str,
        content: bytes,
    ) -> Path:
        safe_tenant = self._safe_segment(tenant_id)
        safe_owner = self._safe_segment(owner_id)
        safe_doc = self._safe_segment(document_id)
        safe_name = self._safe_segment(Path(filename).name)

        target_dir = self.root_dir / safe_tenant / safe_owner / safe_doc
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / safe_name
        target_path.write_bytes(content)

        if self.s3_bucket:
            try:
                import boto3

                key = f"{safe_tenant}/{safe_owner}/{safe_doc}/{safe_name}"
                boto3.client("s3").put_object(Bucket=self.s3_bucket, Key=key, Body=content)
            except Exception as exc:
                logger.warning(f"Optional S3 mirror skipped: {exc}")

        return target_path


@dataclass
class IngestionJob:
    """Durable background ingestion job record."""

    job_id: str
    owner_id: str
    tenant_id: str
    status: str  # queued | running | completed | failed
    files: List[str]
    chunks_created: int = 0
    visual_assets_indexed: int = 0
    error_message: Optional[str] = None
    created_at: str = ""
    started_at: Optional[str] = None
    completed_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class IngestionJobManager:
    """SQLite-backed durable job registry with bounded background worker pool."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        storage: Optional[ObjectStorage] = None,
        max_workers: int = 2,
    ):
        resolved = db_path or os.getenv(
            "INGESTION_JOBS_DB_PATH", "artifacts/jobs/ingestion_jobs.db"
        )
        self.db_path = Path(resolved)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage = storage or ObjectStorage()
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ingest")
        self._redis = self._connect_redis()
        self._init_schema()

    @staticmethod
    def _connect_redis():
        host = os.getenv("REDIS_HOST", "").strip()
        if not host:
            return None
        try:
            import redis

            client = redis.Redis(
                host=host,
                port=int(os.getenv("REDIS_PORT", "6379")),
                password=os.getenv("REDIS_PASSWORD") or None,
                socket_connect_timeout=1,
                socket_timeout=1,
            )
            client.ping()
            return client
        except Exception:
            return None

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    job_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    files_json TEXT NOT NULL,
                    chunks_created INTEGER NOT NULL DEFAULT 0,
                    visual_assets_indexed INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT
                )
                """)
            self._conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_jobs_tenant_owner
                ON ingestion_jobs (tenant_id, owner_id, created_at DESC)
                """)
            self._conn.commit()

    def submit(
        self,
        owner_id: str,
        tenant_id: str,
        files: List[str],
        worker_fn: Callable[[], Dict[str, Any]],
    ) -> IngestionJob:
        """Persist a new job as queued and schedule background execution."""
        job_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        job = IngestionJob(
            job_id=job_id,
            owner_id=owner_id,
            tenant_id=tenant_id,
            status="queued",
            files=list(files),
            created_at=now,
        )

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO ingestion_jobs
                    (job_id, owner_id, tenant_id, status, files_json, created_at)
                VALUES (?, ?, ?, 'queued', ?, ?)
                """,
                (job_id, owner_id, tenant_id, json.dumps(files), now),
            )
            self._conn.commit()

        if self._redis is not None:
            try:
                self._redis.rpush("rag:ingest:queue", job_id)
            except Exception:
                pass

        self._executor.submit(self._run_job, job_id, worker_fn)
        return job

    def _run_job(self, job_id: str, worker_fn: Callable[[], Dict[str, Any]]) -> None:
        started_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "UPDATE ingestion_jobs SET status = 'running', started_at = ? WHERE job_id = ?",
                (started_at, job_id),
            )
            self._conn.commit()

        try:
            result = worker_fn() or {}
            completed_at = datetime.now(timezone.utc).isoformat()
            with self._lock:
                self._conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = 'completed',
                        chunks_created = ?,
                        visual_assets_indexed = ?,
                        completed_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        int(result.get("chunks_created", 0)),
                        int(result.get("visual_assets_indexed", 0)),
                        completed_at,
                        job_id,
                    ),
                )
                self._conn.commit()
        except Exception as exc:
            completed_at = datetime.now(timezone.utc).isoformat()
            logger.error(f"Background ingestion job {job_id} failed: {exc}")
            with self._lock:
                self._conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = 'failed',
                        error_message = ?,
                        completed_at = ?
                    WHERE job_id = ?
                    """,
                    (str(exc), completed_at, job_id),
                )
                self._conn.commit()

    def get_job(self, job_id: str, owner_id: str, tenant_id: str) -> Optional[IngestionJob]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM ingestion_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        if row["owner_id"] != owner_id or row["tenant_id"] != tenant_id:
            raise PermissionError("Ingestion job belongs to another user or tenant")
        return self._row_to_job(row)

    def list_jobs(self, owner_id: str, tenant_id: str) -> List[IngestionJob]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM ingestion_jobs
                WHERE owner_id = ? AND tenant_id = ?
                ORDER BY created_at DESC
                """,
                (owner_id, tenant_id),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> IngestionJob:
        return IngestionJob(
            job_id=row["job_id"],
            owner_id=row["owner_id"],
            tenant_id=row["tenant_id"],
            status=row["status"],
            files=json.loads(row["files_json"]),
            chunks_created=row["chunks_created"],
            visual_assets_indexed=row["visual_assets_indexed"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
        )

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None


_job_manager: Optional[IngestionJobManager] = None


def get_job_manager() -> IngestionJobManager:
    global _job_manager
    if _job_manager is None:
        _job_manager = IngestionJobManager()
    return _job_manager
