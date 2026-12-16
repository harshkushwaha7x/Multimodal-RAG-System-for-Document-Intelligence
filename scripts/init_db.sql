-- PostgreSQL Initialization Script for RAG System
-- Creates required extensions, tables, and MLflow database idempotently.

-- Enable extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Create document embeddings table without a hardcoded vector dimension so
-- PostgresVectorStore can bind the configured embedding dimension dynamically.
CREATE TABLE IF NOT EXISTS document_embeddings (
    id TEXT PRIMARY KEY,
    chunk_text TEXT NOT NULL,
    embedding vector,
    owner_id TEXT NOT NULL DEFAULT 'default',
    tenant_id TEXT NOT NULL DEFAULT 'default',
    document_id TEXT,
    metadata JSONB DEFAULT '{}',
    full_text_search tsvector GENERATED ALWAYS AS (
        to_tsvector('english', chunk_text)
    ) STORED,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create non-dimension-dependent indexes
CREATE INDEX IF NOT EXISTS idx_fts ON document_embeddings
    USING gin(full_text_search);

CREATE INDEX IF NOT EXISTS idx_metadata ON document_embeddings
    USING gin(metadata);

CREATE INDEX IF NOT EXISTS idx_embeddings_tenant_owner ON document_embeddings
    (tenant_id, owner_id);

CREATE INDEX IF NOT EXISTS idx_embeddings_document_id ON document_embeddings
    (document_id);

-- Create documents table
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    document_id TEXT,
    owner_id TEXT NOT NULL DEFAULT 'default',
    tenant_id TEXT NOT NULL DEFAULT 'default',
    filename TEXT NOT NULL,
    filepath TEXT NOT NULL,
    file_type TEXT,
    file_size BIGINT,
    page_count INTEGER,
    metadata JSONB DEFAULT '{}',
    processed_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_documents_tenant_owner ON documents
    (tenant_id, owner_id);

-- Create processing jobs table
CREATE TABLE IF NOT EXISTS processing_jobs (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id),
    owner_id TEXT NOT NULL DEFAULT 'default',
    tenant_id TEXT NOT NULL DEFAULT 'default',
    status TEXT DEFAULT 'pending',
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create evaluation results table
CREATE TABLE IF NOT EXISTS evaluation_results (
    id SERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    experiment_name TEXT,
    metrics JSONB NOT NULL,
    config JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create MLflow database idempotently (PostgreSQL does not support IF NOT EXISTS on CREATE DATABASE)
SELECT 'CREATE DATABASE mlflow'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'mlflow')\gexec

-- Grant permissions to rag_user if present
DO $$
BEGIN
    IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'rag_user') THEN
        GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO rag_user;
        GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO rag_user;
    END IF;
END $$;
