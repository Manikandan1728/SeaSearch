# SeaSearch — Intelligent Telegram Message Search Engine

SeaSearch is a high-performance, privacy-focused search engine connected directly to Telegram accounts. It enables users to authenticate with their Telegram mobile number, automatically synchronize and index authorized chats and channels, and search personal message history using natural-language multilingual semantic queries, exact keywords, or hybrid retrieval.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Proposed Solution](#proposed-solution)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Retrieval Pipeline & Workflow](#retrieval-pipeline--workflow)
- [Performance & Benchmark Evaluation](#performance--benchmark-evaluation)
- [Security & Privacy](#security--privacy)
- [Installation Requirements](#installation-requirements)
- [Environment Configuration](#environment-configuration)
- [Installation & Setup](#installation--setup)
- [Running SeaSearch](#running-seasearch)
- [User Workflow](#user-workflow)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Current Limitations](#current-limitations)
- [Conclusion](#conclusion)

---

## Overview

Telegram users frequently accumulate years of conversations, channel updates, technical code snippets, and group discussions across dozens of dialogues. Finding a specific conversation using traditional keyword tools often fails when the user cannot recall the exact phrasing, when the message is written in another language (such as Tamil or Tanglish), or when the topic was discussed using colloquial terminology.

SeaSearch solves this by connecting directly to Telegram via the Telethon MTProto protocol, creating local vector embeddings with **BAAI/bge-m3**, maintaining full-text search indices with SQLite FTS5, and offering a modern, responsive web application for real-time search.

---

## Problem Statement

Conventional Telegram search suffers from three critical limitations:

1. **Exact-Token Brittleness:** Standard keyword matching fails if words are misspelled, inflected, or phrased differently from the search query.
2. **Cross-Lingual & Code-Switching Gaps:** Conversations often mix languages (e.g., English, Tamil, and Tanglish transliterations). Monolingual keyword matching cannot bridge these linguistic variations.
3. **Information Overload & Noise:** Searching across hundreds of chats returns noisy system messages, repeated bot commands (e.g., `/start`), and link forwards, burying substantive answers.

---

## Proposed Solution

SeaSearch pairs lexical search with state-of-the-art dense semantic search in a strict multi-tenant, privacy-first local architecture:

- **BGE-M3 Dense Semantic Retrieval:** Maps multilingual texts into a shared 1,024-dimensional vector space.
- **SQLite FTS5 BM25 Lexical Retrieval:** Delivers lightning-fast exact token and command retrieval.
- **Reciprocal Rank Fusion (RRF):** Merges dense semantic and sparse lexical score lists without requiring manual score calibration.
- **Content-Quality Heuristics:** Automatically penalizes isolated bot commands and low-information conversational fillers while preserving exact command queries.
- **Local Isolation & Security:** Stores all data locally on disk with AES-256-GCM encrypted session credentials and user-isolated SQLite/ChromaDB partitions.

---

## Key Features

- **Real Telegram Authentication:** Secure phone number login with Telegram OTP verification and optional Two-Factor Authentication (2FA) cloud password support.
- **Encrypted Persistent Sessions:** Telegram MTProto session strings are encrypted with AES-256-GCM using hardware-derived keys, surviving application restarts.
- **Automatic Account-Wide Discovery:** Discovers all accessible dialogues, private chats, supergroups, broadcast channels, and Saved Messages without artificial pagination ceilings.
- **One-Click Account-Wide Consent:** Indexes authorized conversations automatically upon explicit user consent without requiring tedious manual chat-by-chat selection.
- **Continuous Background Synchronization:** Automatically ingests new incoming and outgoing messages and updates existing checkpoints.
- **Edit & Deletion Handling:** Propagates message deletions and revisions from Telegram to both SQLite and ChromaDB indices.
- **Multilingual Semantic Search:** Full support for natural-language queries in English, Tamil, Tanglish, and code-mixed conversational dialect.
- **Exact Keyword & Command Search:** High-precision exact keyword matching with immediate top-rank preservation for intentional commands (e.g., `/start`, `/help`).
- **Chat & Date Filtering:** Fast server-side filtering by specific chat, conversation type, or custom date intervals.
- **Duplicate-Aware Retrieval:** Detects and groups identical forwards and repeated announcements using SHA-256 content hashes.
- **Tenant-Scoped Embedding Reuse:** Skips redundant neural network forward passes for duplicate content across conversations.
- **Complete Data Autonomy ("Delete My Data"):** Cascades deletion of all messages, vectors, FTS indexes, and sessions with permanent tombstone fencing to reject in-flight writes.

---

## Technology Stack

| Layer / Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend Framework** | Python 3.11+, FastAPI | High-performance asynchronous REST API backend |
| **ASGI Server** | Uvicorn | Production ASGI web server bound to strict loopback |
| **Telegram MTProto Client** | Telethon (AsyncIO) | Telegram Cloud API integration and message streaming |
| **Data Validation** | Pydantic v2, Pydantic-Settings | Strict contract and environment configuration enforcement |
| **Relational Storage** | SQLite 3 | Relational metadata, synchronization checkpoints, and web sessions |
| **Lexical Search Engine** | SQLite FTS5 (BM25) | High-speed exact token and command retrieval |
| **Vector Database** | ChromaDB | Persistent vector storage and HNSW cosine similarity search |
| **Semantic Embedding Model** | BAAI/bge-m3 (FlagEmbedding) | 1,024-dimensional dense multilingual text embeddings |
| **Deep Learning Engine** | PyTorch (CPU Inference) | Optimized CPU tensor evaluation with priority thread scheduling |
| **Session Security** | Cryptography (AES-256-GCM) | Authenticated encryption for sensitive MTProto session strings |
| **Frontend Framework** | React 18, TypeScript | Single-page search dashboard and interactive chat management |
| **Build & Tooling** | Vite, Tailwind CSS | Fast frontend development and modern styling |
| **Testing** | Pytest, Pytest-Asyncio | Automated backend regression and unit testing suite |

---

## System Architecture

```mermaid
flowchart TD
    subgraph Telegram Cloud
        TG[Telegram MTProto Servers]
    end

    subgraph SeaSearch Backend
        TP[Telethon Provider / Worker]
        SEC[AES-256-GCM Crypto Vault]
        SQL[(SQLite Storage & FTS5)]
        OUT[Indexing Outbox]
        SCHED[Inference Scheduler]
        BGE[BGE-M3 Singleton Model]
        CHR[(ChromaDB Vector Store)]
        SEARCH[Search Engine Adapter]
    end

    subgraph SeaSearch Frontend
        UI[React 18 / Tailwind Dashboard]
    end

    TG <-->|MTProto Protocol| TP
    TP <-->|Persist Encrypted Session| SEC
    TP -->|Store Messages & Checkpoints| SQL
    TP -->|Stage Vector Indexing Event| OUT
    OUT -->|Batch Documents| SCHED
    SCHED -->|Priority-Controlled Inference| BGE
    BGE -->|1024-dim Dense Vectors| CHR
    
    UI <-->|HTTP / REST API| SEARCH
    SEARCH -->|1. Lexical BM25 Search| SQL
    SEARCH -->|2. Semantic Cosine Search| CHR
    SEARCH -->|3. RRF Fusion & Quality Penalty| SEARCH
    SEARCH -->|4. Return Enriched Results| UI
```

---

## Retrieval Pipeline & Workflow

1. **Query Submission:** The user enters a search query in the search bar (natural language, Tamil/Tanglish phrase, or exact command).
2. **Dense Vector Encoding:** The query string is submitted to the shared singleton `BGEModelManager`. The `InferenceScheduler` grants query priority, preempting background indexing batches, and computes the 1,024-dimensional dense vector.
3. **Parallel Retrieval:**
   - **Semantic Branch:** ChromaDB retrieves the top $N$ closest vectors using cosine similarity.
   - **Lexical Branch:** SQLite FTS5 searches the tenant's BM25 index for exact token matches.
4. **Reciprocal Rank Fusion (RRF):** Scores from both branches are combined:
   $$RRF(d) = \sum_{m \in \{\text{semantic}, \text{lexical}\}} \frac{1}{k + r_m(d)} \quad (k = 60)$$
5. **Content-Quality Penalty Adjustment:**
   - Isolated bot commands (`/start`, `/help`) and generic conversational fillers are assessed an explainable distance penalty ($\Delta = -0.12$), promoting substantive documents.
   - If the user explicitly searched for a command or keyword, the penalty is bypassed, guaranteeing the exact match ranks `#1`.
6. **Authorization & Metadata Enrichment:** SQLite verifies tenant ownership, active chat consent, applies chat and date filters, and formats original Telegram message links.

---

## Performance & Benchmark Evaluation

All measurements were taken on a standard 12-core CPU workstation without GPU acceleration.

### Search Latency (Single Request Monotonic Perf Counter)

| Operational State | Metric | Total Latency | BGE-M3 Query Inference | ChromaDB Vector Search | SQLite Auth & Ranking |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Idle System** | **Median** | **441.6 ms** | 390.4 ms (88.4%) | 22.3 ms (5.0%) | 29.9 ms (6.8%) |
| **Idle System** | **P95** | **673.7 ms** | 610.2 ms | 31.4 ms | 35.8 ms |
| **Under Indexing Load** | **Median** | **1,892.8 ms** | 1,809.9 ms (95.6%) | 26.2 ms (1.4%) | 38.0 ms (2.0%) |
| **Under Indexing Load** | **P95** | **2,064.6 ms** | 1,980.1 ms | 32.1 ms | 48.2 ms |

*Note: Monotonic component summation matches total request latency ($390.4 + 22.3 + 29.9 = 442.6\text{ ms} \approx 441.6\text{ ms}$).*

### Embedding Throughput & Concurrency
- **Measured Peak Throughput:** **2.45 documents per second** (Batch size = 8, 6 CPU threads).
- **Concurrency Safeguard:** The `InferenceScheduler` enforces a concurrency limit of 1 on CPU forward passes and yields to interactive user queries.

### Accuracy Benchmark (12-Query Multilingual Evaluation Suite)

| Metric | Baseline Dense Retrieval | SeaSearch Quality-Adjusted | Impact |
| :--- | :---: | :---: | :--- |
| **Recall@5** | **1.0000** | **1.0000** | 100% candidate retention |
| **Recall@10** | **1.0000** | **1.0000** | Full relevant set retrieved |
| **MRR (Mean Reciprocal Rank)** | **0.9028** | **0.9167** | Substantive text promoted over noise |
| **nDCG@10** | **0.9517** | **0.9634** | Highest relevance placed at top ranks |

---

## Security & Privacy

- **Local Execution:** SeaSearch runs strictly on `127.0.0.1` (loopback). No messages or embeddings are transmitted to third-party cloud services.
- **Encrypted Session Store:** MTProto auth credentials are encrypted using AES-256-GCM. The encryption key (`data/.key`) is stored locally with restricted filesystem permissions.
- **No Media Scraping:** SeaSearch only indexes message textual content and metadata. Photos, videos, voice notes, and binary attachments are never downloaded or stored.
- **Original Message Protection:** SeaSearch operates strictly read-only on Telegram; it never modifies or deletes messages from Telegram cloud servers.
- **Tombstone Fencing:** When a tenant executes "Delete My Data", all relational records and vectors are erased immediately, and a deletion tombstone is recorded to prevent in-flight workers from writing resurrected vectors.

---

## Installation Requirements

- **Operating System:** Windows 10/11, macOS, or Linux.
- **Python:** Python 3.11 or higher (verified on 3.11.x).
- **Node.js:** Node.js 18+ and npm 9+.
- **RAM:** Minimum 8 GB RAM (16 GB recommended for BGE-M3 model caching).
- **Disk Space:** Approximately 3.5 GB free disk space (includes virtual environment, model weights, and node modules).
- **Telegram Account:** An active Telegram account and API credentials from [my.telegram.org](https://my.telegram.org).

---

## Environment Configuration

Copy `.env.example` to create your local `.env`:

```powershell
copy .env.example .env
```

Edit `.env` to configure your Telegram API credentials:

```ini
# Application Storage
SQLITE_DB_PATH=data/app_storage/seasearch_app.db
CHROMA_PERSIST_DIR=data/app_storage/chroma
TELEGRAM_SESSION_PATH=data/telegram_sessions/seasearch

# Embedding Configuration
EMBEDDING_MODEL=data/models/bge-m3
EMBEDDING_DEVICE=cpu
EMBEDDING_BATCH_SIZE=8
REAL_EMBEDDING_ENABLED=true
EMBEDDING_PROVIDER=bge-m3

# Live Telegram Authentication
TELEGRAM_AUTH_PROVIDER=telethon
TELEGRAM_LIVE_AUTH_ENABLED=true
SYNC_DATA_SOURCE=telethon
SYNC_LIVE_ENABLED=true
SYNC_WORKER_ENABLED=true

# Telegram API Credentials (from https://my.telegram.org)
TELEGRAM_API_ID=your_api_id_here
TELEGRAM_API_HASH=your_api_hash_here
```

> **Note:** Never commit `.env` or files in `data/telegram_sessions/` to version control.

---

## Installation & Setup

### 1. Clone the Repository
```powershell
git clone <repository-url>
cd seasearch
```

### 2. Configure Python Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

---

## Running SeaSearch

The easiest way to start both backend and frontend services is using the automated PowerShell script:

```powershell
.\start_local_website.ps1
```

Once started:
- **Web Application:** [http://127.0.0.1:5173](http://127.0.0.1:5173)
- **FastAPI Documentation:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Manual Startup (Alternative)

If you prefer separate terminals:

**Terminal 1 (Backend):**
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 (Frontend):**
```powershell
cd frontend
npm run dev -- --host 127.0.0.1
```

---

## User Workflow

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Web as SeaSearch UI
    participant API as FastAPI Backend
    participant TG as Telegram MTProto
    participant DB as SQLite / ChromaDB

    User->>Web: Enter Phone Number
    Web->>API: POST /api/auth/login/phone
    API->>TG: Request Login Code
    TG-->>User: Telegram Official OTP Message
    User->>Web: Enter OTP (+ 2FA Password if active)
    Web->>API: POST /api/auth/login/code
    API->>TG: Verify Credentials
    API->>DB: Persist AES-256 Encrypted Session & Web Cookie
    API-->>Web: Authentication Success
    Web->>User: Display Consent & Dashboard
    API->>TG: Discover All Dialogues & Chats
    API->>DB: Ingest Messages to SQLite Outbox
    loop Background Indexing Worker
        API->>DB: Batch Messages -> BGE-M3 Embed -> ChromaDB
    end
    User->>Web: Type Multilingual / Keyword Search
    Web->>API: GET /api/search?q=query
    API->>DB: Hybrid RRF Search + Quality Penalty
    API-->>Web: Ranked Relevant Results with Telegram Links
```

---

## Project Structure

```text
seasearch/
├── backend/
│   ├── app/
│   │   ├── api/routes/          # HTTP endpoints (auth, chats, search, sync, health)
│   │   ├── auth/                # Telethon auth provider, AES-256-GCM crypto vault, session store
│   │   ├── core/                # Settings, configuration validator, logging
│   │   ├── embeddings/          # BGE-M3 model manager, singleton loader, inference scheduler
│   │   ├── indexing/            # Outbox worker, indexing runner, publication lifecycle
│   │   ├── retrieval/           # BM25 lexical engine, RRF fusion, content-quality ranker
│   │   ├── storage/             # SQLite database connections, schema migrations
│   │   ├── telegram/            # MTProto source adapter, real-time message collector
│   │   └── tenants/             # Multi-tenant isolation repository, search service adapter
│   └── tests/                   # Comprehensive pytest regression test suite
├── frontend/
│   ├── src/
│   │   ├── api/                 # Typed API client, authentication and search hooks
│   │   ├── components/          # Search UI components, dialogue lists, message cards
│   │   ├── pages/               # Search dashboard, login, chat management views
│   │   ├── App.tsx              # Root React component and routing
│   │   └── main.tsx             # Application bootstrap
│   ├── package.json             # Frontend dependency manifest
│   └── vite.config.ts           # Vite build configuration
├── data/
│   ├── app_storage/             # Active production SQLite database and ChromaDB partitions
│   ├── models/bge-m3/           # Local BAAI/bge-m3 model weights and configuration
│   └── telegram_sessions/       # Encrypted Telegram session vault
├── scripts/                     # Operational diagnostics and benchmark scripts
├── .env.example                 # Safe environment configuration template
├── .gitignore                   # Comprehensive version control exclusion rules
├── pyproject.toml               # Python project specifications and tool configurations
├── requirements.txt             # Authoritative pinned Python dependencies
├── start_local_website.ps1      # One-click Windows PowerShell startup script
└── README.md                    # Project documentation
```

---

## Testing

Run the automated backend test suite using pytest:

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\pytest.exe backend/tests -v -m "not live_telegram"
```

To run offline unit tests exclusively:
```powershell
.\.venv\Scripts\pytest.exe backend/tests/test_quality_adjustment.py backend/tests/test_crypto_aesgcm.py -v
```

> **Note:** To prevent Windows process deadlocks, live MTProto network tests are isolated from standard automated test runs and executed via supervised scripts.

---

## Current Limitations

- **CPU-Bound Inference:** First-time synchronization of accounts with tens of thousands of messages requires progressive backfill.
- **Telegram Rate Limits:** Telethon adheres strictly to Telegram `FloodWaitError` constraints; large message exports will pace requests automatically.
- **Cloud Conversations Only:** Secret chats (end-to-end device-bound chats) are not accessible via standard Telegram MTProto Cloud API.
- **Local Deployment:** The website is designed and bound for local loopback (`127.0.0.1`) deployment.

---

## Conclusion

SeaSearch provides a complete, fast, privacy-first solution for finding messages across Telegram conversations. By unifying BGE-M3 dense multilingual semantic search with SQLite FTS5 lexical matching, explainable content-quality re-ranking, and authenticated local encryption, SeaSearch turns unstructured chat histories into an instantly accessible personal knowledge repository.
