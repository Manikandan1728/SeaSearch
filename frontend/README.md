# SeaSearch — Frontend

React + TypeScript + Vite + Tailwind CSS search application for SeaSearch.

## Features

- **Hybrid Information Retrieval**: Interfaces directly with SeaSearch FastAPI endpoints (`/api/v1/search`).
- **Multi-Modal Retrieval Modes**:
  - `hybrid`: Reciprocal Rank Fusion ($k=60$) combining BM25 lexical matches and BGE-M3 dense embeddings.
  - `bm25`: Ultra-low-latency keyword search (< 10 ms).
  - `semantic`: Dense vector retrieval via ChromaDB.
- **Typed API Client**: Strongly typed Fetch API client supporting query parameter serialization, timeout handling, and `AbortController` cancellation for superseded requests.
- **Duplicate Message Aggregation**: Visual indicator showing collapsed exact duplicate groups (`+N duplicates`).
- **Safe Deep Linking**: Secure Telegram links (`rel="noopener noreferrer" target="_blank"`).
- **Responsive Layout**: Clean developer-tool aesthetic styled with Tailwind CSS, supporting desktop and mobile viewports.

---

## Getting Started

### Prerequisites

- **Node.js**: `v20.x` or later (tested on `v22.19.0`)
- **npm**: `10.x` or later (tested on `10.9.3`)
- **SeaSearch Backend**: Running at `http://127.0.0.1:8000`

---

### Installation

```bash
cd frontend
npm install
```

---

### Running Development Server

Start the Vite development server (proxies `/api` to `http://127.0.0.1:8000`):

```bash
npm run dev
```

Open `http://localhost:5173` in your browser.

---

### Running Frontend Tests and Checks

```bash
# Type check with strict TypeScript compiler
npm run typecheck

# Lint with ESLint
npm run lint

# Run Vitest unit & component test suite
npm run test

# Build production bundle
npm run build
```

---

## Directory Structure

```
frontend/
├── public/
│   └── favicon.svg
├── src/
│   ├── app/
│   │   ├── App.tsx             # Main application layout & search state
│   │   └── App.test.tsx        # Vitest integration tests
│   ├── components/
│   │   ├── layout/             # Header, Footer, Container
│   │   └── ui/                 # Button, Badge, Input, Spinner
│   ├── features/
│   │   └── search/
│   │       ├── api/            # Search API request wrappers
│   │       ├── components/     # SearchBar, ModeSelector, Results, Status, Error
│   │       ├── hooks/          # useSearch hook with AbortController
│   │       └── types/          # TypeScript models matching FastAPI Pydantic schemas
│   ├── lib/
│   │   ├── api/                # Reusable Fetch API client
│   │   ├── config/             # Public environment configuration
│   │   └── utils/              # Text, score, and date formatters
│   ├── styles/
│   │   └── globals.css         # Tailwind base and theme declarations
│   ├── test/                   # Vitest setup and mock data
│   ├── vite-env.d.ts           # Vite client types
│   ├── index.css
│   └── main.tsx                # React root entry point
├── eslint.config.js
├── index.html
├── package.json
├── postcss.config.js
├── tailwind.config.js
├── tsconfig.json
└── vite.config.ts
```
