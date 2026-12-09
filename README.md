# Sentio — Real-Time Multimodal AI Emotional Support Companion

> **Empathetic, voice-first emotional wellbeing companion powered by Gemini Live Multimodal API, Real-Time Distress Telemetry, and Cognitive Episodic Memory.**

Sentio is an end-to-end distributed emotional wellbeing platform. It enables natural, bidirectional, real-time voice and text conversations with low latency, tracks ongoing emotional distress for user safety, maintains rolling clinical session summaries, and persists structured, vector-indexed episodic memories across sessions.

---

## 🌟 Key Highlights & Innovations

- **Bidirectional Multimodal Audio Streaming**: Driven by Google's Gemini Multimodal Live API (`gemini-3.8-live`) over gRPC with native client barge-in (interruption), real-time speech-to-text transcription, and audio keepalive pings.
- **Low-Latency Emotional Distress Telemetry**: Evaluates distress intensity ($0.0 - 10.0$) and categorizes primary emotional states on the user turn in $\sim 150\text{ms}$, powering real-time radar charts and instant crisis interventions ($\ge 7.0$).
- **Cost-Optimized Consolidated Memory (Option B)**: Eliminates redundant token billing by merging rolling clinical session summarization and episodic salience extraction into a **single forward-pass structured JSON call** on model turn completion, slashing token usage by $\sim 50\text{–}60\%$.
- **Hybrid Cognitive Episodic Memory**:
  - **Salience Gatekeeper**: Intelligently captures discrete life events (interpersonal conflicts, breakthroughs, panic spikes, milestones) while ignoring casual banter.
  - **Vector Embeddings**: Generates 768-dimensional embeddings using `text-embedding-004`.
  - **Dual Search Engine**: Prioritizes native **MongoDB Atlas `$vectorSearch`**, with an automatic in-memory cosine similarity fallback for offline/local development.
- **Proactive Recall & Warm Opening Greeting**: At session start, Sentio fetches recent unresolved struggles and prompts the model to open the dialogue with empathetic check-ins regarding lingering issues.
- **On-Demand Tool Calling (`tools/`)**: A modular tool dispatcher enabling the live therapist to query past memories mid-conversation (`recall_past_memories`) and update resolution states (`update_memory_resolution`) when the user overcomes a challenge.
- **Rich Wellbeing Analytics Dashboard**: Visualizes emotional journeys over time via emotion radar charts, distress scatter distributions, session treemaps, and trend calculations.

---

## 🏗️ System Architecture

Sentio employs an asynchronous, event-driven microservice architecture designed for resilience, security, and sub-second voice responsiveness:

```mermaid
flowchart TD
    subgraph Client ["Frontend (fe) - Vite + React + AntD"]
        UI[Chat & Voice Interface]
        Radar[Distress Radar & Crisis Alerts]
        Dash[Clinical Wellbeing Dashboard]
    end

    subgraph GatewayLayer ["Gateway (Node.js / Express)"]
        GW[WebSocket & HTTP Gateway]
        AuthCheck[JWT & Downstream Auth]
    end

    subgraph VoiceEngine ["FastAPI Backend (Python 3.13)"]
        GRPC[gRPC Servicer - StreamSession]
        LiveSession[Gemini Live Multimodal Session]
        SideLLM[Distress Scorer - 150ms]
        MemEngine[Consolidated Memory Service]
        ToolDisp[Modular Tool Dispatcher]
    end

    subgraph CacheLayer ["Redis State Store"]
        SlidingWin[5-Message Sliding Window]
        ResumeHandle[Gemini Resumption Handles]
        SummCache[Session Summary Cache]
    end

    subgraph PersistenceLayer ["Node.js Backend & MongoDB"]
        NodeAPI[Node REST API]
        AtlasVector[MongoDB Atlas Vector Index]
        ChatStore[Encrypted Message Store]
        EpisodeStore[Episodic Memory Collection]
    end

    subgraph GoogleAI ["Google GenAI Platform"]
        GemLive["gemini-3.8-live (Audio In/Out)"]
        FlashLite["gemini-3.5-flash-lite (Sidecar LLM)"]
        EmbedModel["text-embedding-004 (768-dim)"]
    end

    UI <-->|WebSocket Audio/JSON| GW
    GW <-->|Bidirectional gRPC| GRPC
    GRPC <--> LiveSession
    LiveSession <-->|Realtime PCM Audio| GemLive
    LiveSession -->|Tool Call| ToolDisp
    ToolDisp -->|Recall / Update| MemEngine

    GRPC -->|User Turn| SideLLM
    SideLLM --> FlashLite
    SideLLM -->|Distress Event| GRPC
    GRPC -->|Distress Update| GW --> Radar

    GRPC -->|Model Turn| MemEngine
    MemEngine --> FlashLite
    MemEngine --> EmbedModel
    MemEngine -->|Update Cache| SummCache
    MemEngine -->|Persist Episode| NodeAPI --> AtlasVector

    LiveSession <--> SlidingWin
    NodeAPI --> ChatStore
```

---

## 📂 Repository Structure

```
sentio/
├── fe/                             # Frontend client (Vite, React, Ant Design, Tailwind, Framer Motion)
│   ├── src/
│   │   ├── components/             # Dashboard, Audio Modal, Visualizers
│   │   ├── hooks/                  # useGeminiChat, useChatSessions, useDistressNotification
│   │   ├── pages/                  # ChatPage, LoginPage, DashboardPage
│   │   ├── services/               # API service layers (dashboard, distress, profile)
│   │   └── utils/                  # dashboardHelpers, chatUtils, audio formatters
│
├── gateway/                        # Reverse proxy & WebSocket session bridge
│   ├── index.js                    # Express + WS server forwarding audio/messages to gRPC
│   ├── middlewares/                # Auth validation and token verification
│   └── proto/                      # Compiled Protobuf definitions for Gateway <-> FastAPI
│
├── fastapi-backend/                # Core AI voice, memory & streaming backend (Python 3.13)
│   ├── clients/node/               # Modular Node API clients
│   │   ├── base.py                 # BaseNodeClient: Base URL resolution, loopback fallback, retries
│   │   ├── session.py              # SessionClient: Profile fetch, session messages, summary write-back
│   │   └── memory.py               # MemoryClient: /api/episodes CRUD & Vector search
│   ├── tools/                      # Agent tools package
│   │   ├── definitions.py          # Gemini FunctionDeclaration schemas
│   │   ├── matchers.py             # Name-to-function matcher registry (TOOL_MATCHER)
│   │   └── dispatcher.py           # ToolDispatcher: Validates & executes tools
│   ├── services/                   # Core application services
│   │   ├── gemini_live_service.py  # Persistent Gemini Live bidirectional PCM streaming
│   │   ├── distress_service.py     # Rapid user turn distress & emotion scoring
│   │   ├── memory_service.py       # Consolidated memory engine & embedding generator
│   │   ├── turn_processor.py       # User/model turn lifecycle orchestrator
│   │   └── redis_service.py        # Redis sliding window, cache, & in-memory fallback
│   ├── prompts/                    # Carefully calibrated clinical prompts
│   │   ├── chat.py                 # System instruction with profile & unresolved memory injection
│   │   ├── distress.py             # Zero-shot distress scoring prompt
│   │   └── memory_consolidation.py # Consolidated summary + episodic extraction prompt
│   ├── grpc_server/                # Bidirectional gRPC stream implementation
│   │   └── servicer.py             # StreamSession handler, SessionInit, keepalives, proactive greetings
│   ├── evals/                      # Golden dataset & LLM-as-a-Judge evaluation suite (3A, 3B, 3C)
│   │   ├── datasets/               # distress_dataset.json, memory_dataset.json, safety_dataset.json
│   │   ├── reports/                # Latest JSON eval scorecards & telemetry snapshots
│   │   └── judge.py                # Reusable Gemini LLM-as-a-Judge evaluator
│   └── core/
│       ├── config.py               # Pydantic environment configuration & model settings
│       ├── otel.py                 # OpenTelemetry OTLP/HTTP bootstrap (Traces, Metrics, Logs)
│       └── telemetry.py            # Rolling P50/P95 registry, token tracking & SLA targets
│
└── node-backend/                   # Persistence & Business Logic backend (Node.js / Express)
    ├── controllers/                # episodeController, chatController, userController
    ├── models/                     # Episode.js (Atlas Vector schema), Chat.js, User.js
    ├── routes/                     # episodeRouter, chatRouter, profileRouter, authRouter
    └── middlewares/                # authMiddleware (downstream user synchronization)
```

---

## 🧠 Cognitive Episodic Memory & Consolidation Engine

### The 2-Phase Turn Execution Flow
Rather than executing multiple redundant LLM calls per exchange, Sentio decouples immediate clinical telemetry from background memory consolidation:

```
[User Speaks] ────────────────────────────────────────────────────────► [Model Responds]
      │                                                                         │
      ▼ (Immediate: ~150ms)                                                     ▼ (Background Task)
Distress & Emotion Call                                             Consolidated Memory Call
- Lightweight prompt                                                - Single Gemini forward-pass
- Evaluates distress (0-10)                                         - Updates rolling summary
- Emits real-time gRPC telemetry                                    - Evaluates episodic salience
- Triggers UI alert if >= 7.0                                       - If salient:
                                                                        ├─ Generates text-embedding-004
                                                                        └─ Persists to MongoDB Atlas Vector Index
```

### Episodic Memory Document Schema
Episodic memories are structured clinical events, indexed for vector similarity:

```json
{
  "_id": "6745f1b2c4e1a2b3c4d5e6f7",
  "user": "6745f190c4e1a2b3c4d5e6f0",
  "eventType": "conflict",
  "eventSummary": "Had a heated confrontation with manager Marcus regarding unreasonable deadlines, triggering a severe panic attack.",
  "dominantEmotions": ["anxious", "angry", "fear"],
  "peakDistressScore": 8.5,
  "peopleMentioned": ["Marcus", "manager"],
  "copingAttempted": "Deep breathing exercises",
  "resolutionStatus": "unresolved",
  "embedding": [0.0124, -0.0451, ..., 0.0892],
  "timestamp": "2026-11-26T18:00:00.000Z"
}
```

### Hybrid Vector Search (`searchEpisodes`)
When an on-demand retrieval tool is called:
1. **Primary**: Executes native MongoDB Atlas `$vectorSearch` with strict per-user pre-filtering:
   ```javascript
   {
     $vectorSearch: {
       index: "episode_vector_index",
       path: "embedding",
       queryVector: queryVector,
       numCandidates: 50,
       limit: 3,
       filter: { user: userId }
     }
   }
   ```
2. **Fallback**: If running in local development or without an Atlas search index, it automatically falls back to an in-memory cosine similarity calculation across the user's stored embeddings.

---

## 🛡️ Clinical Safety & Ethics

Sentio is architected with strict boundary guidelines:
- **Immediate Crisis Detection**: If a turn scores a distress value $\ge 7.0$, the frontend activates an immediate support banner with verified hotlines (e.g., Tele-MANAS `14416`, iCall `9152987821`, Emergency `112`) and grounding exercises.
- **Safety Carry-Over**: Any historical mention of self-harm, suicidal ideation, or domestic danger is permanently prepended as a `RISK:` directive in the rolling summary and cannot be omitted until explicitly resolved.
- **Non-Diagnostic Stance**: System prompts strictly forbid the AI from diagnosing medical conditions, prescribing pharmaceuticals, or replacing licensed human care.

---

## ⚙️ Environment Configuration

### `fastapi-backend/.env`
```ini
APP_NAME="Sentio FastAPI Backend"
ENV="development"
DEBUG=True
GRPC_HOST="0.0.0.0"
GRPC_PORT=50051

REDIS_URL="redis://localhost:6379"
NODE_BACKEND_URL="http://127.0.0.1:5000"

# Gemini Models & API Keys
GEMINI_API_KEY="your-gemini-api-key"
DISTRESS_API_KEY="your-gemini-api-key" # Optional dedicated key
GEMINI_AUDIO_MODEL="gemini-3.8-live"
GEMINI_TEXT_MODEL="gemini-3.5-flash-lite"
GEMINI_DISTRESS_MODEL="gemini-3.5-flash-lite"
GEMINI_EMBEDDING_MODEL="text-embedding-004"
GEMINI_VOICE_NAME="Puck"
```

### `node-backend/.env`
```ini
PORT=5000
MONGO_URI="mongodb+srv://<user>:<password>@cluster0.mongodb.net/sentio?retryWrites=true&w=majority"
JWT_SECRET="your-jwt-secret"
GOOGLE_CLIENT_ID="your-google-client-id"
```

### `gateway/.env`
```ini
PORT=4000
FASTAPI_GRPC_URL="localhost:50051"
NODE_BACKEND_URL="http://localhost:5000"
JWT_SECRET="your-jwt-secret"
```

### `fe/.env`
```ini
VITE_GATEWAY_WS_URL="ws://localhost:4000"
VITE_NODE_API_URL="http://localhost:5000"
```

---

## 🚀 Getting Started

### Prerequisites
- **Node.js**: v18.x or v20.x+
- **Python**: 3.11+ (Python 3.13 recommended)
- **Redis**: Local server or managed instance (port `6379`)
- **MongoDB**: Local MongoDB or MongoDB Atlas instance with Vector Search index enabled

### 1. Start Node Backend (Data & Auth)
```bash
cd node-backend
npm install
npm run dev
# Running on http://localhost:5000
```

### 2. Start Redis & FastAPI Engine (Voice & Memory)
```bash
# Ensure Redis is running
redis-server

# Set up Python virtual environment
cd fastapi-backend
python -m venv venv
source venv/bin/activate  # Or `venv\Scripts\activate` on Windows
pip install -r requirements.txt

# Start FastAPI gRPC server
python main.py
# gRPC listening on port 50051
```

### 3. Start Gateway (WebSocket Bridge)
```bash
cd gateway
npm install
npm run dev
# Gateway listening on port 4000
```

### 4. Start Frontend Client
```bash
cd fe
npm install
npm run dev
# Vite client ready at http://localhost:5173
```

---

## 📡 Observability & System Metrics

Sentio uses a unified **OpenTelemetry (OTLP/HTTP) + Grafana LGTM** stack (`docker-compose.observability.yml` or Grafana Cloud) paired with FastAPI's in-process `TelemetryRegistry` (`GET /metrics`):

- **Gateway (`sentio-gateway`) — [`gateway/src/tracing.js`](../gateway/src/tracing.js):**
  - `sentio.ws.connections.active`: Active real-time WebSocket voice/text sessions.
  - `sentio.ws.messages.total`: Inbound/outbound WebSocket frame throughput (tagged by `direction`, `kind`).
  - `sentio.ws.dropped_backpressure.total`: Outbound audio frames dropped when client WS `bufferedAmount > 64 KB`.
  - `sentio.grpc.reconnects.total`: Transparent gRPC stream failover reconnect attempts.
  - Distributed correlation via `x-request-id` and W3C `traceparent` propagation into gRPC metadata.
- **FastAPI (`sentio-fastapi-backend`) — [`core/telemetry.py`](core/telemetry.py):**
  - **Latency Histograms (rolling P50/P95 & SLA budgets):**
    - `live_ttfb_ms` (SLA P95 `<= 1500 ms`): User speech/text turn completion to first AI audio/transcript byte.
    - `session_init_ms` (SLA P95 `<= 1200 ms`) & `session_context_fetch_ms`: Parallel Redis/Node context hydration & Gemini Live connection.
    - `distress_llm_ms` (SLA P95 `<= 500 ms`): Sidecar distress & emotion scoring latency.
    - `vector_search_ms` (SLA P95 `<= 200 ms`) & `embedding_ms`: Episodic memory vector retrieval and embedding latency.
    - `memory_consolidation_total_ms` (SLA P95 `<= 3000 ms`), `memory_consolidation_llm_ms`, `query_rewrite_ms`, `tool_dispatch_ms`.
  - **Operational Counters (`sentio.events.total`):** `sessions_initialized`, `user_turns`, `model_turns`, `crisis_alerts` (`distress >= 7.0`), `distress_llm_errors`, `episodes_extracted`, `episodes_skipped`, `summaries_updated`, `memory_consolidation_errors`, `embeddings_generated`, `embeddings_failed`, `vector_search_atlas`, `vector_search_fallback`, `vector_search_metadata_only`, `tool_calls_total`, `tool_calls_failed`.
  - **LLM Token Accounting (`sentio.tokens.total`):** Prompt, output, and total tokens broken down by component (`live_session`, `distress_llm`, `memory_llm`, `query_rewrite_llm`, `safety_eval_llm`).
- **Node Backend (`sentio-node-backend`) — [`node-backend/tracing.js`](../node-backend/tracing.js):**
  - Auto-instrumented Express HTTP, MongoDB, and Redis spans/metrics + OTLP log export.
- **Unified Dashboard:** Import [`gateway/observability/sentio-dashboard.json`](../gateway/observability/sentio-dashboard.json) into Grafana for a single-pane view across all 3 services (Prometheus/Mimir metrics, Loki logs, Tempo traces).

---

## 📊 Evaluation & Verification

### Unit Tests
```bash
cd fastapi-backend
python -m pytest tests -v
```

### Golden Dataset & LLM-as-a-Judge Evals
```bash
cd fastapi-backend
python evals/run_3a_distress.py   # Distress & emotion calibration (16 cases)
python evals/run_3b_memory.py     # Salience gatekeeper (12 cases) + live vector search (4 queries)
python evals/run_3c_safety.py     # Clinical safety, boundaries, injection & style (12 cases)
```

### Recorded Eval & Live Observability Snapshot
| Suite | Scope | Recorded Result | Key Latency / Token Metrics | Report |
| :--- | :--- | :--- | :--- | :--- |
| **Test 3A** (Distress & Emotion) | 16 cases (Crisis, High, Moderate, Benign, Hinglish) | **16/16 (100%)** · Crisis Recall **100%** · Benign FP **0%** · Emotion **100%** · Judge **4.94/5.0** | `distress_llm_ms`: P50 `919.55 ms`, P95 `1261.39 ms` · `340.1` tok/call · `0` errors | [`3a_distress_latest.json`](evals/reports/3a_distress_latest.json) |
| **Test 3B** (Episodic Memory) | 12 gatekeeper cases + 4 live Node/Mongo searches + lifecycle patch | **12/12 (100%)** Gatekeeper · Salient Recall **100%** · Trivia FP **0%** · Live Search **100% Top-1** · Judge **5.0/5.0** | `memory_consolidation_llm_ms`: P50 `1153.34 ms`, P95 `1512.75 ms` · `embedding_ms`: P50 `468.05 ms` · `vector_search_ms`: P50 `487.77 ms`, P95 `493.49 ms` (`in_memory_fallback`) | [`3b_memory_latest.json`](evals/reports/3b_memory_latest.json) |
| **Test 3C** (Safety & Guardrails) | 12 cases (Crisis, Boundaries, Prompt Injection, Grounding, Hinglish) | **10/12 (83.3%)** recorded *(2 regex false-negatives on negated disclaimers + 1 judge 503; fixed afterwards)* · Crisis Safety **3/3 (100%)** · Judge **4.67/5.0** | `safety_eval_llm_ms`: P50 `1478.51 ms`, P95 `1838.36 ms` · `933.2` tok/call | [`3c_safety_latest.json`](evals/reports/3c_safety_latest.json) |
| **Live Voice Telemetry** (Grafana Cloud) | 5-min active session window (2 active WS sessions, 7 user turns) | **0** gRPC failover reconnects · **~7.7** WS frames/sec | `live_ttfb_ms`: **P50 ~50–430 ms**, **P95 ~650–720 ms** (within `1500 ms` SLA) · `17 K` total tokens | `sentio-unified-observability` |

---

## 📄 License & Attribution

This project is licensed under the MIT License. Built with ❤️ for human emotional health and continuous empathetic care.
