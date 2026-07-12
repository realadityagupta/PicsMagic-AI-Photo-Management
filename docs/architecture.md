# Architecture

PicsMagic is split into three running pieces plus the AI library they share:

- **API** (FastAPI) &mdash; handles HTTP requests, registers ingest jobs, and serves reads
  (lists, search, thumbnails, the web UI). It is stateless, so you can run several copies behind
  a load balancer.
- **Worker** &mdash; a background loop that does the slow AI work (embeddings, categorisation,
  face detection) and the grouping steps.
- **Postgres + pgvector** &mdash; stores all metadata and the embedding vectors, and does the
  similarity search.

The API and worker are the *same* Docker image started with different commands; they communicate
only through the database (a simple, reliable job queue built on a `status` column).

## Component diagram

```mermaid
flowchart TB
    subgraph Client
        UI["Web UI (static HTML/JS)"]
        PM["Postman / curl"]
    end

    subgraph API["FastAPI (stateless)"]
        R1["/ingest"]
        R2["/images /categories /duplicates"]
        R3["/people"]
        R4["/search"]
    end

    subgraph Sources
        LF["LocalFolderSource"]
        GP["GooglePhotosSource (OAuth2)"]
    end

    subgraph Worker["Background Worker"]
        P["process_image()"]
        AIemb["CLIP embedding"]
        AIcat["Categorize (zero-shot)"]
        AIdup["SHA-256 + pHash"]
        AIface["InsightFace + DBSCAN"]
    end

    DB[("PostgreSQL + pgvector<br/>images · faces · people · jobs")]

    UI --> API
    PM --> API
    R1 --> LF
    R1 --> GP
    R1 -->|"insert rows (status=pending)"| DB
    Worker -->|"poll pending"| DB
    P --> AIemb --> AIcat
    P --> AIdup
    P --> AIface
    Worker -->|"write results"| DB
    R2 --> DB
    R3 --> DB
    R4 -->|"embed query → vector search"| DB
```

## Sequence: ingestion & processing

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI
    participant Src as Source
    participant DB as Postgres+pgvector
    participant W as Worker
    participant AI as AI models

    User->>API: POST /ingest/local {path}
    API->>DB: create IngestJob (scanning)
    API-->>User: 200 { job_id }
    Note over API: background scan
    API->>Src: enumerate files (streamed)
    Src-->>API: image entries
    API->>DB: insert Image rows (status=pending)

    loop worker, in batches
        W->>DB: claim pending images
        W->>AI: sha256 + pHash + CLIP + faces
        AI-->>W: hash, embedding, category, face vectors
        W->>DB: save results (status=done)
    end
    W->>DB: group near-duplicates + cluster faces

    User->>API: GET /jobs/{id}
    API-->>User: { total, processed, status }
```

## Sequence: natural-language search

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI
    participant AI as CLIP text encoder
    participant DB as Postgres+pgvector

    User->>API: GET /search?q=dog on the beach
    API->>AI: embed query text
    AI-->>API: 512-d query vector
    API->>DB: ORDER BY embedding <=> :qvec LIMIT k
    DB-->>API: top-k matching images
    API-->>User: ranked results
```

## Sequence: face grouping

```mermaid
sequenceDiagram
    participant W as Worker
    participant AI as InsightFace + DBSCAN
    participant DB as Postgres

    Note over W: after each processing batch
    W->>DB: fetch unassigned face embeddings
    W->>AI: attach to nearest person, else DBSCAN
    AI-->>W: person assignments / new clusters
    W->>DB: link faces → person_id
```

## Data model

```mermaid
erDiagram
    IMAGE ||--o{ FACE : contains
    PERSON ||--o{ FACE : "grouped as"
    INGEST_JOB ||--o{ IMAGE : produced

    IMAGE {
        int id PK
        string source
        string path
        string sha256
        string phash
        string category
        float category_score
        vector embedding "512-d CLIP"
        int duplicate_group_id
        string status
    }
    FACE {
        int id PK
        int image_id FK
        int person_id FK
        vector embedding "512-d face"
        json bbox
    }
    PERSON {
        int id PK
        string name
    }
    INGEST_JOB {
        int id PK
        string source
        int total
        int processed
        string status
    }
```
