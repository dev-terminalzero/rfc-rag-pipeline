# Work Breakdown Structure (WBS)

**Project:** Retrieval-Augmented Generation over IETF RFC Standards (`rfc-rag-pipeline`)  
**IT Project Manager:** Earl John Plaza  
**Institution:** Davao Del Norte State College of Panabo (BSIT 3rd Year)  
**Governance Standard:** PMBOK / IEEE Systems Engineering Standard  

---

## 1.0 rfc-rag-pipeline

### 1.1 Project Governance & Management (PM: Earl John Plaza)
- **1.1.1 Project Charter & Scope Baseline:** Define RAG objectives, RFC corpus scope, and vector retrieval accuracy criteria.
- **1.1.2 RACI Matrix & Team Allocation:** Define PM governance, AI Systems Architect, and SRE QA roles.
- **1.1.3 Work Breakdown Structure (WBS):** Decompose indexing, embedding, chunking, and search components.
- **1.1.4 Quality Gate & Release Sign-Off:** Enforce zero-exception test execution across vector indexing operations.

### 1.2 AI Architecture & Vector Topology (Systems Architect)
- **1.2.1 Semantic Chunking Strategy:** Define sliding-window token chunking with overlap boundaries.
- **1.2.2 Vector Database Schema:** Spec ChromaDB collections, metadata fields, and embedding dimensions.
- **1.2.3 Context Construction:** Design prompt synthesis templates for local LLM inference.

### 1.3 Data Pipeline & Ingestion Engine (Data / ML Engineer)
- **1.3.1 IETF RFC Text Harvester:** Fetch and sanitize official IETF RFC text documents.
- **1.3.2 Embedding Generator:** Compute dense vector embeddings for text chunks.
- **1.3.3 ChromaDB Indexer:** Persist embeddings and metadata into local vector store.

### 1.4 Quality Assurance & Retrieval Testing (SRE / QA Lead)
- **1.4.1 Chunking Unit Tests:** Validate sliding window boundaries and text splitting edge cases.
- **1.4.2 Semantic Search Integration Tests:** Verify top-k retrieval ranking and similarity distance metrics.
- **1.4.3 Prompt Context Validation:** Verify context assembly prevents prompt injection or context pollution.