# NLnet Application Draft — Aura Core

**Fund:** NGI0 Commons Fund
**Deadline:** April 1, 2026
**Requested Amount:** EUR 30,000

---

## Contact

- **Name:** Oleksandr Tepliuk
- **Country:** Ukraine
- **Organisation:** Independent developer
- **Website:** https://github.com/teolex2020/aura-core

---

## Proposal Name

**Aura Core: Sovereign AI Memory for Offline-First Edge Devices**

---

## Abstract

Aura Core is an open-source cognitive memory engine that enables AI systems to store, retrieve, and reason over knowledge without cloud connectivity. It uses Sparse Distributed Representations (SDR) — a biologically-inspired encoding that converts text into high-dimensional sparse binary vectors — combined with an append-only storage engine and RoaringBitmap inverted index.

**The problem:** Current AI memory solutions (vector databases like Pinecone, Weaviate, Qdrant) require cloud infrastructure, GPU-powered embedding models, and continuous internet access. This excludes entire categories of users: military/defense systems operating in denied environments, humanitarian organizations in conflict zones, IoT/edge devices with intermittent connectivity, and privacy-conscious applications where data must never leave the device.

**Our solution:** Aura Core runs entirely offline in ~3MB of RAM, encodes text in 17 microseconds (no GPU, no embedding model), and retrieves relevant memories in 74 microseconds. It works on everything from Raspberry Pi to server clusters.

**Expected outcomes:**
1. Production-ready Rust crate on crates.io with comprehensive documentation
2. Python bindings (PyO3) for the ML/AI research community
3. C FFI header for embedded systems integration (drones, sensors, robotics)
4. WebAssembly build for browser-based cognitive agents
5. Reference integration with open-source LLM frameworks (llama.cpp, Ollama)
6. Peer-reviewed technical paper on SDR-based memory retrieval

**Why this matters for the open internet:** AI memory is becoming a critical infrastructure layer. If it remains centralized in proprietary cloud services, it creates vendor lock-in and surveillance risks. Aura Core provides a sovereign alternative — your memories stay on your device, under your control.

---

## Comparison with Existing Efforts

| System | Cloud Required | Latency | RAM | GPU | License |
|--------|---------------|---------|-----|-----|---------|
| Pinecone | Yes | ~50ms | N/A (cloud) | No | Proprietary |
| Weaviate | Optional | ~5ms | >512MB | Optional | BSD-3 |
| Qdrant | Optional | ~3ms | >256MB | No | Apache 2.0 |
| ChromaDB | Optional | ~10ms | >128MB | Optional | Apache 2.0 |
| **Aura Core** | **No** | **0.074ms** | **~3MB** | **No** | **Apache 2.0** |

Key differentiators:
- **No embedding model dependency:** Aura uses algorithmic SDR encoding (xxHash3 n-grams), not neural embeddings. No model files, no GPU, no Python runtime.
- **Microsecond latency:** 500-1000x faster than vector databases due to sparse bitmap operations vs. dense vector similarity.
- **Deterministic:** Same input always produces same output. No model drift, no retraining, no stochastic behavior.
- **Append-only format:** Crash-safe binary storage with O(1) header cache reads.

The closest academic work is Numenta's HTM (Hierarchical Temporal Memory) which also uses SDR, but their implementation is research-grade Python code not suitable for production embedded use. Aura Core is a production-grade Rust implementation optimized for real-time edge deployment.

---

## Technical Challenges

1. **WebAssembly target:** The current storage engine uses filesystem I/O (std::fs). For WASM, we need an IndexedDB-backed storage adapter that maintains the same API contract. Challenge: async I/O in a synchronous API.

2. **Cross-language bindings quality:** PyO3 bindings must feel Pythonic (NumPy arrays, context managers, type hints) while maintaining zero-copy performance. C FFI must be memory-safe with clear ownership rules.

3. **SDR resolution scaling:** The current 256K-bit SDR with u16 indices limits addressable space to 65K bits. For very large knowledge bases (>1M records), we need u32 indices with backward-compatible format migration.

4. **LLM integration protocol:** No standard exists for LLM-to-memory communication. We need to define a minimal, framework-agnostic protocol that works with llama.cpp, Ollama, and custom inference servers.

---

## Budget Breakdown

| Task | Effort | Amount |
|------|--------|--------|
| 1. crates.io publication + CI/CD (GitHub Actions) | 2 weeks | EUR 3,000 |
| 2. Python bindings (PyO3 + pip package) | 3 weeks | EUR 4,500 |
| 3. C FFI + cbindgen header generation | 2 weeks | EUR 3,000 |
| 4. WebAssembly target + IndexedDB adapter | 4 weeks | EUR 6,000 |
| 5. LLM integration (llama.cpp / Ollama plugin) | 3 weeks | EUR 4,500 |
| 6. Documentation + tutorials + examples | 2 weeks | EUR 3,000 |
| 7. Technical paper + benchmarks | 2 weeks | EUR 3,000 |
| 8. Security audit + fuzzing | 2 weeks | EUR 3,000 |
| **Total** | **20 weeks** | **EUR 30,000** |

Rate: EUR 1,500/week (standard for Eastern European senior Rust developer)

---

## Ecosystem & Stakeholders

- **Edge AI developers:** Robotics, drones, IoT — need offline memory with microsecond latency
- **Privacy-focused AI applications:** On-device assistants, local RAG systems
- **Humanitarian tech:** Organizations deploying AI in areas without reliable internet
- **Academic researchers:** Neuroscience-inspired computing, SDR theory
- **Open-source LLM community:** Users of llama.cpp, Ollama, LocalAI who need persistent memory

---

## Prior Experience

- Developed the full Aura Memory platform (private repo) over 6 months: SDR engine, append-only storage, inverted index, encryption, P2P sync, temporal prediction, federated learning
- Production-tested on 10K+ record databases with consistent sub-100us retrieval
- 146 Rust tests + 212 Python integration tests passing
- Experience with Rust systems programming, binary format design, concurrent data structures

---

## Open Source Commitment

Aura Core is released under the Apache License 2.0. All NLnet-funded deliverables (Python bindings, C FFI, WASM build, documentation, LLM integration) will be released under the same license in the public repository.
