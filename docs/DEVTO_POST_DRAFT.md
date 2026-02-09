# I Built an AI Memory Engine in Rust That Retrieves in 74 Microseconds — No GPU, No Cloud, No Embeddings

Every AI memory solution I tried had the same problem: they needed a cloud connection, a GPU for embeddings, and hundreds of megabytes of RAM. I needed something that works on a Raspberry Pi in an offline bunker.

So I built one from scratch. In Rust. Using neuroscience instead of neural networks.

## The Problem

Vector databases (Pinecone, Weaviate, Qdrant) convert text to dense embeddings using models like sentence-transformers. This works great — if you have:
- A GPU or beefy CPU for the embedding model
- 500MB+ RAM for the model weights
- An internet connection (or a local model server)
- Tolerance for 5-50ms latency per query

For edge AI, embedded systems, and offline-first applications, none of this is acceptable.

## The Idea: Sparse Distributed Representations

Instead of neural embeddings, I used **SDR (Sparse Distributed Representations)** — an encoding technique inspired by how biological neurons actually work.

The concept: take text, break it into n-grams (bigrams, trigrams, quadgrams), hash each with xxHash3, and scatter the results across a 256K-bit binary vector. Only ~512 bits are active (0.2% sparsity).

```rust
use aura_core::SDRInterpreter;

let sdr = SDRInterpreter::default(); // 256K bits

let a = sdr.text_to_sdr("machine learning", false);
let b = sdr.text_to_sdr("machine learning algorithms", false);
let c = sdr.text_to_sdr("banana smoothie recipe", false);

let sim_ab = sdr.tanimoto_sparse(&a, &b); // ~0.65 (similar)
let sim_ac = sdr.tanimoto_sparse(&a, &c); // ~0.01 (different)
```

Similar texts share n-grams, so their SDR bit patterns overlap. The Tanimoto similarity (intersection/union) measures this overlap in O(n) on sorted sparse arrays.

## The Numbers

| Operation | Latency |
|-----------|---------|
| SDR encode | 17 us |
| Top-5 retrieval (10K records) | 74 us |
| Batch ingest | 100K records/sec |
| Storage append | 5 us |

No GPU. No embedding model. No network call. Just bitwise operations on sparse integer arrays.

## Architecture

```
text --> [SDR Encoder] --> sparse bits (Vec<u16>)
                              |
                    +---------+---------+
                    |                   |
            [Inverted Index]    [Binary Storage]
            (RoaringBitmap)     (brain.aura file)
                    |                   |
                    +----> [Retrieve] <-+
                           Tanimoto ranking
```

Three components:
1. **SDR Encoder** — Deterministic text-to-bits using xxHash3 n-gram hashing
2. **Inverted Index** — RoaringBitmap per bit position, thread-local counting for lock-free search
3. **Append-Only Storage** — Binary format with 64-byte file header, RAM header cache for zero-disk reads

## When SDR Beats Embeddings

SDR is NOT a replacement for transformer embeddings. It's a different tool for different constraints:

| | SDR (Aura Core) | Embeddings (Vector DB) |
|---|---|---|
| **Semantic depth** | N-gram overlap (lexical) | Deep semantic understanding |
| **"king - man + woman = queen"** | No | Yes |
| **Latency** | 17-74 us | 5-50 ms |
| **RAM** | ~3 MB | 500+ MB |
| **GPU needed** | No | Usually |
| **Offline** | Always | Depends |
| **Deterministic** | Yes | Model-dependent |

Use SDR when: latency matters more than semantic depth, you're offline, you have limited RAM, or you need deterministic behavior.

Use embeddings when: you need deep semantic understanding, synonym resolution, or cross-language retrieval.

## Try It

```bash
cargo add aura-core
```

```rust
use aura_core::AuraMemory;

fn main() -> anyhow::Result<()> {
    let mem = AuraMemory::new("./my_brain")?;

    mem.process("Rust is a systems programming language")?;
    mem.process("Python is great for data science")?;

    let results = mem.retrieve("programming", 5)?;
    for text in &results {
        println!("{}", text);
    }

    mem.flush()?;
    Ok(())
}
```

**GitHub:** https://github.com/teolex2020/aura-core
**License:** Apache 2.0 (free for any use — commercial and non-commercial)

## What's Next

I'm working on Python bindings (PyO3), a WebAssembly build for browser-based agents, and integration with llama.cpp for offline LLM memory. If you're building offline AI systems, I'd love to hear your use case.

---

*Built in Ukraine. Works without internet.*
