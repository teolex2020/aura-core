use aura_core::AuraMemory;

fn main() -> anyhow::Result<()> {
    // Create memory (or open existing)
    let mem = AuraMemory::new("./demo_brain")?;

    // Store individual memories
    println!("--- Storing memories ---");
    mem.process("Rust is a systems programming language focused on safety")?;
    mem.process("Python is widely used for machine learning and data science")?;
    mem.process("TypeScript adds type safety to JavaScript")?;
    mem.process("Go is designed for concurrent server applications")?;
    mem.process("The Eiffel Tower is located in Paris, France")?;

    // Batch ingest (much faster for bulk data)
    println!("--- Batch ingest ---");
    let tech_facts = vec![
        "Neural networks consist of layers of interconnected nodes".into(),
        "Transformers use self-attention for sequence processing".into(),
        "Convolutional neural networks excel at image recognition".into(),
        "Reinforcement learning trains agents through rewards".into(),
    ];
    let count = mem.ingest_batch(tech_facts)?;
    println!("Ingested {} records", count);

    // Retrieve similar memories
    println!("\n--- Query: 'programming language' ---");
    let results = mem.retrieve("programming language", 3)?;
    for (i, text) in results.iter().enumerate() {
        println!("  {}. {}", i + 1, text);
    }

    println!("\n--- Query: 'machine learning' ---");
    let results = mem.retrieve("machine learning", 3)?;
    for (i, text) in results.iter().enumerate() {
        println!("  {}. {}", i + 1, text);
    }

    println!("\n--- Query: 'Paris' ---");
    let results = mem.retrieve("Paris", 3)?;
    for (i, text) in results.iter().enumerate() {
        println!("  {}. {}", i + 1, text);
    }

    // Retrieve with full metadata
    println!("\n--- Full retrieval with scores ---");
    let full = mem.retrieve_full("neural network", 3)?;
    for (rec, score) in &full {
        println!("  [{:.3}] [{}] {}", score, rec.dna, rec.text);
    }

    // Stats
    println!("\nTotal memories: {}", mem.count());

    // Flush to disk
    mem.flush()?;
    println!("Flushed to disk.");

    // Cleanup demo directory
    std::fs::remove_dir_all("./demo_brain")?;

    Ok(())
}
