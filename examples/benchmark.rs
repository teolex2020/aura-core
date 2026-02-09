use aura_core::{AuraMemory, SDRInterpreter};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mem = AuraMemory::new(dir.path())?;

    // --- SDR Encoding Benchmark ---
    let sdr = SDRInterpreter::default();
    let sample = "The quick brown fox jumps over the lazy dog";

    let start = Instant::now();
    let iterations = 100_000;
    for _ in 0..iterations {
        let _ = sdr.text_to_sdr(sample, false);
    }
    let elapsed = start.elapsed();
    let per_op = elapsed / iterations;
    println!("SDR encode: {:?} per operation ({} ops/sec)",
        per_op,
        1_000_000_000 / per_op.as_nanos()
    );

    // --- Batch Ingest Benchmark ---
    let batch_size = 10_000;
    let texts: Vec<String> = (0..batch_size)
        .map(|i| format!("Memory record number {} with some context about topic {}", i, i % 100))
        .collect();

    let start = Instant::now();
    let written = mem.ingest_batch(texts)?;
    let elapsed = start.elapsed();
    println!("Batch ingest: {} records in {:?} ({:.0} records/sec)",
        written,
        elapsed,
        written as f64 / elapsed.as_secs_f64()
    );

    // --- Retrieval Benchmark ---
    let queries = [
        "memory record number",
        "topic about context",
        "something completely different",
    ];

    for query in &queries {
        let start = Instant::now();
        let iter_count = 1_000;
        let mut result_count = 0;
        for _ in 0..iter_count {
            let results = mem.retrieve(query, 5)?;
            result_count = results.len();
        }
        let elapsed = start.elapsed();
        let per_query = elapsed / iter_count;
        println!("Retrieve '{}': {:?}/query, {} results",
            &query[..query.len().min(30)],
            per_query,
            result_count
        );
    }

    // --- Tanimoto Benchmark ---
    let a = sdr.text_to_sdr("machine learning algorithms", false);
    let b = sdr.text_to_sdr("deep neural network training", false);

    let start = Instant::now();
    let iter_count = 1_000_000;
    for _ in 0..iter_count {
        let _ = sdr.tanimoto_sparse(&a, &b);
    }
    let elapsed = start.elapsed();
    println!("Tanimoto: {:?} per comparison ({} M ops/sec)",
        elapsed / iter_count,
        iter_count as f64 / elapsed.as_secs_f64() / 1_000_000.0
    );

    mem.flush()?;
    println!("\nTotal records: {}", mem.count());

    Ok(())
}
