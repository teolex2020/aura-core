use aura_core::{AuraMemory, SDRInterpreter, InvertedIndex};
use tempfile::tempdir;

// ═══════════════════════════════════════════
// SDR Tests
// ═══════════════════════════════════════════

#[test]
fn test_sdr_deterministic() {
    let sdr = SDRInterpreter::default();
    let a = sdr.text_to_sdr("Hello World", false);
    let b = sdr.text_to_sdr("Hello World", false);
    assert_eq!(a, b);
    assert!(!a.is_empty());
}

#[test]
fn test_sdr_similarity_ordering() {
    let sdr = SDRInterpreter::default();
    let base = sdr.text_to_sdr("machine learning", false);
    let similar = sdr.text_to_sdr("machine learning algorithms", false);
    let different = sdr.text_to_sdr("banana smoothie recipe", false);

    let sim_close = sdr.tanimoto_sparse(&base, &similar);
    let sim_far = sdr.tanimoto_sparse(&base, &different);

    assert!(sim_close > sim_far, "Similar text should score higher: {} vs {}", sim_close, sim_far);
    assert!(sim_close > 0.3, "Similar text should have significant overlap");
}

#[test]
fn test_sdr_empty() {
    let sdr = SDRInterpreter::default();
    assert!(sdr.text_to_sdr("", false).is_empty());
    assert!(sdr.text_to_sdr("   ", false).is_empty());
}

#[test]
fn test_sdr_unicode() {
    let sdr = SDRInterpreter::default();
    let ua1 = sdr.text_to_sdr("привіт світ", false);
    let ua2 = sdr.text_to_sdr("привіт світ", false);
    assert_eq!(ua1, ua2);
    assert!(!ua1.is_empty());

    // Chinese
    let cn = sdr.text_to_sdr("你好世界", false);
    assert!(!cn.is_empty());

    // Mixed
    let mixed = sdr.text_to_sdr("Hello привіт 你好", false);
    assert!(!mixed.is_empty());
}

#[test]
fn test_sdr_identity_vs_general_range() {
    let sdr = SDRInterpreter::default();
    let identity = sdr.text_to_sdr("My name is Aura", true);
    let general = sdr.text_to_sdr("My name is Aura", false);

    // Identity bits should be in protected range [0, 4096)
    for &bit in &identity {
        assert!((bit as usize) < sdr.protected_range.1);
    }
    // General and identity should produce different SDR patterns
    let sim = sdr.tanimoto_sparse(&identity, &general);
    assert!(sim < 0.5, "Identity vs general should differ: {}", sim);
    assert!(!general.is_empty());
}

#[test]
fn test_sdr_case_insensitive() {
    let sdr = SDRInterpreter::default();
    let lower = sdr.text_to_sdr("hello world", false);
    let upper = sdr.text_to_sdr("HELLO WORLD", false);
    let sim = sdr.tanimoto_sparse(&lower, &upper);
    assert_eq!(sim, 1.0, "Case should not affect SDR");
}

#[test]
fn test_tanimoto_edge_cases() {
    let sdr = SDRInterpreter::default();
    assert_eq!(sdr.tanimoto_sparse(&[], &[]), 0.0);
    assert_eq!(sdr.tanimoto_sparse(&[1, 2, 3], &[]), 0.0);
    assert_eq!(sdr.tanimoto_sparse(&[], &[1, 2, 3]), 0.0);
    assert_eq!(sdr.tanimoto_sparse(&[1, 2, 3], &[1, 2, 3]), 1.0);
    assert_eq!(sdr.tanimoto_sparse(&[1, 2, 3], &[4, 5, 6]), 0.0);
}

// ═══════════════════════════════════════════
// Storage Tests
// ═══════════════════════════════════════════

#[test]
fn test_storage_write_read() {
    let dir = tempdir().unwrap();
    let storage = aura_core::AuraStorage::new(dir.path()).unwrap();

    let record = aura_core::StoredRecord {
        id: "test_1".to_string(),
        dna: "general".to_string(),
        timestamp: 1000.0,
        intensity: 5.0,
        stability: 1.0,
        decay_velocity: 0.01,
        entropy: 0.1,
        sdr_indices: vec![10, 20, 30, 40],
        text: "Test record".to_string(),
        offset: 0,
    };

    storage.append(&record).unwrap();
    let loaded = storage.read("test_1").unwrap().expect("record should exist");

    assert_eq!(loaded.id, "test_1");
    assert_eq!(loaded.text, "Test record");
    assert_eq!(loaded.sdr_indices, vec![10, 20, 30, 40]);
    assert_eq!(loaded.intensity, 5.0);
}

#[test]
fn test_storage_reopen_persistence() {
    let dir = tempdir().unwrap();

    {
        let storage = aura_core::AuraStorage::new(dir.path()).unwrap();
        let record = aura_core::StoredRecord {
            id: "persist".to_string(),
            dna: "general".to_string(),
            timestamp: 1.0,
            intensity: 2.0,
            stability: 1.0,
            decay_velocity: 0.0,
            entropy: 0.0,
            sdr_indices: vec![100, 200],
            text: "Persistent data".to_string(),
            offset: 0,
        };
        storage.append(&record).unwrap();
        storage.flush().unwrap();
    }

    let storage2 = aura_core::AuraStorage::new(dir.path()).unwrap();
    assert_eq!(storage2.count(), 1);
    let header = storage2.get_header("persist").expect("should be in cache");
    assert_eq!(header.text, "Persistent data");
}

#[test]
fn test_storage_batch() {
    let dir = tempdir().unwrap();
    let storage = aura_core::AuraStorage::new(dir.path()).unwrap();

    let records: Vec<aura_core::StoredRecord> = (0..50)
        .map(|i| aura_core::StoredRecord {
            id: format!("b_{}", i),
            dna: "general".to_string(),
            timestamp: i as f64,
            intensity: 1.0,
            stability: 1.0,
            decay_velocity: 0.01,
            entropy: 0.0,
            sdr_indices: vec![i as u16],
            text: format!("Batch {}", i),
            offset: 0,
        })
        .collect();

    let written = storage.append_batch(&records).unwrap();
    assert_eq!(written, 50);
    assert_eq!(storage.count(), 50);
}

#[test]
fn test_storage_delete() {
    let dir = tempdir().unwrap();
    let storage = aura_core::AuraStorage::new(dir.path()).unwrap();

    let record = aura_core::StoredRecord {
        id: "del_me".to_string(),
        dna: "general".to_string(),
        timestamp: 1.0,
        intensity: 1.0,
        stability: 1.0,
        decay_velocity: 0.0,
        entropy: 0.0,
        sdr_indices: vec![1],
        text: "Delete me".to_string(),
        offset: 0,
    };
    storage.append(&record).unwrap();
    assert_eq!(storage.count(), 1);

    assert!(storage.delete("del_me"));
    assert_eq!(storage.count(), 0);
    assert!(storage.get_header("del_me").is_none());
    assert!(!storage.delete("nonexistent"));
}

// ═══════════════════════════════════════════
// Index Tests
// ═══════════════════════════════════════════

#[test]
fn test_index_add_search() {
    let dir = tempdir().unwrap();
    let index = InvertedIndex::new(dir.path());

    index.add("doc_1", &[10, 20, 30]);
    index.add("doc_2", &[20, 30, 40]);
    index.add("doc_3", &[50, 60, 70]);

    let results = index.search(&[20, 30], 10, 1);
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert!(ids.contains(&"doc_1"));
    assert!(ids.contains(&"doc_2"));
    assert!(!ids.contains(&"doc_3"));
}

#[test]
fn test_index_save_load() {
    let dir = tempdir().unwrap();

    {
        let index = InvertedIndex::new(dir.path());
        index.add("a", &[1, 2, 3]);
        index.add("b", &[2, 3, 4]);
        index.save().unwrap();
    }

    let index2 = InvertedIndex::new(dir.path());
    index2.load().unwrap();
    let results = index2.search(&[2, 3], 10, 1);
    assert_eq!(results.len(), 2);
}

#[test]
fn test_index_remove() {
    let dir = tempdir().unwrap();
    let index = InvertedIndex::new(dir.path());

    index.add("x", &[1, 2]);
    index.add("y", &[2, 3]);

    assert!(index.remove("x"));
    let results = index.search(&[1, 2], 10, 1);
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert!(!ids.contains(&"x"));
}

// ═══════════════════════════════════════════
// AuraMemory Integration Tests
// ═══════════════════════════════════════════

#[test]
fn test_memory_process_and_retrieve() {
    let dir = tempdir().unwrap();
    let mem = AuraMemory::new(dir.path()).unwrap();

    mem.process("Rust is a systems programming language").unwrap();
    mem.process("Python is used for machine learning").unwrap();
    mem.process("Bananas are a yellow fruit").unwrap();

    let results = mem.retrieve("programming language", 5).unwrap();
    assert!(!results.is_empty());
    // The top result should relate to programming
    assert!(results[0].contains("programming") || results[0].contains("Rust") || results[0].contains("Python"));
}

#[test]
fn test_memory_batch_ingest() {
    let dir = tempdir().unwrap();
    let mem = AuraMemory::new(dir.path()).unwrap();

    let texts: Vec<String> = (0..100)
        .map(|i| format!("Record number {}", i))
        .collect();
    let count = mem.ingest_batch(texts).unwrap();
    assert_eq!(count, 100);
    assert_eq!(mem.count(), 100);
}

#[test]
fn test_memory_delete() {
    let dir = tempdir().unwrap();
    let mem = AuraMemory::new(dir.path()).unwrap();

    let id = mem.process("To be deleted").unwrap();
    assert_eq!(mem.count(), 1);

    assert!(mem.delete(&id));
    assert_eq!(mem.count(), 0);
}

#[test]
fn test_memory_flush_and_reopen() {
    let dir = tempdir().unwrap();

    {
        let mem = AuraMemory::new(dir.path()).unwrap();
        mem.process("Persistent memory test").unwrap();
        mem.flush().unwrap();
    }

    let mem2 = AuraMemory::new(dir.path()).unwrap();
    assert_eq!(mem2.count(), 1);
    let results = mem2.retrieve("persistent memory", 5).unwrap();
    assert!(!results.is_empty());
}

#[test]
fn test_memory_retrieve_full() {
    let dir = tempdir().unwrap();
    let mem = AuraMemory::new(dir.path()).unwrap();

    mem.process("Alpha centauri is a star system").unwrap();
    mem.process("Beta testing is a software practice").unwrap();

    let results = mem.retrieve_full("star system", 5).unwrap();
    assert!(!results.is_empty());
    let (rec, score) = &results[0];
    assert!(rec.text.contains("star") || rec.text.contains("Alpha"));
    assert!(*score > 0.0);
}

#[test]
fn test_memory_empty_query() {
    let dir = tempdir().unwrap();
    let mem = AuraMemory::new(dir.path()).unwrap();

    mem.process("Some data").unwrap();

    let results = mem.retrieve("", 5).unwrap();
    assert!(results.is_empty());
}

#[test]
fn test_memory_concurrent_read() {
    use std::sync::Arc;
    use std::thread;

    let dir = tempdir().unwrap();
    let mem = Arc::new(AuraMemory::new(dir.path()).unwrap());

    // Ingest some data
    let texts: Vec<String> = (0..50)
        .map(|i| format!("Concurrent test record {}", i))
        .collect();
    mem.ingest_batch(texts).unwrap();

    // Spawn readers
    let mut handles = vec![];
    for _ in 0..4 {
        let m = Arc::clone(&mem);
        handles.push(thread::spawn(move || {
            for _ in 0..100 {
                let _ = m.retrieve("concurrent test", 5).unwrap();
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
}
