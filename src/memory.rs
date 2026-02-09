use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use anyhow::Result;

use crate::storage::{AuraStorage, StoredRecord};
use crate::index::InvertedIndex;
use crate::sdr::SDRInterpreter;
use crate::types::{AuraSynapse, Pulse, Flux};

/// Core memory engine — process, store, and retrieve memories using SDR.
pub struct AuraMemory {
    storage: Arc<AuraStorage>,
    index: Arc<InvertedIndex>,
    sdr: SDRInterpreter,
    write_counter: AtomicU64,
}

impl AuraMemory {
    /// Create a new AuraMemory instance.
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self> {
        let root = path.as_ref();
        std::fs::create_dir_all(root)?;

        let storage = Arc::new(AuraStorage::new(root)?);
        let index = Arc::new(InvertedIndex::new(root));
        let _ = index.load();

        Ok(Self {
            storage,
            index,
            sdr: SDRInterpreter::default(),
            write_counter: AtomicU64::new(0),
        })
    }

    /// Get a reference to the SDR interpreter.
    pub fn sdr(&self) -> &SDRInterpreter {
        &self.sdr
    }

    /// Get a reference to the storage engine.
    pub fn storage(&self) -> Arc<AuraStorage> {
        self.storage.clone()
    }

    /// Get a reference to the inverted index.
    pub fn index(&self) -> Arc<InvertedIndex> {
        self.index.clone()
    }

    /// Process a new text input and store it as a memory.
    /// Returns the ID of the created record.
    pub fn process(&self, text: &str) -> Result<String> {
        let text = text.trim();
        if text.is_empty() {
            return Ok("Empty input — skipped".to_string());
        }

        let sdr_indices = self.sdr.text_to_sdr(text, false);

        let new_id = format!("syn_{}", SystemTime::now()
            .duration_since(UNIX_EPOCH)?
            .as_millis());

        let syn = AuraSynapse {
            id: new_id.clone(),
            text: text.to_string(),
            sdr_indices: sdr_indices.clone(),
            pulse: Pulse {
                intensity: 1.0,
                stability: 1.0,
                decay_velocity: 0.01,
                last_resonance: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64(),
            },
            flux: Flux {
                entropy: 0.0,
                parent_id: None,
                dna: "general".to_string(),
            },
        };

        self.save_synapse(&syn)?;
        Ok(new_id)
    }

    /// Ingest a batch of texts. Returns the number of records written.
    pub fn ingest_batch(&self, texts: Vec<String>) -> Result<usize> {
        let count = texts.len();
        if count == 0 {
            return Ok(0);
        }

        let base_time = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();

        let mut records = Vec::with_capacity(count);
        let mut index_data = Vec::with_capacity(count);

        for (i, text) in texts.into_iter().enumerate() {
            let sdr_indices = self.sdr.text_to_sdr(&text, false);
            let new_id = format!("syn_{}_{}", base_time, i);

            let record = StoredRecord {
                id: new_id.clone(),
                dna: "general".to_string(),
                timestamp: (base_time as f64) / 1000.0 + (i as f64 * 0.001),
                intensity: 1.0,
                stability: 1.0,
                decay_velocity: 0.01,
                entropy: 0.0,
                sdr_indices: sdr_indices.clone(),
                text,
                offset: 0,
            };

            records.push(record);
            index_data.push((new_id, sdr_indices));
        }

        self.storage.append_batch(&records)?;
        self.index.add_batch(&index_data);
        self.write_counter.fetch_add(count as u64, Ordering::Relaxed);

        Ok(count)
    }

    /// Retrieve top-k relevant memories for a query.
    pub fn retrieve(&self, query: &str, top_k: usize) -> Result<Vec<String>> {
        let sdr_indices = self.sdr.text_to_sdr(&query.to_lowercase(), false);

        let search_buffer = (top_k * 10).max(30);
        let candidates = self.index.search(&sdr_indices, search_buffer, 1);

        let header_cache = self.storage.header_cache.read();
        let mut ranked: Vec<(Arc<crate::storage::StoredHeader>, f32)> = Vec::with_capacity(candidates.len());

        for (id, _) in candidates {
            if let Some(header) = header_cache.get(&id) {
                let similarity = self.sdr.tanimoto_sparse(&sdr_indices, &header.sdr_indices);
                if similarity >= 0.15 {
                    ranked.push((Arc::clone(header), similarity));
                }
            }
        }
        drop(header_cache);

        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        Ok(ranked.into_iter()
            .take(top_k)
            .map(|(h, _)| h.text.clone())
            .collect())
    }

    /// Retrieve top-k records with full metadata and similarity scores.
    pub fn retrieve_full(&self, query: &str, top_k: usize) -> Result<Vec<(StoredRecord, f32)>> {
        let sdr_indices = self.sdr.text_to_sdr(&query.to_lowercase(), false);

        let search_buffer = (top_k * 10).max(30);
        let candidates = self.index.search(&sdr_indices, search_buffer, 1);

        let header_cache = self.storage.header_cache.read();
        let mut ranked: Vec<(StoredRecord, f32)> = Vec::with_capacity(candidates.len());

        for (id, _) in candidates {
            if let Some(header) = header_cache.get(&id) {
                let similarity = self.sdr.tanimoto_sparse(&sdr_indices, &header.sdr_indices);
                if similarity >= 0.15 {
                    let record = StoredRecord {
                        id: header.id.clone(),
                        dna: header.dna.clone(),
                        timestamp: header.timestamp(),
                        intensity: header.intensity(),
                        stability: header.stability(),
                        decay_velocity: header.decay_velocity(),
                        entropy: header.entropy(),
                        sdr_indices: header.sdr_indices.clone(),
                        text: header.text.clone(),
                        offset: 0,
                    };
                    ranked.push((record, similarity));
                }
            }
        }
        drop(header_cache);

        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(top_k);

        Ok(ranked)
    }

    /// Delete a memory by ID.
    pub fn delete(&self, id: &str) -> bool {
        let removed = self.storage.delete(id);
        if removed {
            self.index.remove(id);
        }
        removed
    }

    /// Get total record count.
    pub fn count(&self) -> u64 {
        self.storage.count()
    }

    /// Flush all data to disk.
    pub fn flush(&self) -> Result<()> {
        self.storage.flush()?;
        self.index.save()?;
        Ok(())
    }

    fn save_synapse(&self, syn: &AuraSynapse) -> Result<()> {
        let record = StoredRecord::from_synapse(syn);
        self.storage.append(&record)?;
        self.index.add(&syn.id, &syn.sdr_indices);

        let count = self.write_counter.fetch_add(1, Ordering::Relaxed);
        if count > 0 && count % 100 == 0 {
            let _ = self.storage.flush();
            let _ = self.index.save();
        }
        Ok(())
    }
}
