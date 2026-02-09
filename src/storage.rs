use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write, BufWriter, BufReader};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::{RwLock, Mutex};
use std::collections::HashMap;
use anyhow::{Result, anyhow};

use crate::types::{AuraSynapse, Pulse, Flux};

const MAGIC_BYTES: &[u8; 4] = b"AURA";
const FORMAT_VERSION: u32 = 3;
const FILE_HEADER_SIZE: u64 = 64;

/// A memory record as stored on disk.
#[derive(Debug, Clone)]
pub struct StoredRecord {
    pub id: String,          // 32 bytes fixed
    pub dna: String,         // 16 bytes fixed
    pub timestamp: f64,
    pub intensity: f32,
    pub stability: f32,
    pub decay_velocity: f32,
    pub entropy: f32,
    pub sdr_indices: Vec<u16>,
    pub text: String,
    pub offset: u64,
}

impl StoredRecord {
    pub fn from_synapse(syn: &AuraSynapse) -> Self {
        Self {
            id: syn.id.clone(),
            dna: syn.flux.dna.clone(),
            timestamp: syn.pulse.last_resonance,
            intensity: syn.pulse.intensity,
            stability: syn.pulse.stability,
            decay_velocity: syn.pulse.decay_velocity,
            entropy: syn.flux.entropy,
            sdr_indices: syn.sdr_indices.clone(),
            text: syn.text.clone(),
            offset: 0,
        }
    }

    pub fn to_synapse(&self) -> AuraSynapse {
        AuraSynapse {
            id: self.id.clone(),
            text: self.text.clone(),
            sdr_indices: self.sdr_indices.clone(),
            pulse: Pulse {
                intensity: self.intensity,
                stability: self.stability,
                decay_velocity: self.decay_velocity,
                last_resonance: self.timestamp,
            },
            flux: Flux {
                entropy: self.entropy,
                parent_id: None,
                dna: self.dna.clone(),
            },
        }
    }

    /// Write record to a writer in binary format.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        // 1. Prepare fixed-size strings
        let mut id_bytes = [0u8; 32];
        let id_raw = self.id.as_bytes();
        let len = std::cmp::min(id_raw.len(), 32);
        id_bytes[..len].copy_from_slice(&id_raw[..len]);

        let mut dna_bytes = [0u8; 16];
        let dna_raw = self.dna.as_bytes();
        let len = std::cmp::min(dna_raw.len(), 16);
        dna_bytes[..len].copy_from_slice(&dna_raw[..len]);

        let text_bytes = self.text.as_bytes();

        // 2. Write Header
        writer.write_all(&id_bytes)?;
        writer.write_all(&dna_bytes)?;
        writer.write_f64::<LittleEndian>(self.timestamp)?;
        writer.write_f32::<LittleEndian>(self.intensity)?;
        writer.write_f32::<LittleEndian>(self.stability)?;
        writer.write_f32::<LittleEndian>(self.decay_velocity)?;
        writer.write_f32::<LittleEndian>(self.entropy)?;
        writer.write_u16::<LittleEndian>(self.sdr_indices.len() as u16)?;
        writer.write_u32::<LittleEndian>(text_bytes.len() as u32)?;
        writer.write_u8(0x00)?; // plaintext flag

        // 3. Write SDR Indices
        for &idx in &self.sdr_indices {
            writer.write_u16::<LittleEndian>(idx)?;
        }

        // 4. Write Text
        writer.write_all(text_bytes)?;

        Ok(())
    }

    /// Read record from a reader.
    pub fn read_from<R: Read>(reader: &mut R, offset: u64) -> Result<Self> {
        // 1. Read Header
        let mut id_bytes = [0u8; 32];
        if let Err(e) = reader.read_exact(&mut id_bytes) {
            return Err(anyhow!("Failed to read ID at offset {}: {}", offset, e));
        }
        let id = String::from_utf8_lossy(&id_bytes).trim_matches('\0').to_string();

        let mut dna_bytes = [0u8; 16];
        reader.read_exact(&mut dna_bytes)?;
        let dna = String::from_utf8_lossy(&dna_bytes).trim_matches('\0').to_string();

        let timestamp = reader.read_f64::<LittleEndian>()?;
        let intensity = reader.read_f32::<LittleEndian>()?;
        let stability = reader.read_f32::<LittleEndian>()?;
        let decay_velocity = reader.read_f32::<LittleEndian>()?;
        let entropy = reader.read_f32::<LittleEndian>()?;
        let sdr_count = reader.read_u16::<LittleEndian>()?;
        let text_len = reader.read_u32::<LittleEndian>()?;

        // Skip encryption flag byte
        let _flag = reader.read_u8().unwrap_or(0);

        // 2. Read SDR Indices
        let mut sdr_indices = Vec::with_capacity(sdr_count as usize);
        for i in 0..sdr_count {
            match reader.read_u16::<LittleEndian>() {
                Ok(idx) => sdr_indices.push(idx),
                Err(e) => return Err(anyhow!("Failed to read SDR bit {} at offset {}: {}", i, offset, e)),
            }
        }

        // 3. Read Text
        let mut text_bytes = vec![0u8; text_len as usize];
        if let Err(e) = reader.read_exact(&mut text_bytes) {
             return Err(anyhow!("Failed to read text of len {} at offset {}: {}", text_len, offset, e));
        }

        let text = String::from_utf8(text_bytes).unwrap_or_else(|_| "<invalid utf8>".to_string());

        Ok(Self {
            id,
            dna,
            timestamp,
            intensity,
            stability,
            decay_velocity,
            entropy,
            sdr_indices,
            text,
            offset,
        })
    }
}

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

/// In-memory header for fast retrieval (no disk I/O).
#[derive(Debug)]
pub struct StoredHeader {
    pub id: String,
    pub dna: String,
    pub timestamp: AtomicU64,
    pub intensity: AtomicU32,
    pub stability: AtomicU32,
    pub decay_velocity: AtomicU32,
    pub entropy: AtomicU32,
    pub sdr_indices: Vec<u16>,
    pub text: String,
}

impl StoredHeader {
    pub fn intensity(&self) -> f32 {
        f32::from_bits(self.intensity.load(Ordering::Relaxed))
    }

    pub fn set_intensity(&self, val: f32) {
        self.intensity.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn stability(&self) -> f32 {
        f32::from_bits(self.stability.load(Ordering::Relaxed))
    }

    pub fn set_stability(&self, val: f32) {
        self.stability.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn timestamp(&self) -> f64 {
        f64::from_bits(self.timestamp.load(Ordering::Relaxed))
    }

    pub fn set_timestamp(&self, val: f64) {
        self.timestamp.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn decay_velocity(&self) -> f32 {
        f32::from_bits(self.decay_velocity.load(Ordering::Relaxed))
    }

    pub fn entropy(&self) -> f32 {
        f32::from_bits(self.entropy.load(Ordering::Relaxed))
    }
}

impl StoredHeader {
    pub fn from_record(record: &StoredRecord) -> Arc<Self> {
        Arc::new(Self {
            id: record.id.clone(),
            dna: record.dna.clone(),
            timestamp: AtomicU64::new(record.timestamp.to_bits()),
            intensity: AtomicU32::new(record.intensity.to_bits()),
            stability: AtomicU32::new(record.stability.to_bits()),
            decay_velocity: AtomicU32::new(record.decay_velocity.to_bits()),
            entropy: AtomicU32::new(record.entropy.to_bits()),
            sdr_indices: record.sdr_indices.clone(),
            text: record.text.clone(),
        })
    }
}

/// Append-only binary storage engine.
pub struct AuraStorage {
    _path: PathBuf,
    file_path: PathBuf,
    offsets: RwLock<HashMap<String, u64>>,
    record_count: RwLock<u64>,
    writer: Mutex<BufWriter<File>>,
    dirty_header: Mutex<bool>,
    needs_flush: Mutex<bool>,
    reader: Mutex<File>,
    pub header_cache: RwLock<HashMap<String, Arc<StoredHeader>>>,
}

impl AuraStorage {
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        std::fs::create_dir_all(&path)?;
        let file_path = path.join("brain.aura");

        let exists = file_path.exists();

        if !exists {
            Self::write_initial_header(&file_path)?;
        }

        let reader_file = File::open(&file_path)?;
        let writer_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&file_path)?;

        let writer = Mutex::new(BufWriter::new(writer_file));

        let storage = Self {
            _path: path,
            file_path,
            offsets: RwLock::new(HashMap::new()),
            record_count: RwLock::new(0),
            writer,
            dirty_header: Mutex::new(false),
            needs_flush: Mutex::new(false),
            reader: Mutex::new(reader_file),
            header_cache: RwLock::new(HashMap::new()),
        };

        if exists {
            storage.read_header()?;
            storage.rebuild_index()?;
        }

        Ok(storage)
    }

    fn write_initial_header(path: &Path) -> Result<()> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);

        writer.write_all(MAGIC_BYTES)?;
        writer.write_u32::<LittleEndian>(FORMAT_VERSION)?;
        writer.write_u64::<LittleEndian>(0)?;

        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64();
        writer.write_f64::<LittleEndian>(now)?;

        writer.write_all(&[0u8; 40])?;
        writer.flush()?;

        Ok(())
    }

    fn read_header(&self) -> Result<()> {
        let mut file = File::open(&self.file_path)?;
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;

        if &magic != MAGIC_BYTES {
            return Err(anyhow!("Invalid magic bytes"));
        }

        let version = file.read_u32::<LittleEndian>()?;
        if version > FORMAT_VERSION {
            return Err(anyhow!("Unsupported version: {}", version));
        }

        let count = file.read_u64::<LittleEndian>()?;
        *self.record_count.write() = count;

        Ok(())
    }

    fn rebuild_index(&self) -> Result<()> {
        let mut file = BufReader::new(File::open(&self.file_path)?);
        file.seek(SeekFrom::Start(FILE_HEADER_SIZE))?;

        let mut offsets = self.offsets.write();
        let mut header_cache = self.header_cache.write();

        offsets.clear();
        header_cache.clear();

        let mut count = 0;
        let len = file.get_ref().metadata()?.len();

        while file.stream_position()? < len {
            let offset = file.stream_position()?;

            let mut id_bytes = [0u8; 32];
            if file.read_exact(&mut id_bytes).is_err() {
                break;
            }
            let id = String::from_utf8_lossy(&id_bytes).trim_matches('\0').to_string();

            let mut dna_bytes = [0u8; 16];
            file.read_exact(&mut dna_bytes)?;
            let dna = String::from_utf8_lossy(&dna_bytes).trim_matches('\0').to_string();

            let timestamp = file.read_f64::<LittleEndian>()?;
            let intensity = file.read_f32::<LittleEndian>()?;
            let stability = file.read_f32::<LittleEndian>()?;
            let decay_velocity = file.read_f32::<LittleEndian>()?;
            let entropy = file.read_f32::<LittleEndian>()?;

            let sdr_count = file.read_u16::<LittleEndian>()?;
            let text_len = file.read_u32::<LittleEndian>()?;
            let _flag = file.read_u8().unwrap_or(0);

            let mut sdr_indices = Vec::with_capacity(sdr_count as usize);
            for _ in 0..sdr_count {
                sdr_indices.push(file.read_u16::<LittleEndian>()?);
            }

            let mut text_bytes = vec![0u8; text_len as usize];
            if file.read_exact(&mut text_bytes).is_err() {
                 break;
            }

            let text = String::from_utf8(text_bytes).unwrap_or_default();

            header_cache.insert(id.clone(), Arc::new(StoredHeader {
                id: id.clone(),
                dna,
                timestamp: AtomicU64::new(timestamp.to_bits()),
                intensity: AtomicU32::new(intensity.to_bits()),
                stability: AtomicU32::new(stability.to_bits()),
                decay_velocity: AtomicU32::new(decay_velocity.to_bits()),
                entropy: AtomicU32::new(entropy.to_bits()),
                sdr_indices,
                text,
            }));

            offsets.insert(id, offset);
            count += 1;
        }

        *self.record_count.write() = count;
        Ok(())
    }

    /// Append a record to storage.
    pub fn append(&self, record: &StoredRecord) -> Result<u64> {
        let mut writer = self.writer.lock();

        let offset = writer.seek(SeekFrom::End(0))?;

        if let Err(e) = record.write_to(&mut *writer) {
            tracing::error!("Failed to write record {}: {}", record.id, e);
            return Err(e);
        }

        self.offsets.write().insert(record.id.clone(), offset);
        self.header_cache.write().insert(record.id.clone(), StoredHeader::from_record(record));

        *self.record_count.write() += 1;
        *self.dirty_header.lock() = true;
        *self.needs_flush.lock() = true;

        Ok(offset)
    }

    /// Append multiple records in a single lock acquisition.
    pub fn append_batch(&self, records: &[StoredRecord]) -> Result<usize> {
        if records.is_empty() {
            return Ok(0);
        }

        let mut writer = self.writer.lock();
        let mut offsets = self.offsets.write();
        let mut header_cache = self.header_cache.write();

        let mut written = 0;

        for record in records {
            let offset = writer.seek(SeekFrom::End(0))?;

            if let Err(e) = record.write_to(&mut *writer) {
                tracing::error!("Failed to write record {}: {}", record.id, e);
                continue;
            }

            offsets.insert(record.id.clone(), offset);
            header_cache.insert(record.id.clone(), StoredHeader::from_record(record));

            written += 1;
        }

        *self.record_count.write() += written as u64;
        *self.dirty_header.lock() = true;
        *self.needs_flush.lock() = true;

        Ok(written)
    }

    /// Flush all buffered writes to disk.
    pub fn flush(&self) -> Result<()> {
        let mut writer = self.writer.lock();
        writer.flush()?;
        *self.needs_flush.lock() = false;

        let mut dirty = self.dirty_header.lock();
        if *dirty {
            let count = *self.record_count.read();
            writer.seek(SeekFrom::Start(8))?;
            writer.write_u64::<LittleEndian>(count)?;
            writer.flush()?;
            writer.seek(SeekFrom::End(0))?;
            *dirty = false;
        }

        Ok(())
    }

    /// Read a record from disk by ID.
    pub fn read(&self, id: &str) -> Result<Option<StoredRecord>> {
        let offset = {
            let offsets = self.offsets.read();
            match offsets.get(id) {
                Some(&o) => o,
                None => return Ok(None),
            }
        };

        {
            let mut needs = self.needs_flush.lock();
            if *needs {
                self.writer.lock().flush()?;
                *needs = false;
            }
        }

        let mut file = self.reader.lock();
        file.seek(SeekFrom::Start(offset))?;
        let mut reader = BufReader::new(&mut *file);

        let record = StoredRecord::read_from(&mut reader, offset)?;
        Ok(Some(record))
    }

    /// Get header from RAM cache (no disk I/O).
    pub fn get_header(&self, id: &str) -> Option<Arc<StoredHeader>> {
        self.header_cache.read().get(id).cloned()
    }

    /// Soft-delete a record (removes from index, data remains on disk).
    pub fn delete(&self, id: &str) -> bool {
        let mut offsets = self.offsets.write();
        if offsets.remove(id).is_some() {
            self.header_cache.write().remove(id);
            let mut count = self.record_count.write();
            if *count > 0 {
                *count -= 1;
            }
            true
        } else {
            false
        }
    }

    /// Get the number of active records.
    pub fn count(&self) -> u64 {
        *self.record_count.read()
    }

    /// Get all active record IDs.
    pub fn get_all_ids(&self) -> Vec<String> {
        self.offsets.read().keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_storage_cycle() -> Result<()> {
        let dir = tempdir()?;
        let storage = AuraStorage::new(dir.path())?;

        let record = StoredRecord {
            id: "test_id_1".to_string(),
            dna: "general".to_string(),
            timestamp: 123456789.0,
            intensity: 5.5,
            stability: 1.0,
            decay_velocity: 0.1,
            entropy: 0.2,
            sdr_indices: vec![1, 10, 100, 2000],
            text: "Hello Rust Storage".to_string(),
            offset: 0,
        };

        storage.append(&record)?;

        let loaded = storage.read("test_id_1")?.expect("Should find record");

        assert_eq!(loaded.id, record.id);
        assert_eq!(loaded.text, record.text);
        assert_eq!(loaded.sdr_indices, record.sdr_indices);
        assert_eq!(loaded.intensity, record.intensity);

        Ok(())
    }

    #[test]
    fn test_batch_append() -> Result<()> {
        let dir = tempdir()?;
        let storage = AuraStorage::new(dir.path())?;

        let records: Vec<StoredRecord> = (0..100).map(|i| StoredRecord {
            id: format!("batch_{}", i),
            dna: "general".to_string(),
            timestamp: i as f64,
            intensity: 1.0,
            stability: 1.0,
            decay_velocity: 0.01,
            entropy: 0.0,
            sdr_indices: vec![i as u16, (i + 1) as u16],
            text: format!("Record {}", i),
            offset: 0,
        }).collect();

        let written = storage.append_batch(&records)?;
        assert_eq!(written, 100);
        assert_eq!(storage.count(), 100);

        let loaded = storage.read("batch_50")?.expect("Should find record");
        assert_eq!(loaded.text, "Record 50");

        Ok(())
    }

    #[test]
    fn test_reopen() -> Result<()> {
        let dir = tempdir()?;

        {
            let storage = AuraStorage::new(dir.path())?;
            let record = StoredRecord {
                id: "persist_1".to_string(),
                dna: "general".to_string(),
                timestamp: 1.0,
                intensity: 1.0,
                stability: 1.0,
                decay_velocity: 0.01,
                entropy: 0.0,
                sdr_indices: vec![1, 2, 3],
                text: "Persistent memory".to_string(),
                offset: 0,
            };
            storage.append(&record)?;
            storage.flush()?;
        }

        let storage2 = AuraStorage::new(dir.path())?;
        assert_eq!(storage2.count(), 1);
        let header = storage2.get_header("persist_1").expect("Should find in cache");
        assert_eq!(header.text, "Persistent memory");

        Ok(())
    }

    #[test]
    fn test_delete() -> Result<()> {
        let dir = tempdir()?;
        let storage = AuraStorage::new(dir.path())?;

        let record = StoredRecord {
            id: "del_1".to_string(),
            dna: "general".to_string(),
            timestamp: 1.0,
            intensity: 1.0,
            stability: 1.0,
            decay_velocity: 0.01,
            entropy: 0.0,
            sdr_indices: vec![1, 2],
            text: "To be deleted".to_string(),
            offset: 0,
        };
        storage.append(&record)?;
        assert_eq!(storage.count(), 1);

        assert!(storage.delete("del_1"));
        assert_eq!(storage.count(), 0);
        assert!(storage.get_header("del_1").is_none());

        Ok(())
    }
}
