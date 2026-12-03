//! Zero-copy memory-mapped `.safetensors` reader.
use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Debug, Deserialize, Clone)]
pub struct TensorInfo {
    #[allow(dead_code)]
    pub dtype: String,
    #[allow(dead_code)]
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

pub struct SafeTensors {
    mmap: Mmap,
    data_start: usize,
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            bail!("{}: file shorter than 8-byte header", path.display());
        }
        let header_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
        let data_start = 8 + header_len;
        if data_start > mmap.len() {
            bail!("{}: header length {header_len} exceeds file length", path.display());
        }
        let mut raw: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_start])?;
        raw.remove("__metadata__");
        let mut tensors = BTreeMap::new();
        for (name, v) in raw {
            let info: TensorInfo =
                serde_json::from_value(v).with_context(|| format!("parse tensor {name}"))?;
            if data_start + info.data_offsets[1] > mmap.len() {
                bail!("tensor {name} exceeds file bounds");
            }
            tensors.insert(name, info);
        }
        Ok(Self { mmap, data_start, tensors })
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        Ok(&self.mmap[self.data_start + t.data_offsets[0]..self.data_start + t.data_offsets[1]])
    }
}
