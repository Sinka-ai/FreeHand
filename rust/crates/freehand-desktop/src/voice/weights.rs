//! Only these pinned, checksum-verified graphs can be passed to ONNX Runtime.
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, time::Duration};
use tokio::io::AsyncWriteExt;

const SOURCE: &str = concat!(
    "https://huggingface.co/pdasilem/gigaam-v4-rnnt-stream-int8-onnx/resolve/",
    "fc3fd5fe06ae3c3784a3b673dadc639dad0b694c"
);

struct FileSpec(&'static str, u64, &'static str);

const FILES: &[FileSpec] = &[
    FileSpec(
        "LICENSE",
        1061,
        "d02ed0afc408cb4ed5eb34b233096ad8c3db8b6751cd9385276a6725dbf92925",
    ),
    FileSpec(
        "pieces.txt",
        5961,
        "73b3f2e0d0eca5d15cf153d5611108ac8f3552926c2c58df16679ec6829a2c3d",
    ),
    FileSpec(
        "decoder.onnx",
        4599970,
        "087ea392f825547ecc707e37f091d31ab211ec3ca2ee23dd86298d07621d4545",
    ),
    FileSpec(
        "frontend.onnx",
        3228802,
        "5fd2b06f0a83b1206d88b2a32c5785bcdf261005cc176aa65b74c4d94ca3ac84",
    ),
    FileSpec(
        "joint.onnx",
        2712938,
        "4964b0a350f35c78da1d100705b83fe05dfdf95e8535b970192985385f366ed7",
    ),
    FileSpec(
        "step.onnx",
        240140760,
        "edbf6dea84cdf5fc769026db8ea2ed9cdb095c30b06d9543576d8e7b28596d30",
    ),
];

impl FileSpec {
    fn valid(&self, dir: &Path) -> bool {
        let Ok(mut file) = fs::File::open(dir.join(self.0)) else {
            return false;
        };
        let mut digest = Sha256::new();
        file.metadata()
            .is_ok_and(|m| m.is_file() && m.len() == self.1)
            && std::io::copy(&mut file, &mut digest).is_ok()
            && hex::encode(digest.finalize()) == self.2
    }
}

pub fn installed(dir: &Path) -> bool {
    FILES.iter().all(|file| file.valid(dir))
}

pub async fn install(dir: &Path, progress: impl Fn(u64) -> Result<()>) -> Result<()> {
    let client = reqwest::Client::builder()
        .https_only(true)
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()?;
    tokio::fs::create_dir_all(dir).await?;
    let total: u64 = FILES.iter().map(|f| f.1).sum();
    let mut done = 0;
    let mut last = 0;
    for spec in FILES {
        let path = dir.to_owned();
        if tokio::task::spawn_blocking(move || spec.valid(&path)).await? {
            done += spec.1;
            continue;
        }
        let mut response = client
            .get(format!("{SOURCE}/{}", spec.0))
            .send()
            .await?
            .error_for_status()
            .context("Could not download GigaAM from Hugging Face")?;
        // A cancelled or failed transfer must never replace a usable graph.
        let (file, tmp) = tempfile::NamedTempFile::new_in(dir)?.into_parts();
        let mut output = tokio::fs::File::from_std(file);
        let mut digest = Sha256::new();
        let mut size = 0;
        while let Some(bytes) = response.chunk().await? {
            size += bytes.len() as u64;
            ensure!(size <= spec.1, "Unexpected size for {}", spec.0);
            output.write_all(&bytes).await?;
            digest.update(&bytes);
            let percent = (done + size) * 100 / total;
            if percent != last {
                progress(percent)?;
                last = percent;
            }
        }
        ensure!(
            size == spec.1 && hex::encode(digest.finalize()) == spec.2,
            "Invalid checksum for {}",
            spec.0
        );
        output.flush().await?;
        drop(output);
        tmp.persist(dir.join(spec.0))?;
        done += size;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_or_corrupt_weights_are_never_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let spec = FileSpec(
            "graph",
            3,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        );
        let path = dir.path().join(spec.0);
        assert!(!installed(dir.path()));
        for (contents, valid) in [("ab", false), ("xyz", false), ("abc", true)] {
            fs::write(&path, contents).unwrap();
            assert_eq!(spec.valid(dir.path()), valid);
        }
    }
}
