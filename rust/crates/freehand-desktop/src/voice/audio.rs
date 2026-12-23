use super::{
    gigaam::{Recognizer, RATE},
    Job,
};
use anyhow::{bail, ensure, Context, Result};
use cpal::{
    traits::{DeviceTrait, HostTrait, StreamTrait},
    FromSample, Sample, SampleFormat, SizedSample,
};
use rubato::{FftFixedInOut, Resampler};
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError, SyncSender},
        Arc,
    },
    time::{Duration, Instant},
};
use tauri::ipc::Channel;

const LIMIT: Duration = Duration::from_secs(300);

fn mono<T: Sample>(data: &[T], channels: usize) -> Vec<f32>
where
    f32: FromSample<T>,
{
    data.chunks_exact(channels)
        .map(|frame| frame.iter().map(|&s| s.to_sample::<f32>()).sum::<f32>() / channels as f32)
        .collect()
}

fn capture<T: SizedSample>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    tx: SyncSender<Vec<f32>>,
    failed: Arc<AtomicBool>,
) -> Result<cpal::Stream>
where
    f32: FromSample<T>,
{
    let channels = config.channels as usize;
    let overflow = failed.clone();
    // Never block the audio callback on inference or let slow hardware build up unbounded audio.
    Ok(device.build_input_stream(
        config,
        move |data: &[T], _| {
            if tx.try_send(mono(data, channels)).is_err() {
                overflow.store(true, Ordering::Relaxed);
            }
        },
        move |err| {
            if !matches!(
                err.kind(),
                cpal::ErrorKind::RealtimeDenied | cpal::ErrorKind::Xrun
            ) {
                failed.store(true, Ordering::Relaxed);
            }
        },
        None,
    )?)
}

struct Resample {
    filter: FftFixedInOut<f32>,
    pending: Vec<f32>,
}

impl Resample {
    fn new(rate: usize) -> Result<Self> {
        Ok(Self {
            filter: FftFixedInOut::new(rate, RATE, rate / 100, 1)?,
            pending: Vec::new(),
        })
    }

    fn convert(&mut self, data: &[f32]) -> Result<Vec<f32>> {
        self.pending.extend_from_slice(data);
        let n = self.filter.input_frames_next();
        let mut out = Vec::new();
        for chunk in self.pending.chunks_exact(n) {
            out.append(&mut self.filter.process(&[chunk], None)?[0]);
        }
        self.pending.drain(..self.pending.len() / n * n);
        Ok(out)
    }
}

pub fn listen(mut model: Recognizer, job: &Job, updates: Channel<Value>) -> Result<Value> {
    let device = cpal::default_host()
        .default_input_device()
        .context("No default microphone found")?;
    let config = device
        .default_input_config()
        .context("Check microphone access in system settings")?;
    let mut resample = Resample::new(config.sample_rate() as usize)?;
    let (tx, rx) = mpsc::sync_channel(128);
    let failed = Arc::new(AtomicBool::new(false));
    let start = |format| match format {
        SampleFormat::F32 => capture::<f32>(&device, config.config(), tx, failed.clone()),
        SampleFormat::I16 => capture::<i16>(&device, config.config(), tx, failed.clone()),
        SampleFormat::U16 => capture::<u16>(&device, config.config(), tx, failed.clone()),
        SampleFormat::I32 => capture::<i32>(&device, config.config(), tx, failed.clone()),
        _ => bail!("Unsupported microphone format: {format}"),
    };
    let stream = start(config.sample_format())
        .context("Cannot open microphone. Check system permissions")?;
    if job.cancel.is_cancelled() {
        return Ok(Value::Null);
    }
    stream
        .play()
        .context("Cannot start microphone. Check system permissions")?;
    let started = Instant::now();
    let mut last_packet = started;
    let mut last_update = started;
    let mut peak = 0.0_f32;
    let mut sent = 0;
    updates.send(json!({"listening": true}))?;
    while !job.finish.load(Ordering::Relaxed) && started.elapsed() < LIMIT {
        if job.cancel.is_cancelled() {
            return Ok(Value::Null);
        }
        ensure!(
            !failed.load(Ordering::Relaxed),
            "Microphone stream interrupted or overloaded"
        );
        let samples = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(samples) => samples,
            Err(RecvTimeoutError::Timeout) if last_packet.elapsed() < Duration::from_secs(5) => {
                continue
            }
            Err(_) => {
                bail!("No microphone data. Check system permissions and the default input device")
            }
        };
        last_packet = Instant::now();
        peak = samples.iter().fold(peak, |v, s| v.max(s.abs()));
        let text = model.push(&resample.convert(&samples)?)?;
        if last_update.elapsed() >= Duration::from_millis(80) {
            let mut update = json!({"listening": true, "level": peak.sqrt().min(1.0)});
            if text.len() != sent {
                update["text"] = json!(text);
                sent = text.len();
            }
            updates.send(update)?;
            last_update = Instant::now();
            peak = 0.0;
        }
    }
    drop(stream);
    for samples in rx.try_iter() {
        if job.cancel.is_cancelled() {
            return Ok(Value::Null);
        }
        model.push(&resample.convert(&samples)?)?;
    }
    // Flush both the incomplete resampling block and the filter's half-block delay.
    let silence = vec![0.0; resample.filter.input_frames_next() * 2];
    model.push(&resample.convert(&silence)?)?;
    Ok(json!({"text": model.finish()?}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_and_resampling_preserve_packet_boundaries() -> Result<()> {
        assert_eq!(mono(&[16384_i16, 0, -8192, 8192], 2), vec![0.25, 0.0]);
        for rate in [16_000, 44_100, 48_000] {
            let wave = vec![0.25; rate / 10];
            let mut converter = Resample::new(rate)?;
            let mut actual = Vec::new();
            for packet in wave.chunks(127) {
                actual.extend(converter.convert(packet)?);
            }
            assert_eq!(actual.len(), RATE / 10);
            assert_eq!(actual, Resample::new(rate)?.convert(&wave)?);
            assert!((actual[RATE / 20] - 0.25).abs() < 0.001);
        }
        Ok(())
    }
}
