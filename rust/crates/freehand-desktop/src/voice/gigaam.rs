//! GigaAM v4 E2E RNN-T, 160 ms streaming export. All caches belong to one utterance.
use anyhow::{ensure, Context, Result};
use ort::{
    environment::Environment,
    session::Session,
    value::{DynValue, Tensor},
};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::{
    f32::consts::TAU,
    fs,
    path::Path,
    sync::{Arc, LazyLock},
};

pub const RATE: usize = 16_000;
const HOP: usize = RATE / 100;
const WINDOW: usize = HOP * 2;
const BANDS: usize = 64;
const FRAMES: usize = 16;
const CHUNK: usize = HOP * FRAMES;
const CONTEXT: i64 = 4; // 4x subsampling in frontend.onnx
const BLANK: usize = 1024;

struct Mel {
    fft: Arc<dyn Fft<f32>>,
    hann: [f32; WINDOW],
    filters: Vec<Vec<(usize, f32)>>,
}

impl Mel {
    fn new() -> Self {
        // Match the training frontend: periodic Hann, center=false, unnormalized HTK triangles.
        let max_mel = 2595.0 * (1.0 + RATE as f32 / 1400.0).log10();
        let edges: Vec<_> = (0..BANDS + 2)
            .map(|i| {
                let mel = max_mel * i as f32 / (BANDS + 1) as f32;
                700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
            })
            .collect();
        let filters = edges
            .windows(3)
            .map(|e| {
                (0..=WINDOW / 2)
                    .filter_map(|i| {
                        let hz = (i * RATE) as f32 / WINDOW as f32;
                        let weight = ((hz - e[0]) / (e[1] - e[0])).min((e[2] - hz) / (e[2] - e[1]));
                        (weight > 0.0).then_some((i, weight))
                    })
                    .collect()
            })
            .collect();
        Self {
            fft: FftPlanner::new().plan_fft_forward(WINDOW),
            hann: std::array::from_fn(|i| 0.5 - 0.5 * (TAU * i as f32 / WINDOW as f32).cos()),
            filters,
        }
    }

    fn features(&self, pcm: &[f32]) -> Vec<f32> {
        let mut features = vec![0.0; BANDS * FRAMES];
        let mut spectrum = [Complex32::default(); WINDOW];
        for (frame, wave) in pcm.windows(WINDOW).step_by(HOP).take(FRAMES).enumerate() {
            for i in 0..WINDOW {
                spectrum[i] = Complex32::new(wave[i] * self.hann[i], 0.0);
            }
            self.fft.process(&mut spectrum);
            for (band, filter) in self.filters.iter().enumerate() {
                let energy: f32 = filter
                    .iter()
                    .map(|&(i, w)| spectrum[i].norm_sqr() * w)
                    .sum();
                features[band * FRAMES + frame] = energy.clamp(1e-9, 1e9).ln();
            }
        }
        features
    }
}

fn session(env: &Environment, file: &Path, threads: usize) -> ort::Result<Session> {
    Session::builder(env)?
        .with_intra_threads(threads)?
        .with_intra_op_spinning(false)?
        .commit_from_file(file)
}

fn number(x: i64) -> ort::Result<DynValue> {
    Ok(Tensor::from_array(([1], vec![x]))?.into_dyn())
}

// Each graph returns the state for the next chunk after its ordinary outputs. Keep the
// ONNX allocations themselves: copying the 54 encoder tensors on every step is costly.
struct Recurrent {
    graph: Session,
    state: Vec<DynValue>,
}

impl Recurrent {
    fn load(env: &Environment, file: &Path, threads: usize, first_cache: usize) -> Result<Self> {
        let graph = session(env, file, threads)?;
        let mut state = Vec::new();
        for input in &graph.inputs()[first_cache..] {
            let shape = input
                .dtype()
                .tensor_shape()
                .context("missing cache shape")?;
            let dims: Vec<_> = shape.iter().map(|&d| d.max(1) as usize).collect();
            let zeros = vec![0.0_f32; dims.iter().product()];
            state.push(Tensor::from_array((dims, zeros))?.into_dyn());
        }
        Ok(Self { graph, state })
    }

    fn run(&mut self, inputs: Vec<DynValue>, outputs: usize) -> Result<Vec<DynValue>> {
        let values: Vec<_> = inputs.iter().chain(&self.state).map(Into::into).collect();
        let mut result: Vec<_> = self
            .graph
            .run(values.as_slice())?
            .into_iter()
            .map(|(_, v)| v)
            .collect();
        self.state = result.split_off(outputs);
        Ok(result)
    }
}

pub struct Recognizer {
    mel: Mel,
    pcm: Vec<f32>,
    frontend: Recurrent,
    encoder: Recurrent,
    decoder: Recurrent,
    joint: Session,
    prediction: Tensor<f32>,
    pieces: Vec<String>,
    text: String,
}

fn predict(decoder: &mut Recurrent, token: usize) -> Result<Tensor<f32>> {
    let x = Tensor::from_array(([1, 1], vec![token as i64]))?;
    let output = decoder.run(vec![x.into_dyn()], 1)?;
    let (_, values) = output[0].try_extract_tensor::<f32>()?;
    Ok(Tensor::from_array(([1, 320, 1], values.to_vec()))?)
}

impl Recognizer {
    pub fn load(dir: &Path) -> Result<Self> {
        // ort permits only one environment per process, even after the last session is dropped.
        static ENV: LazyLock<ort::Result<Environment>> =
            LazyLock::new(|| ort::init().with_telemetry(false).build());
        let env = ENV.as_ref()?;
        let pieces: Vec<_> = fs::read_to_string(dir.join("pieces.txt"))?
            .lines()
            .map(|s| s.replace('▁', " "))
            .collect();
        ensure!(pieces.len() == BLANK, "invalid GigaAM vocabulary");
        let mut encoder = Recurrent::load(env, &dir.join("step.onnx"), 4, 5)?;
        // Position and visible left context precede the floating-point layer caches.
        encoder.state.splice(..0, [number(0)?, number(0)?]);
        let mut decoder = Recurrent::load(env, &dir.join("decoder.onnx"), 1, 1)?;
        let prediction = predict(&mut decoder, BLANK)?;
        Ok(Self {
            mel: Mel::new(),
            pcm: Vec::new(),
            frontend: Recurrent::load(env, &dir.join("frontend.onnx"), 1, 2)?,
            encoder,
            decoder,
            prediction,
            joint: session(env, &dir.join("joint.onnx"), 1)?,
            pieces,
            text: String::new(),
        })
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<&str> {
        self.pcm.extend_from_slice(samples);
        while self.pcm.len() >= CHUNK + HOP {
            let mel = self.mel.features(&self.pcm[..CHUNK + HOP]);
            self.pcm.drain(..CHUNK);
            let features = Tensor::from_array(([1, BANDS, FRAMES], mel))?;
            let mut input = self
                .frontend
                .run(vec![features.into_dyn(), number(FRAMES as i64)?], 2)?;
            input.push(number(CONTEXT)?);
            let result = self.encoder.run(input, 2)?;
            let (shape, encoded) = result[0].try_extract_tensor::<f32>()?;
            let frames = shape[2] as usize;
            for t in 0..frames {
                let frame: Vec<_> = encoded.chunks_exact(frames).map(|c| c[t]).collect();
                self.decode(Tensor::from_array(([1, 768, 1], frame))?)?;
            }
        }
        Ok(self.text.trim())
    }

    fn decode(&mut self, frame: Tensor<f32>) -> Result<()> {
        // A blank advances time without advancing the predictor. The checkpoint caps repeats at ten.
        for _ in 0..10 {
            let result = self.joint.run(ort::inputs![&frame, &self.prediction])?;
            let (_, logits) = result[0].try_extract_tensor::<f32>()?;
            let (token, _) = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .context("empty logits")?;
            if token == BLANK {
                break;
            }
            self.prediction = predict(&mut self.decoder, token)?;
            if token != 0 {
                self.text.push_str(&self.pieces[token]);
            }
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<&str> {
        // Complete the overlapping window and let the transducer emit delayed words and punctuation.
        self.push(&[0.0; CHUNK * 3 + HOP])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_is_band_major_with_ten_ms_overlap() {
        let mel = Mel::new();
        let mut samples = [0.0; CHUNK + HOP];
        let floor = 1e-9_f32.ln();
        assert_eq!(mel.features(&samples), vec![floor; FRAMES * BANDS]);
        samples[HOP + 40] = 0.9;
        for band in mel.features(&samples).as_chunks::<FRAMES>().0 {
            assert!(band[0] > floor && band[1] > floor);
            assert!(band[2..].iter().all(|&x| x == floor));
        }
    }

    #[test]
    fn retry_after_invalid_vocabulary_reaches_the_model_again() -> Result<()> {
        let dir = tempfile::tempdir()?;
        fs::write(dir.path().join("pieces.txt"), "incomplete")?;
        for _ in 0..2 {
            let error = Recognizer::load(dir.path())
                .err()
                .expect("invalid vocabulary");
            assert_eq!(error.to_string(), "invalid GigaAM vocabulary");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local GigaAM weights and the upstream Russian example as 16 kHz mono f32le"]
    fn russian_example() -> Result<()> {
        let dir = std::env::var("GIGAAM_DIR")?;
        let pcm = fs::read(std::env::var("GIGAAM_PCM")?)?;
        assert!(super::super::weights::installed(Path::new(&dir)));
        let mut stream = Recognizer::load(Path::new(&dir))?;
        let packets = pcm.chunks(4 * 750);
        let midpoint = packets.len() / 2;
        for (index, packet) in packets.enumerate() {
            let samples: Vec<_> = packet
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect();
            let text = stream.push(&samples)?;
            if index == midpoint {
                assert!(
                    !text.is_empty(),
                    "no streaming preview midway through audio"
                );
            }
        }
        let text = stream.finish()?;
        assert!(text.to_lowercase().contains("лукоморья дуб зел"));
        drop(stream);
        let mut next = Recognizer::load(Path::new(&dir))?;
        assert!(next.push(&[])?.is_empty());
        Ok(())
    }
}
