/*
Streaming ASR-only transcription with Nemotron (no length limit)

Download the Nemotron model files (place in ./nemotron/ directory):
  mkdir -p nemotron
  cd nemotron
  wget https://huggingface.co/altunenes/parakeet-rs/resolve/main/nemotron-speech-streaming-en-0.6b/encoder.onnx
  wget https://huggingface.co/altunenes/parakeet-rs/resolve/main/nemotron-speech-streaming-en-0.6b/encoder.onnx.data
  wget https://huggingface.co/altunenes/parakeet-rs/resolve/main/nemotron-speech-streaming-en-0.6b/decoder_joint.onnx
  wget https://huggingface.co/altunenes/parakeet-rs/resolve/main/nemotron-speech-streaming-en-0.6b/tokenizer.model
  cd ..

Build a standalone binary:
  cargo build --release --example asr_streaming
  Binary will be at: target/release/examples/asr_streaming

For Mac Metal acceleration (recommended):
  cargo build --release --example asr_streaming --features webgpu

Usage:
  ./asr_streaming <audio.wav>
  Output: <audio.wav>.json written next to the input file

  cargo run --release --example asr_streaming <audio.wav>

Requirements:
- Audio must be 16kHz WAV (mono or stereo)
- Model files must be in ./nemotron/ directory

Advantages over TDT:
- No audio length limit (streaming)
- Cache-aware stateful processing
- Handles hours-long audio natively
- Real-time capable (560ms chunks)

Note: Nemotron is English-only. For multilingual, use TDT with chunking.
*/

use parakeet_rs::Nemotron;
use std::env;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start_time = Instant::now();
    let args: Vec<String> = env::args().collect();
    let audio_path = args
        .get(1)
        .expect("Please specify audio file: cargo run --example asr_streaming <audio.wav>");

    eprintln!("Loading audio: {}", audio_path);

    let mut reader = hound::WavReader::open(audio_path)?;
    let spec = reader.spec();

    if spec.sample_rate != 16000 {
        return Err(format!("Expected 16kHz audio, got {}Hz", spec.sample_rate).into());
    }

    let mut audio: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| s.map(|s| s as f32 / 32768.0))
            .collect::<Result<Vec<_>, _>>()?,
    };

    // Convert to mono if needed
    if spec.channels > 1 {
        audio = audio
            .chunks(spec.channels as usize)
            .map(|c| c.iter().sum::<f32>() / spec.channels as f32)
            .collect();
    }

    // Normalize
    let max_val = audio.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    if max_val > 1e-6 {
        for s in &mut audio {
            *s /= max_val + 1e-5;
        }
    }

    let duration = audio.len() as f32 / 16000.0;
    eprintln!("Audio: {:.1}s", duration);

    eprintln!("Loading Nemotron model from ./nemotron/");
    let mut model = Nemotron::from_pretrained("./nemotron", None)?;

    eprintln!("Transcribing (streaming)...");

    // 560ms chunks at 16kHz = 8960 samples
    let chunk_size = 8960;
    let mut last_progress = 0.0;
    let mut samples_processed = 0usize;

    for chunk in audio.chunks(chunk_size) {
        let chunk_vec = if chunk.len() < chunk_size {
            let mut p = chunk.to_vec();
            p.resize(chunk_size, 0.0);
            p
        } else {
            chunk.to_vec()
        };

        model.transcribe_chunk(&chunk_vec)?;
        samples_processed += chunk.len();

        // Progress indicator
        let progress = samples_processed as f32 / audio.len() as f32 * 100.0;
        if progress - last_progress >= 5.0 {
            eprintln!("Progress: {:.0}%", progress.min(100.0));
            last_progress = progress;
        }
    }

    // Flush remaining audio
    for _ in 0..3 {
        model.transcribe_chunk(&vec![0.0; chunk_size])?;
    }

    let transcript = model.get_transcript();

    // Print final transcript
    println!("{}", transcript);

    let elapsed = start_time.elapsed();
    eprintln!(
        "Done in {:.2}s (RTF: {:.2}x)",
        elapsed.as_secs_f32(),
        duration / elapsed.as_secs_f32()
    );

    // Output path: audio.wav -> audio.wav.json
    let output_path = format!("{}.json", audio_path);

    // Write JSON output
    let json_output = serde_json::json!({
        "audio": audio_path,
        "duration": duration,
        "text": transcript,
        "model": "nemotron-speech-streaming-en-0.6b"
    });

    let mut file = File::create(&output_path)?;
    file.write_all(serde_json::to_string_pretty(&json_output)?.as_bytes())?;
    eprintln!("Saved: {}", output_path);

    Ok(())
}
