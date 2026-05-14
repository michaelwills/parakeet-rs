/*
ASR-only transcription with Parakeet TDT (multilingual, SOTA)

Download the TDT model files (place in ./tdt/ directory):
  mkdir -p tdt
  cd tdt
  wget https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/encoder-model.onnx
  wget https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/encoder-model.onnx.data
  wget https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/decoder_joint-model.onnx
  wget https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/vocab.txt
  cd ..

Build a standalone binary:
  cargo build --release --example asr_only
  Binary will be at: target/release/examples/asr_only

Usage:
  ./asr_only <audio.wav>
  Output: <audio.wav>.json written next to the input file

  cargo run --release --example asr_only <audio.wav>

Requirements:
- Audio must be 16kHz WAV (mono or stereo)
- Model files must be in ./tdt/ directory

Note: TDT model has sequence length limitations (~8-10 minutes max).
For longer audio, split into chunks or use streaming models (Nemotron/EOU).
*/

use parakeet_rs::{ParakeetTDT, TimestampMode, Transcriber};
use std::env;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start_time = Instant::now();
    let args: Vec<String> = env::args().collect();
    let audio_path = args
        .get(1)
        .expect("Please specify audio file: cargo run --example asr_only <audio.wav>");

    eprintln!("Loading audio: {}", audio_path);

    let mut reader = hound::WavReader::open(audio_path)?;
    let spec = reader.spec();

    let audio: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| s.map(|s| s as f32 / 32768.0))
            .collect::<Result<Vec<_>, _>>()?,
    };

    let duration = audio.len() as f32 / spec.sample_rate as f32 / spec.channels as f32;
    eprintln!(
        "Audio: {:.1}s ({}Hz, {}ch)",
        duration, spec.sample_rate, spec.channels
    );

    if spec.sample_rate != 16000 {
        return Err(format!("Expected 16kHz audio, got {}Hz", spec.sample_rate).into());
    }

    eprintln!("Loading TDT model from ./tdt/");
    let mut parakeet = ParakeetTDT::from_pretrained("./tdt", None)?;

    eprintln!("Transcribing...");
    let result = parakeet.transcribe_samples(
        audio,
        spec.sample_rate,
        spec.channels,
        Some(TimestampMode::Sentences),
    )?;

    let elapsed = start_time.elapsed();
    eprintln!(
        "Done in {:.2}s (RTF: {:.2}x)",
        elapsed.as_secs_f32(),
        duration / elapsed.as_secs_f32()
    );

    // Print to stdout
    println!("{}", result.text);
    println!("\nSegments:");
    for segment in &result.tokens {
        println!(
            "[{:.2}s - {:.2}s] {}",
            segment.start, segment.end, segment.text
        );
    }

    // Output path: audio.wav -> audio.wav.json
    let output_path = format!("{}.json", audio_path);

    // Write JSON output
    let json_output = serde_json::json!({
        "audio": audio_path,
        "duration": duration,
        "text": result.text,
        "segments": result.tokens.iter().map(|t| serde_json::json!({
            "start": t.start,
            "end": t.end,
            "text": t.text
        })).collect::<Vec<_>>()
    });

    let mut file = File::create(&output_path)?;
    file.write_all(serde_json::to_string_pretty(&json_output)?.as_bytes())?;
    eprintln!("Saved: {}", output_path);

    Ok(())
}
