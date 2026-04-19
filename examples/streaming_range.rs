/*
Streaming (or offline) ASR over a time range. Seeks to start, loads only the range slice.

Usage:
cargo run --release --example streaming_range <audio.wav> <start> <end> <output.txt> [warmup_secs] [--offline]

Time format: HH:MM:SS.mmm  or  MM:SS.mmm  or  SS.mmm  or  float seconds
Examples:
  cargo run --release --example streaming_range recording.wav 300.08 420.0 out.txt          # streaming, 2s warmup
  cargo run --release --example streaming_range recording.wav 300.08 420.0 out.txt --offline # offline, punctuated

Model (Nemotron 600M):
- Download: https://huggingface.co/altunenes/parakeet-rs/tree/main/nemotron-speech-streaming-en-0.6b
- Files: encoder.onnx, encoder.onnx.data, decoder_joint.onnx, tokenizer.model
- Place in: ./nemotron/
*/

use parakeet_rs::Nemotron;
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

const SAMPLE_RATE: u32 = 16000;
const CHUNK_SIZE: usize = 8960; // 560ms at 16kHz

fn parse_time(s: &str) -> Result<f64, String> {
    let parts: Vec<&str> = s.split(':').collect();
    match parts.len() {
        1 => parts[0].parse::<f64>().map_err(|e| e.to_string()),
        2 => {
            let m = parts[0].parse::<f64>().map_err(|e| e.to_string())?;
            let s = parts[1].parse::<f64>().map_err(|e| e.to_string())?;
            Ok(m * 60.0 + s)
        }
        3 => {
            let h = parts[0].parse::<f64>().map_err(|e| e.to_string())?;
            let m = parts[1].parse::<f64>().map_err(|e| e.to_string())?;
            let s = parts[2].parse::<f64>().map_err(|e| e.to_string())?;
            Ok(h * 3600.0 + m * 60.0 + s)
        }
        _ => Err(format!("Invalid time format: {}", s)),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let wall_start = Instant::now();
    let args: Vec<String> = env::args().collect();

    if args.len() < 5 {
        eprintln!("Usage: streaming_range <audio.wav> <start> <end> <output.txt> [warmup_secs]");
        eprintln!("Time format: HH:MM:SS.mmm  or  MM:SS.mmm  or  SS.mmm  or  float seconds");
        std::process::exit(1);
    }

    let audio_path = &args[1];
    let range_start = parse_time(&args[2]).map_err(|e| format!("Invalid start: {e}"))?;
    let range_end   = parse_time(&args[3]).map_err(|e| format!("Invalid end: {e}"))?;
    let output_path = &args[4];
    let offline = args.iter().any(|a| a == "--offline");
    let warmup_secs: f64 = args.get(5)
        .filter(|s| *s != "--offline")
        .map(|s| s.parse::<f64>().map_err(|e| format!("Invalid warmup: {e}")))
        .transpose()?
        .unwrap_or(2.0);

    if range_start >= range_end {
        return Err("Start time must be before end time".into());
    }

    let mut reader = hound::WavReader::open(audio_path)?;
    let spec = reader.spec();

    if spec.sample_rate != SAMPLE_RATE {
        return Err(format!("Expected 16kHz, got {}Hz", spec.sample_rate).into());
    }

    let channels      = spec.channels as usize;
    let warmup_actual = warmup_secs.min(range_start); // clamp to file start
    let warmup_start  = range_start - warmup_actual;
    let warmup_frames = (warmup_actual * SAMPLE_RATE as f64) as usize;
    let range_frames  = ((range_end - range_start) * SAMPLE_RATE as f64) as usize;
    let range_duration = range_end - range_start;

    eprintln!(
        "Range: {:.3}s – {:.3}s ({:.1}s), warmup: {:.1}s",
        range_start, range_end, range_duration, warmup_actual
    );

    reader.seek((warmup_start * SAMPLE_RATE as f64) as u32)?;

    let total_frames = warmup_frames + range_frames;
    let mut all_audio: Vec<f32> = Vec::with_capacity(total_frames);
    match spec.sample_format {
        hound::SampleFormat::Int => {
            for sample in reader.samples::<i16>().take(total_frames * channels) {
                all_audio.push(sample? as f32 / 32768.0);
            }
        }
        hound::SampleFormat::Float => {
            for sample in reader.samples::<f32>().take(total_frames * channels) {
                all_audio.push(sample?);
            }
        }
    }

    if channels > 1 {
        all_audio = all_audio
            .chunks(channels)
            .map(|c| c.iter().sum::<f32>() / channels as f32)
            .collect();
    }

    let split_at = warmup_frames.min(all_audio.len());
    let (warmup_audio, range_audio) = all_audio.split_at(split_at);

    let mut model = Nemotron::from_pretrained("./nemotron", None)?;
    eprintln!("Model loaded in {:.2}s", wall_start.elapsed().as_secs_f32());

    let out_file = File::create(output_path)?;
    let mut writer = BufWriter::new(out_file);

    let transcribe_start = Instant::now();

    if offline {
        eprintln!("Mode: offline (punctuated)");
        let text = model.transcribe_audio(range_audio)?;
        print!("{}", text);
        std::io::stdout().flush()?;
        writeln!(writer, "{}", text)?;
    } else {
        eprintln!("Mode: streaming (warmup: {:.1}s)", warmup_actual);
        // Prime the encoder cache — output discarded
        for chunk in warmup_audio.chunks(CHUNK_SIZE) {
            let mut chunk_vec = chunk.to_vec();
            if chunk_vec.len() < CHUNK_SIZE {
                chunk_vec.resize(CHUNK_SIZE, 0.0);
            }
            model.transcribe_chunk(&chunk_vec)?;
        }

        for chunk in range_audio.chunks(CHUNK_SIZE) {
            let mut chunk_vec = chunk.to_vec();
            if chunk_vec.len() < CHUNK_SIZE {
                chunk_vec.resize(CHUNK_SIZE, 0.0);
            }
            let text = model.transcribe_chunk(&chunk_vec)?;
            if !text.is_empty() {
                print!("{}", text);
                std::io::stdout().flush()?;
                write!(writer, "{}", text)?;
            }
        }

        // Flush remaining tokens
        for _ in 0..3 {
            let text = model.transcribe_chunk(&vec![0.0; CHUNK_SIZE])?;
            if !text.is_empty() {
                print!("{}", text);
                write!(writer, "{}", text)?;
            }
        }

        writeln!(writer)?;
    }

    writer.flush()?;

    let elapsed = transcribe_start.elapsed();
    eprintln!(
        "\nTranscribed in {:.2}s (audio: {:.1}s, RTF: {:.2}x)",
        elapsed.as_secs_f32(),
        range_duration,
        range_duration as f32 / elapsed.as_secs_f32()
    );
    eprintln!("Saved to: {}", output_path);

    Ok(())
}
