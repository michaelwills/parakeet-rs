/*
Speaker Diarization only (no transcription) with NVIDIA Sortformer v2

Download the Sortformer v2.1 ONNX model (place in the same directory as the binary):
  wget https://huggingface.co/altunenes/parakeet-rs/resolve/main/diar_streaming_sortformer_4spk-v2.1.onnx

  Note: This is a direct download link from HuggingFace. The URL pattern is:
    https://huggingface.co/<org>/<repo>/resolve/<branch>/<filename>
  To find it yourself: go to https://huggingface.co/altunenes/parakeet-rs, click
  the file, then click the download icon to get the direct URL.

Build a standalone binary (--features sortformer is required to compile diarization support):
  cargo build --release --example diarize_only --features sortformer
  Binary will be at: target/release/examples/diarize_only

Usage (run from the directory containing the .onnx model):
  ./diarize_only <audio.wav>
  Output: <audio.wav>.json written next to the input file

  cargo run --release --example diarize_only --features sortformer <audio.wav>

Requirements:
- Audio must be 16kHz WAV (mono or stereo)
- Model file diar_streaming_sortformer_4spk-v2.1.onnx must be in the current directory

This uses the streaming feed() approach which:
- Shows progress on stderr during processing
- Maintains speaker ID consistency across chunks via speaker cache
- Uses FIFO buffer for context overlap between chunks
- Supports up to 4 speakers
*/

#[cfg(feature = "sortformer")]
use hound;
#[cfg(feature = "sortformer")]
use parakeet_rs::sortformer::{DiarizationConfig, Sortformer};
#[cfg(feature = "sortformer")]
use std::env;
#[cfg(feature = "sortformer")]
use std::fs::File;
#[cfg(feature = "sortformer")]
use std::io::Write;
#[cfg(feature = "sortformer")]
use std::path::PathBuf;

#[allow(unreachable_code)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(not(feature = "sortformer"))]
    {
        eprintln!("Error: This example requires the 'sortformer' feature.");
        eprintln!(
            "Please run with: cargo run --example diarize_only --features sortformer <audio.wav>"
        );
        return Err("sortformer feature not enabled".into());
    }

    #[cfg(feature = "sortformer")]
    {
        let args: Vec<String> = env::args().collect();
        let audio_path = args.get(1).expect(
            "Please specify audio file: cargo run --example diarize_only --features sortformer <audio.wav>",
        );

        let mut reader = hound::WavReader::open(audio_path)?;
        let spec = reader.spec();

        let audio: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
            hound::SampleFormat::Int => reader
                .samples::<i16>()
                .map(|s| s.map(|s| s as f32 / 32768.0))
                .collect::<Result<Vec<_>, _>>()?,
        };

        // Convert to mono if needed
        let audio: Vec<f32> = if spec.channels > 1 {
            audio.chunks(spec.channels as usize)
                .map(|c| c.iter().sum::<f32>() / spec.channels as f32)
                .collect()
        } else {
            audio
        };

        if spec.sample_rate != 16000 {
            return Err(format!("Expected 16kHz audio, got {}Hz", spec.sample_rate).into());
        }

        let duration = audio.len() as f32 / 16_000.0;
        eprintln!("Audio: {:.1}s", duration);

        // Output path: audio.wav -> audio.wav.json
        let output_path = format!("{}.json", audio_path);

        // Model must be in current directory
        let model_path = PathBuf::from("diar_streaming_sortformer_4spk-v2.1.onnx");

        let mut sortformer = Sortformer::with_config(
            &model_path,
            None,
            DiarizationConfig::callhome(),
        )?;

        eprintln!("Config: chunk_len={}, latency={:.1}s", sortformer.chunk_len, sortformer.latency());

        // Stream audio in chunks for progress output
        // feed_chunk_size = 20ms at 16kHz = 320 samples
        let feed_chunk_size = 320;
        let mut all_segments = Vec::new();
        let mut last_progress = 0.0;

        for chunk in audio.chunks(feed_chunk_size) {
            let segments = sortformer.feed(chunk)?;
            
            // Print progress
            let progress = sortformer.elapsed_samples as f32 / 16_000.0 / duration * 100.0;
            if progress - last_progress >= 5.0 {
                eprintln!("Progress: {:.0}%", progress);
                last_progress = progress;
            }
            
            for seg in &segments {
                // Print to stdout
                println!(
                    "{:.3} {:.3} SPEAKER_{}",
                    seg.start as f64 / 16_000.0,
                    seg.end as f64 / 16_000.0,
                    seg.speaker_id
                );
            }
            all_segments.extend(segments);
        }

        // Flush remaining
        let final_segments = sortformer.flush()?;
        for seg in &final_segments {
            println!(
                "{:.3} {:.3} SPEAKER_{}",
                seg.start as f64 / 16_000.0,
                seg.end as f64 / 16_000.0,
                seg.speaker_id
            );
        }
        all_segments.extend(final_segments);

        eprintln!("Done: {} segments", all_segments.len());

        // Write JSON output
        let json_segments: Vec<serde_json::Value> = all_segments
            .iter()
            .map(|seg| {
                serde_json::json!({
                    "start": seg.start as f64 / 16_000.0,
                    "end": seg.end as f64 / 16_000.0,
                    "speaker_id": seg.speaker_id
                })
            })
            .collect();

        let json_output = serde_json::json!({
            "audio": audio_path,
            "duration": duration,
            "num_speakers": all_segments.iter().map(|s| s.speaker_id).max().unwrap_or(0) + 1,
            "segments": json_segments
        });

        let mut file = File::create(&output_path)?;
        file.write_all(serde_json::to_string_pretty(&json_output)?.as_bytes())?;
        eprintln!("Saved: {}", output_path);

        Ok(())
    }

    #[cfg(not(feature = "sortformer"))]
    unreachable!()
}
