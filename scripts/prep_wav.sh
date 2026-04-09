#!/bin/bash
# Convert any audio/video to 16kHz mono WAV for parakeet-rs
# Usage: ./prep_wav.sh <input_file> [output.wav]
# Output defaults to <input_basename>.wav if not specified

set -e

if [ $# -lt 1 ]; then
    echo "Usage: $0 <input_file> [output.wav]"
    echo "Converts any audio/video to 16kHz mono WAV for parakeet-rs"
    echo ""
    echo "Examples:"
    echo "  $0 podcast.mp3              # -> podcast.wav"
    echo "  $0 video.mp4 audio.wav      # -> audio.wav"
    echo "  $0 recording.m4a            # -> recording.wav"
    exit 1
fi

INPUT="$1"

if [ ! -f "$INPUT" ]; then
    echo "Error: Input file not found: $INPUT"
    exit 1
fi

# Output filename
if [ $# -ge 2 ]; then
    OUTPUT="$2"
else
    # Default: same basename with .wav extension
    BASENAME=$(basename "$INPUT" | sed 's/\.[^.]*$//')
    OUTPUT="${BASENAME}.wav"
fi

# Get input info
DURATION=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$INPUT" 2>/dev/null || echo "unknown")

echo "Input:  $INPUT"
echo "Output: $OUTPUT"
echo "Duration: ${DURATION}s"
echo ""

# Convert: 16kHz, mono, 16-bit PCM WAV
# -ar 16000  = 16kHz sample rate
# -ac 1      = mono
# -acodec pcm_s16le = 16-bit PCM
ffmpeg -i "$INPUT" \
    -ar 16000 \
    -ac 1 \
    -acodec pcm_s16le \
    -y \
    "$OUTPUT"

# Verify
OUTPUT_DURATION=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$OUTPUT" 2>/dev/null || echo "unknown")
OUTPUT_SIZE=$(ls -lh "$OUTPUT" | awk '{print $5}')

echo ""
echo "Done!"
echo "  Sample rate: 16000 Hz"
echo "  Channels:    1 (mono)"
echo "  Format:      16-bit PCM WAV"
echo "  Duration:    ${OUTPUT_DURATION}s"
echo "  Size:        $OUTPUT_SIZE"
echo ""
echo "Ready for parakeet-rs:"
echo "  ./asr_streaming $OUTPUT"
echo "  ./diarize_only --features sortformer $OUTPUT"
