#!/bin/bash
# ASR with TDT (multilingual, punctuation)
# Auto-chunks long audio into 5-min segments, merges text
# Use aligner (whisperx, gentle) for word-level timestamps
#
# Usage: ./asr_tdt.sh <audio.wav>
# Output: <audio.wav>.txt and <audio.wav>.json (text only)

set -e

if [ $# -lt 1 ]; then
    echo "Usage: $0 <audio.wav>"
    echo ""
    echo "Outputs:"
    echo "  <audio>.txt - merged transcript"
    echo "  <audio>.json - metadata + text"
    echo ""
    echo "For word-level timestamps, run aligner on full audio + transcript"
    exit 1
fi

INPUT="$1"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EXAMPLE_DIR="$(dirname "$SCRIPT_DIR")"
ASR_BIN="$EXAMPLE_DIR/target/release/examples/asr_only"

# Check for TDT model
if [ ! -d "$EXAMPLE_DIR/tdt" ]; then
    echo "Error: TDT model not found at $EXAMPLE_DIR/tdt/"
    echo ""
    echo "Download:"
    echo "  mkdir -p tdt && cd tdt"
    echo "  wget https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/encoder-model.onnx"
    echo "  wget https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/encoder-model.onnx.data"
    echo "  wget https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/decoder_joint-model.onnx"
    echo "  wget https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/vocab.txt"
    exit 1
fi

# Build if needed
if [ ! -f "$ASR_BIN" ]; then
    echo "Building asr_only..."
    cd "$EXAMPLE_DIR"
    cargo build --release --example asr_only
fi

# Get duration
DURATION=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$INPUT" 2>/dev/null)
DURATION_INT=${DURATION%.*}

echo "Input: $INPUT"
echo "Duration: ${DURATION}s"
START_TIME=$(date +%s)

# If < 8 min, transcribe directly
if [ "$DURATION_INT" -lt 480 ]; then
    echo "Short file (<8 min), transcribing directly..."
    cd "$EXAMPLE_DIR"
    "$ASR_BIN" "$INPUT"
    exit 0
fi

# Chunk into 5-min segments with 2s overlap for continuity
CHUNK_DIR=$(mktemp -d)
CHUNK_SEC=300
OVERLAP_SEC=2
NUM_CHUNKS=$(( (DURATION_INT + CHUNK_SEC - 1) / CHUNK_SEC ))

trap "rm -rf $CHUNK_DIR" EXIT

echo ""
echo "=== Chunking into $NUM_CHUNKS segments ==="

for i in $(seq 1 $NUM_CHUNKS); do
    START=$(( (i - 1) * CHUNK_SEC ))
    # Add overlap except for first chunk
    if [ $i -gt 1 ]; then
        START=$((START - OVERLAP_SEC))
    fi
    CHUNK_FILE="$CHUNK_DIR/chunk_$(printf '%03d' $i).wav"
    
    printf "\r  Chunk %d/%d..." $i $NUM_CHUNKS
    ffmpeg -y -i "$INPUT" -ss $START -t $CHUNK_SEC \
        -ar 16000 -ac 1 -acodec pcm_s16le \
        "$CHUNK_FILE" 2>/dev/null
done
echo " done"

# Transcribe each chunk
echo ""
echo "=== Transcribing chunks ==="

ALL_TEXT=""
FULL_TXT="${INPUT}.txt"

for chunk in "$CHUNK_DIR"/*.wav; do
    CHUNK_NAME=$(basename "$chunk")
    printf "\r  %s..." "$CHUNK_NAME"
    
    # Run ASR, capture stderr for timing, stdout for text
    cd "$EXAMPLE_DIR"
    TEXT=$("$ASR_BIN" "$chunk" 2>/dev/null | head -1)  # First line is the text
    
    if [ -n "$TEXT" ]; then
        ALL_TEXT="$ALL_TEXT$TEXT "
    fi
done
echo " done"

# Write outputs
echo "$ALL_TEXT" > "$FULL_TXT"

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
RTF=$(echo "scale=2; $DURATION / $ELAPSED" | bc)

# JSON output
cat > "${INPUT}.json" << EOF
{
  "audio": "$INPUT",
  "duration": $DURATION,
  "text": $(echo "$ALL_TEXT" | jq -Rs .),
  "processing_time": $ELAPSED,
  "rtf": $RTF
}
EOF

echo ""
echo "=== Done ==="
echo "Time: ${ELAPSED}s (RTF: ${RTF}x)"
echo "Text: $FULL_TXT"
echo "JSON: ${INPUT}.json"
echo ""
echo "For word-level timestamps, use aligner:"
echo "  whisperx --align_only --text $FULL_TXT $INPUT"
