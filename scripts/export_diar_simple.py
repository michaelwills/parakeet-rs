import torch
import types
import onnx
from nemo.collections.asr.models import SortformerEncLabelModel

# Model from Hugging Face Hub
MODEL_ID = "nvidia/diar_streaming_sortformer_4spk-v2.1"
OUTPUT_PATH = "diar_streaming_sortformer_4spk-v2.1.onnx"

# Streaming parameters (defaults)
CHUNK_LEN = 124
RIGHT_CONTEXT = 1
FIFO_LEN = 124
SPKCACHE_UPDATE_PERIOD = 144
SPKCACHE_LEN = 188

FEAT_DIM = 128
EMB_DIM = 512

print(f"Loading model from Hugging Face: {MODEL_ID}")
model = SortformerEncLabelModel.from_pretrained(MODEL_ID)
model.eval()

model.sortformer_modules.chunk_len = CHUNK_LEN
model.sortformer_modules.chunk_right_context = RIGHT_CONTEXT
model.sortformer_modules.fifo_len = FIFO_LEN
model.sortformer_modules.spkcache_update_period = SPKCACHE_UPDATE_PERIOD
model.sortformer_modules.spkcache_len = SPKCACHE_LEN
model.sortformer_modules._check_streaming_parameters()

def onnx_forward(self, chunk, chunk_lengths, spkcache, spkcache_lengths, fifo, fifo_lengths):
    chunk_pre_encode_embs, chunk_pre_encode_lengths = self.encoder.pre_encode(x=chunk, lengths=chunk_lengths)
    chunk_pre_encode_lengths = chunk_pre_encode_lengths.to(torch.int64)

    concat_embs = torch.cat([spkcache, fifo, chunk_pre_encode_embs], dim=1)
    concat_lens = spkcache_lengths + fifo_lengths + chunk_pre_encode_lengths

    spkcache_fifo_chunk_fc_encoder_embs, spkcache_fifo_chunk_fc_encoder_lengths = self.frontend_encoder(
        processed_signal=concat_embs,
        processed_signal_length=concat_lens,
        bypass_pre_encode=True,
    )

    spkcache_fifo_chunk_preds = self.forward_infer(
        spkcache_fifo_chunk_fc_encoder_embs, spkcache_fifo_chunk_fc_encoder_lengths
    )

    return spkcache_fifo_chunk_preds, chunk_pre_encode_embs, chunk_pre_encode_lengths

model.forward = types.MethodType(onnx_forward, model)

batch_size = 1
subsampling = 8
chunk_frames_in = CHUNK_LEN * subsampling

chunk = torch.randn(batch_size, chunk_frames_in, FEAT_DIM)
chunk_lengths = torch.tensor([chunk_frames_in], dtype=torch.long)
spkcache = torch.zeros(batch_size, SPKCACHE_LEN, EMB_DIM)
spkcache_lengths = torch.tensor([0], dtype=torch.long)
fifo = torch.zeros(batch_size, FIFO_LEN, EMB_DIM)
fifo_lengths = torch.tensor([0], dtype=torch.long)

input_example = (chunk, chunk_lengths, spkcache, spkcache_lengths, fifo, fifo_lengths)

print(f"  chunk:    {chunk.shape}")
print(f"  spkcache: {spkcache.shape}")
print(f"  fifo:     {fifo.shape}")

torch.onnx.export(
    model,
    input_example,
    OUTPUT_PATH,
    input_names=["chunk", "chunk_lengths", "spkcache", "spkcache_lengths", "fifo", "fifo_lengths"],
    output_names=["spkcache_fifo_chunk_preds", "chunk_pre_encode_embs", "chunk_pre_encode_lengths"],
    dynamic_axes={
        "chunk": {0: "batch", 1: "time_chunk"},
        "spkcache": {0: "batch", 1: "time_cache"},
        "fifo": {0: "batch", 1: "time_fifo"},
        "spkcache_fifo_chunk_preds": {0: "batch", 1: "time_out"},
        "chunk_pre_encode_embs": {0: "batch", 1: "time_pre_encode"}
    },
    opset_version=17,
    dynamo=False,
    verbose=False,
)

print(f"Exported to: {OUTPUT_PATH}")

# Add metadata
model_onnx = onnx.load(OUTPUT_PATH)
model_onnx.metadata_props.append(onnx.StringStringEntryProto(key="chunk_len", value=str(CHUNK_LEN)))
model_onnx.metadata_props.append(onnx.StringStringEntryProto(key="fifo_len", value=str(FIFO_LEN)))
model_onnx.metadata_props.append(onnx.StringStringEntryProto(key="spkcache_len", value=str(SPKCACHE_LEN)))
model_onnx.metadata_props.append(onnx.StringStringEntryProto(key="right_context", value=str(RIGHT_CONTEXT)))

onnx.save(model_onnx, OUTPUT_PATH)
print("Saved model with metadata")
