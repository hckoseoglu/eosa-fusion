from .registry import register_feature
import torch
from src.utils.logger import logger

@register_feature("mimi")
def mimi(cfg):
    """
    Get Mimi model (https://huggingface.co/kyutai/mimi)
    Args:
        cfg (edict): EasyDict containing the configurations
    Returns:
        mimi_encode: Mimi encoder function
    """
    from transformers import MimiModel, AutoFeatureExtractor
    model = MimiModel.from_pretrained(cfg.data.audio_params.model_repo)
    feature_extractor = AutoFeatureExtractor.from_pretrained(cfg.data.audio_params.model_repo)
    
    class encode():
        def __init__(
            self, 
            model, 
            processor, 
            sr, 
            device, 
            upsample=False,
            num_quantizers=2,
            no_quantisation=False,
            downsample=False,
            use_transformer=False,
        ):  
            model.config.num_quantizers = num_quantizers
            self.model = model
            self.feature_extractor = processor
            self.model.eval()
            self.device = cfg.run_params.device
            if not torch.cuda.is_available():
                if self.device != 'cpu':
                    logger.warning("CUDA not available, switching to CPU")
                self.device = 'cpu'
            self.model.to(self.device)
            self.model.quantizer.to(self.device)
            self.upsample = upsample
            self.sr = sr
            self.num_quantizers = num_quantizers
            self.no_quantisation = no_quantisation
            self.downsample = downsample
            self.use_transformer = use_transformer
            assert self.sr == self.feature_extractor.sampling_rate
            
        # Mimi frame rate is 12.5 Hz -> one latent frame per 1920 input samples @ 24 kHz.
        # Keep chunks a whole number of frames so chunked-encode frame count matches
        # a single full-audio encode exactly (avoids label/feature length mismatch).
        MIMI_HOP = 1920
        # Default auto-chunk (~30 s) bounds peak memory for long dialogues at inference.
        # Short training segments (40 s = 960k samples) stay under this and are unaffected.
        DEFAULT_CHUNK = 188 * MIMI_HOP  # ~15 s keep -> ~3.5 GB peak on CPU

        def _encode_block(self, inputs, return_codes=False):
            if return_codes:   # the integer codes only (B, num_quantizers, frames): what src/data/mimi_codes.py caches
                assert not self.no_quantisation
                return self.model.encode(inputs, num_quantizers=self.num_quantizers).audio_codes
            if self.no_quantisation:
                assert self.upsample == False
                encoder_past_key_values = None
                return_dict = False
                embeddings = self.model.encoder(inputs)
                if self.use_transformer:
                    embeddings = self.model.encoder_transformer(
                        embeddings.transpose(1, 2),
                        past_key_values=encoder_past_key_values,
                        return_dict=return_dict
                    )
                    embeddings = embeddings[0].transpose(1, 2)
                    if self.downsample:
                        embeddings = self.model.downsample(embeddings)
                else:
                    assert self.downsample == False
            else:
                codes = self.model.encode(inputs, num_quantizers=self.num_quantizers).audio_codes
                embeddings = self.model.quantizer.decode(codes)
                if self.upsample:
                    embeddings = self.model.upsample(embeddings)
            return embeddings  # (B, feat, frames)

        # Left-context overlap (whole frames) prepended to each chunk and then discarded,
        # so every kept frame sees real past context -> matches a full causal encode.
        OVERLAP = 250 * MIMI_HOP  # 20 s warm-up (Mimi causal context ~30 s; <1% drift)

        def __call__(self, wav, chunk_length=None, return_codes=False):
            inputs = wav.unsqueeze(1).to(self.device)  # (B, 1, T_samples)
            max_chunk = chunk_length if chunk_length else self.DEFAULT_CHUNK
            total = inputs.shape[-1]
            if total > max_chunk:
                # Frame-aligned chunking: summed frame count == floor(total / MIMI_HOP),
                # i.e. identical to a single full-audio encode. Each chunk is encoded with
                # OVERLAP samples of left context which are dropped from the output.
                step = (max_chunk // self.MIMI_HOP) * self.MIMI_HOP
                blocks = []
                for s in range(0, total, step):
                    lo = max(0, s - self.OVERLAP)
                    emb = self._encode_block(inputs[..., lo:s + step], return_codes)  # (B, feat | nq, frames)
                    drop = (s - lo) // self.MIMI_HOP                                  # warm-up frames
                    blocks.append(emb[..., drop:])
                embeddings = torch.cat(blocks, dim=-1)
            else:
                embeddings = self._encode_block(inputs, return_codes)
            return embeddings.squeeze()

        def decode_codes(self, codes):
            """Cached codes (B, num_quantizers, frames) -> the same embeddings (B, feat, frames) the encoder path
            returns (quantizer.decode of the same codes); only the frozen quantizer runs, no encoder."""
            with torch.no_grad():
                embeddings = self.model.quantizer.decode(codes.to(self.device).long())
                if self.upsample:
                    embeddings = self.model.upsample(embeddings)
            return embeddings

    no_quantisation = False
    if hasattr(cfg.data.audio_params, "no_quantisation"):
        if cfg.data.audio_params.no_quantisation:
            no_quantisation = True
    downsample = False
    if hasattr(cfg.data.audio_params, "downsample"):
        if cfg.data.audio_params.downsample:
            downsample = True
    use_transformer = False
    if hasattr(cfg.data.audio_params, "use_transformer"):
        if cfg.data.audio_params.use_transformer:
            use_transformer = True
            
    mimi_encode = encode(
        model, 
        feature_extractor, 
        sr=cfg.data.audio_params.target_sr, 
        device=cfg.run_params.device,
        upsample=cfg.data.audio_params.upsample,
        num_quantizers=cfg.data.audio_params.num_quantisers,
        no_quantisation=no_quantisation,
        downsample=downsample,
        use_transformer=use_transformer,
    )
    return mimi_encode