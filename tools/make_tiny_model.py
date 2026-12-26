"""Make a tiny SDXL Inpainting model (random weights) to test the system without a GPU or the real model

    <OneTrainer's python> tools/make_tiny_model.py <output folder>

The images are pure noise. Use it only to check that the parts work together, never to judge quality
"""

import json
import sys
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionXLInpaintPipeline, UNet2DConditionModel
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
from transformers.models.clip.tokenization_clip import CLIPTokenizer as _Tok


def tokenizer(folder: Path) -> CLIPTokenizer:
    folder.mkdir(parents=True, exist_ok=True)
    chars = [chr(c) for c in range(33, 127)]
    vocab = chars + [c + "</w>" for c in chars] + ["<|startoftext|>", "<|endoftext|>"]
    (folder / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(vocab)}))
    (folder / "merges.txt").write_text("#version: 0.2\n")
    return _Tok(str(folder / "vocab.json"), str(folder / "merges.txt"), model_max_length=77)


def main(out: str) -> None:
    torch.manual_seed(0)
    root = Path(out)
    tok = tokenizer(root / "_vocab")
    common = dict(vocab_size=190, hidden_size=32, intermediate_size=37, num_hidden_layers=3, num_attention_heads=4,
                  max_position_embeddings=77, bos_token_id=188, eos_token_id=189, pad_token_id=1, projection_dim=32,
                  hidden_act="gelu")
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=1, sample_size=16, in_channels=9, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=(2, 4), use_linear_projection=True, addition_embed_type="text_time",
        addition_time_embed_dim=8, transformer_layers_per_block=(1, 2), projection_class_embeddings_input_dim=80,
        cross_attention_dim=64)
    vae = AutoencoderKL(
        block_out_channels=(32, 32, 32, 32), in_channels=3, out_channels=3, latent_channels=4, norm_num_groups=16,
        down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4)
    pipe = StableDiffusionXLInpaintPipeline(
        vae=vae, text_encoder=CLIPTextModel(CLIPTextConfig(**common)),
        text_encoder_2=CLIPTextModelWithProjection(CLIPTextConfig(**common)), tokenizer=tok, tokenizer_2=tok, unet=unet,
        scheduler=DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                                steps_offset=1, clip_sample=False, set_alpha_to_one=False),
        requires_aesthetics_score=False)
    pipe.save_pretrained(root)
    print("saved", root)


if __name__ == "__main__":
    main(sys.argv[1])
