#!/usr/bin/env bash
# Brand-studio LoRA for the SDXL scene step, with the official diffusers example script (free, open weights).
# Data: 30-80 of the brand's own background plates (no people), each with a caption. See docs/data.md.
# Not run in CI (needs a GPU).
#
#   DATA_DIR=data/studio_plates_v1 OUT_DIR=loras/studio_v1 bash scripts/train_scene_lora.sh
set -euo pipefail

DATA_DIR=${DATA_DIR:?imagefolder: images + metadata.jsonl with {"file_name": ..., "text": ...}}
OUT_DIR=${OUT_DIR:-loras/studio_v1}
RANK=${RANK:-16}
RES=${RES:-1024}

if [ ! -f train_dreambooth_lora_sdxl.py ]; then
  curl -sSLO https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/train_dreambooth_lora_sdxl.py
fi
pip install -q "diffusers>=0.30" "peft>=0.11" bitsandbytes datasets

accelerate launch train_dreambooth_lora_sdxl.py \
  --pretrained_model_name_or_path stabilityai/stable-diffusion-xl-base-1.0 \
  --pretrained_vae_model_name_or_path madebyollin/sdxl-vae-fp16-fix \
  --dataset_name "$DATA_DIR" --image_column image --caption_column text \
  --instance_prompt "a photo in <brand_studio> style" \
  --output_dir "$OUT_DIR" \
  --resolution "$RES" --center_crop \
  --rank "$RANK" \
  --train_batch_size 1 --gradient_accumulation_steps 4 --gradient_checkpointing \
  --learning_rate 1e-4 --lr_scheduler constant --lr_warmup_steps 0 \
  --max_train_steps 1500 --checkpointing_steps 500 \
  --mixed_precision fp16 --use_8bit_adam \
  --seed 42

echo "LoRA written to $OUT_DIR. Load it in the scene pipeline with: pipe.load_lora_weights('$OUT_DIR')"
