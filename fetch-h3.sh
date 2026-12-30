#!/bin/bash
# Text/image-to-video set of MiniMax H3, quantized for ComfyUI. Resumable: run again to continue.
cd "$(dirname "$0")"
exec ./fetch-files.sh Comfy-Org/MiniMax-H3 7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e "$PWD/weights" 'README.md|diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors|text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors|vae/minimax_h3_video_vae_int8_convrot.safetensors|vae/minimax_h3_audio_vae_fp32.safetensors|loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors'
