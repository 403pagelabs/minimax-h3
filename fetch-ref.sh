#!/bin/bash
# Upscaler, reference turbo add-on and reference model. Resumable: run again to continue.
cd "$(dirname "$0")"; H3=7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e
./fetch-files.sh Comfy-Org/MiniMax-H3 $H3 "$PWD/weights" 'latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors' &&
./fetch-files.sh lightx2v/Minimax-h3-Turbo ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e "$PWD/weights/loras" 'minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors' &&
./fetch-files.sh Comfy-Org/MiniMax-H3 $H3 "$PWD/weights" 'diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors'
