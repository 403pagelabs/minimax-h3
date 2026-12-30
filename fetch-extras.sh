#!/bin/bash
# Turbo add-on v1.2 and the prompt helper, straight into weights/. Resumable: run again to continue.
cd "$(dirname "$0")"
./fetch-files.sh lightx2v/Minimax-h3-Turbo ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e "$PWD/weights/loras" 'minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors' || exit 1
./fetch-files.sh Wuli-art/Gemma4-for-MiniMax-H3-Prompt-Extend 5b026a984e3483aa8b773c755a49dcb11dab7399 "$PWD/weights/text_encoders" 'gemma4_12b_h3_pe_fp8_scaled.safetensors|minimax_h3_gemma4_pe_fl2va.json'
