# 🚀 OpenPI + GitHub Codespaces GPU Setup

## Quick Start Guide

### Step 1: Fork or Push to Your GitHub
1. Fork the official OpenPI repository to your GitHub account
2. Or push your local changes to your own repo

### Step 2: Create GPU Codespace
1. Go to your OpenPI repository on GitHub
2. Click **"Code"** → **"Codespaces"** → **"Create codespace on main"**
3. **IMPORTANT**: Select a **GPU-enabled machine type** (4-core, 16GB, GPU)

### Step 3: Wait for Automatic Setup
The `.devcontainer/setup.sh` script will automatically:
- ✅ Install CUDA and GPU drivers
- ✅ Install `uv` package manager
- ✅ Install all OpenPI dependencies
- ✅ Test JAX GPU availability
- ✅ Verify OpenPI installation

### Step 4: Verify Setup
Once setup completes, run:
```bash
uv run python -c "import jax; print(f'JAX devices: {jax.devices()}')"
```

You should see CUDA GPU devices listed!

### Step 5: Download π0.5 Checkpoint
```bash
# Download pre-trained π0.5 model
uv run python scripts/download_checkpoint.py --model pi05
```

### Step 6: Run Evaluation
```bash
# Run LIBERO evaluation
uv run python scripts/eval.py --config examples/libero/pi05_libero.yaml

# Or DROID evaluation  
uv run python scripts/eval.py --config examples/droid/pi05_droid.yaml
```

## 🎯 Expected Results
- **Videos**: Saved to `runs/pi05_eval/`
- **Metrics**: Success rates, episode lengths
- **Logs**: Real-time evaluation progress

## 💡 Pro Tips
- Use **4-core GPU** Codespace for best performance
- **Commit often** - Codespaces can timeout
- **Download large files** to persistent storage
- **Monitor GPU usage** with `nvidia-smi`

## 🛠️ Troubleshooting
- **No GPU**: Make sure you selected GPU machine type
- **CUDA errors**: Restart Codespace and try again
- **Memory issues**: Use smaller batch sizes or LoRA fine-tuning

Ready to run π0.5! 🤖
