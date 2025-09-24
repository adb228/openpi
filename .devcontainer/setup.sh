#!/bin/bash
set -e

echo "🚀 Setting up OpenPI environment in Codespaces..."

# Update system
apt-get update && apt-get install -y \
    curl \
    git \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget

# Install uv package manager
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Verify CUDA is available
nvidia-smi || echo "⚠️ CUDA not available - make sure to use GPU Codespace"

# Update git submodules
git submodule update --init --recursive

# Install OpenPI dependencies
echo "📦 Installing OpenPI dependencies..."
GIT_LFS_SKIP_SMUDGE=1 ~/.local/bin/uv sync
GIT_LFS_SKIP_SMUDGE=1 ~/.local/bin/uv pip install -e .

# Test installation
echo "🧪 Testing OpenPI installation..."
~/.local/bin/uv run python -c "import jax; print(f'JAX devices: {jax.devices()}'); import openpi; print('✅ OpenPI imported successfully!')"

echo "✅ OpenPI setup complete! Ready to run π0.5 models."
