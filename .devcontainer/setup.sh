#!/bin/bash
set -e

echo "🚀 Setting up OpenPI environment in GitHub Codespaces..."

# Update system packages
sudo apt-get update && sudo apt-get install -y \
    curl \
    git \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    python3-dev

# Install uv package manager
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Verify CUDA is available (if GPU Codespace)
if command -v nvidia-smi &> /dev/null; then
    echo "✅ CUDA GPU detected:"
    nvidia-smi
else
    echo "⚠️ No CUDA GPU detected - make sure you're using a GPU Codespace"
fi

# Update git submodules
echo "📦 Updating git submodules..."
git submodule update --init --recursive

# Install OpenPI dependencies
echo "📦 Installing OpenPI dependencies with uv..."
export GIT_LFS_SKIP_SMUDGE=1
~/.local/bin/uv sync
~/.local/bin/uv pip install -e .

# Test installation
echo "🧪 Testing OpenPI installation..."
~/.local/bin/uv run python -c "
import sys
print(f'Python: {sys.version}')

try:
    import jax
    print(f'JAX devices: {jax.devices()}')
    print('✅ JAX imported successfully')
except Exception as e:
    print(f'❌ JAX error: {e}')

try:
    import openpi
    print('✅ OpenPI imported successfully!')
except Exception as e:
    print(f'❌ OpenPI error: {e}')
"

echo "✅ Setup complete! You can now:"
echo "  - Download π0.5 checkpoints"
echo "  - Run LIBERO/DROID evaluations"
echo "  - Use: uv run python <your_script.py>"
