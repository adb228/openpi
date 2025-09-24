#!/bin/bash
set -e

echo "🚀 Setting up OpenPI environment in GitHub Codespaces..."

# Update system packages
sudo apt-get update && sudo apt-get install -y \
    curl \
    git \
    build-essential \
    wget \
    python3-pip

# Install CUDA manually if GPU is available
if nvidia-smi &> /dev/null; then
    echo "✅ GPU detected, installing CUDA..."
    wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.0-1_all.deb
    sudo dpkg -i cuda-keyring_1.0-1_all.deb
    sudo apt-get update
    sudo apt-get -y install cuda-toolkit-12-1
else
    echo "⚠️ No GPU detected - continuing with CPU-only setup"
fi

# Install uv package manager
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Update git submodules
echo "📦 Updating git submodules..."
git submodule update --init --recursive

# Install OpenPI dependencies
echo "📦 Installing OpenPI dependencies..."
export GIT_LFS_SKIP_SMUDGE=1
~/.local/bin/uv sync
~/.local/bin/uv pip install -e .

# Test installation
echo "🧪 Testing installation..."
~/.local/bin/uv run python -c "
import sys
print(f'Python: {sys.version}')

try:
    import jax
    print(f'JAX devices: {jax.devices()}')
    if 'gpu' in str(jax.devices()).lower():
        print('✅ GPU available in JAX!')
    else:
        print('⚠️ JAX using CPU only')
except Exception as e:
    print(f'JAX error: {e}')

try:
    import openpi
    print('✅ OpenPI imported successfully!')
except Exception as e:
    print(f'OpenPI error: {e}')
"

echo "✅ Setup complete!"
