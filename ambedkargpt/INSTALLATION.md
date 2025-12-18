# Installation Guide

## Prerequisites

1. **Python 3.9+** installed
2. **Ollama** installed and running (for local LLM)
3. **Git** for version control (optional but recommended)

## Quick Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd ambedkargpt
```

### 2. Create Virtual Environment
```bash
python -m venv ambedkargpt-env

# On Windows
ambedkargpt-env\Scripts\activate

# On macOS/Linux
source ambedkargpt-env/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download spaCy Model
```bash
python -m spacy download en_core_web_sm
```

### 5. Install Ollama and Download Model
```bash
# Install Ollama (if not already installed)
curl -fsSL https://ollama.ai/install.sh | sh

# Download Llama3 8B model
ollama pull llama3:8b

# Or use Mistral 7B
ollama pull mistral:7b
```

## Manual Installation Steps

### Step 1: System Requirements
- **Operating System**: Windows 10+, macOS 10.15+, or Linux (Ubuntu 18.04+)
- **Python**: 3.9 or higher
- **RAM**: Minimum 8GB, recommended 16GB+
- **Storage**: At least 5GB free space
- **GPU**: Optional but recommended for faster processing

### Step 2: Install Python Dependencies
```bash
# Core dependencies
pip install sentence-transformers
pip install scikit-learn
pip install networkx
pip install community
pip install spacy
pip install PyPDF2
pip install numpy
pip install pandas
pip install requests
pip install loguru
pip install pyyaml

# Optional GPU support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Step 3: Download Language Models
```bash
# spaCy English model
python -m spacy download en_core_web_sm

# Sentence Transformers model (will download automatically)
# Models are stored in: ~/.cache/torch/sentence_transformers/
```

### Step 4: Setup Ollama
```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Start Ollama service
ollama serve

# Download required models in another terminal
ollama pull llama3:8b
ollama pull mistral:7b
```

## Verification

### Test Installation
```bash
# Run the demo script
python demo.py --help

# Test with sample data
python demo.py --pdf data/Ambedkar_book.pdf --questions "What were Dr. Ambedkar's views on caste?"
```

### Check Dependencies
```bash
# Test Python imports
python -c "
import sentence_transformers
import spacy
import networkx
import community
import PyPDF2
print('All dependencies installed successfully!')
"

# Check Ollama
curl http://localhost:11434/api/tags
```

## Troubleshooting

### Common Issues

1. **spaCy Model Not Found**
   ```bash
   # Download the model explicitly
   python -m spacy download en_core_web_sm
   ```

2. **Ollama Connection Failed**
   ```bash
   # Check if Ollama is running
   ps aux | grep ollama
   
   # Start Ollama service
   ollama serve
   ```

3. **CUDA/GPU Issues**
   ```bash
   # Install CPU-only PyTorch
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   
   # Or check CUDA version compatibility
   nvidia-smi
   ```

4. **Memory Issues**
   ```bash
   # Reduce chunk size in config.yaml
   # Edit config.yaml:
   chunking:
     max_tokens: 512  # Reduce from 1024
   ```

5. **PDF Processing Errors**
   ```bash
   # Install additional PDF libraries
   pip install pdfplumber
   pip install pymupdf
   ```

### Performance Optimization

1. **Use GPU Acceleration**
   ```bash
   # Install GPU-enabled PyTorch
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. **Increase Memory**
   ```bash
   # Add swap space (Linux)
   sudo fallocate -l 4G /swapfile
   sudo chmod 600 /swapfile
   sudo mkswap /swapfile
   sudo swapon /swapfile
   ```

3. **Optimize Configuration**
   ```yaml
   # config.yaml optimizations
   chunking:
     similarity_threshold: 0.4  # Increase for fewer chunks
     max_tokens: 512       # Reduce for memory
   
   retrieval:
     local:
       top_k: 3           # Reduce for speed
     global:
       top_k_communities: 2
   ```

## Docker Installation (Optional)

### Build Docker Image
```bash
# Build the Docker image
docker build -t ambedkargpt .

# Run with GPU support
docker run --gpus all -p 11434:11434 -v $(pwd)/data:/app/data ambedkargpt

# Run CPU-only
docker run -p 11434:11434 -v $(pwd)/data:/app/data ambedkargpt
```

### Docker Compose
```yaml
# docker-compose.yml
version: '3.8'
services:
  ambedkargpt:
    build: .
    ports:
      - "11434:11434"
    volumes:
      - ./data:/app/data
    environment:
      - PYTHONPATH=/app/src
```

## Next Steps

After successful installation:

1. **Place your PDF** in the `data/` directory
2. **Run the demo**: `python demo.py --pdf data/your_book.pdf`
3. **Test with questions**: Use interactive mode or provide questions
4. **Check logs**: Review `ambedkargpt.log` for any issues

For detailed usage instructions, see [README.md](README.md).
