#!/bin/bash

# Environmental Health RAG System - Setup Script
# This script initializes the project and checks all dependencies

set -Eeuo pipefail  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

print_header() {
    echo ""
    echo "=================================================="
    echo "$1"
    echo "=================================================="
    echo ""
}

wait_for_http() {
  # wait_for_http URL [timeout_seconds]
  local url="$1"
  local timeout="${2:-60}"
  local start=$(date +%s)
  while true; do
    if curl -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    now=$(date +%s)
    if (( now - start > timeout )); then
      return 1
    fi
    sleep 2
  done
}

# Check if running in project root
if [ ! -f "docker-compose.yml" ]; then
    print_error "Please run this script from the project root directory"
    exit 1
fi

print_header "Environmental Health RAG System Setup"

# Step 1: Check Docker
print_header "Step 1: Checking Docker Installation"

if command -v docker &> /dev/null; then
    DOCKER_VERSION=$(docker --version | cut -d ' ' -f3 | cut -d ',' -f1)
    print_status "Docker installed (version $DOCKER_VERSION)"
else
    print_error "Docker not installed. Please install Docker first."
    echo "Visit: https://docs.docker.com/get-docker/"
    exit 1
fi

# Pick Compose CLI (v2 `docker compose` preferred)
if command -v docker compose >/dev/null 2>&1; then
  COMPOSE="docker compose"
  # Try to get a short version; fall back to the long format
  COMPOSE_VERSION=$(docker compose version --short 2>/dev/null || docker compose version | awk '{print $3}')
else
  COMPOSE="docker-compose"
  COMPOSE_VERSION=$(docker-compose --version | awk '{print $3}' | tr -d ',')
fi
print_status "Docker Compose available ($COMPOSE_VERSION)"

# Check Docker daemon
if docker info &> /dev/null; then
    print_status "Docker daemon is running"
else
    print_error "Docker daemon is not running. Please start Docker."
    exit 1
fi

# Step 2: Check GPU support (optional)
print_header "Step 2: Checking GPU Support (Optional)"

if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
    GPU_MEMORY=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -n1)
    print_status "NVIDIA GPU detected: $GPU_NAME ($GPU_MEMORY)"
    
    # Check nvidia-container-runtime
    if docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi &> /dev/null; then
        print_status "NVIDIA Container Runtime is properly configured"
    else
        print_warning "NVIDIA Container Runtime may not be configured correctly"
        echo "Install with: sudo apt-get install nvidia-container-runtime"
    fi
else
    print_warning "No NVIDIA GPU detected. The system will run on CPU (slower)"
fi

# Step 3: Environment configuration
print_header "Step 3: Setting Up Environment Configuration"

if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        cp .env.example .env
        print_status "Created .env file from .env.example"
        print_warning "Please edit .env and add your API keys:"
        echo "  - AIRNOW_API_KEY: https://docs.airnowapi.org/"
        echo "  - OPENAQ_API_KEY: https://api.openaq.org/register"
        echo "  - OPENAI_API_KEY: https://platform.openai.com/"
    else
        print_error ".env.example not found"
        exit 1
    fi
else
    print_status ".env file already exists"
fi

# Check for required API keys
source .env
MISSING_KEYS=()

if [ -z "$AIRNOW_API_KEY" ] || [ "$AIRNOW_API_KEY" == "your_airnow_api_key_here" ]; then
    MISSING_KEYS+=("AIRNOW_API_KEY")
fi

if [ -z "$OPENAQ_API_KEY" ] || [ "$OPENAQ_API_KEY" == "your_openaq_api_key_here" ]; then
    MISSING_KEYS+=("OPENAQ_API_KEY")
fi

if [ -z "$OPENAI_API_KEY" ] || [ "$OPENAI_API_KEY" == "your_openai_api_key_here" ]; then
    MISSING_KEYS+=("OPENAI_API_KEY")
fi

if [ ${#MISSING_KEYS[@]} -gt 0 ]; then
    print_warning "Missing API keys: ${MISSING_KEYS[*]}"
    echo "The system will run with limited functionality without these keys."
    echo "Press Enter to continue or Ctrl+C to exit and add keys..."
    read
else
    print_status "All API keys configured"
fi

# Step 4: Create necessary directories
print_header "Step 4: Creating Project Directories"

directories=(
    "data/raw"
    "data/processed"
    "data/feedback"
    "logs"
    "notebooks"
    "evaluation/results"
    "qdrant_storage"
    "elasticsearch_data"
    "ollama_models"
    "phoenix_data"
)

for dir in "${directories[@]}"; do
    if [ ! -d "$dir" ]; then
        mkdir -p "$dir"
        print_status "Created directory: $dir"
    else
        print_status "Directory exists: $dir"
    fi
done

# Step 5: Download sample documents
print_header "Step 5: Downloading Sample Documents"

mkdir -p data/raw

# EPA EQI – use ORD mirror we validated
if [ ! -f "data/raw/epa_eqi_technical_report_2020.pdf" ]; then
  print_status "Downloading EPA EQI report (ORD mirror)..."
  wget -q -O data/raw/epa_eqi_technical_report_2020.pdf \
    "https://ordspub.epa.gov/ords/eims/eimscomm.getfile?p_download_id=542015" \
    && print_status "Downloaded EPA EQI report" \
    || print_warning "Failed to download EPA EQI report"
fi

# CDC stacks can 403; use regs.gov mirror as fallback sample
if [ ! -f "data/raw/cdc_environmental_health.pdf" ]; then
  print_status "Downloading CDC Environmental Health (regs.gov mirror)..."
  wget -q -O data/raw/cdc_environmental_health.pdf \
    "https://downloads.regulations.gov/EPA-HQ-OW-2022-0114-1146/content.pdf" \
    && print_status "Downloaded CDC/regs.gov document" \
    || print_warning "Failed to download CDC/regs.gov document"
fi

# Step 6: Build Docker images
print_header "Step 6: Building Docker Images"

echo "Building Docker images (this may take several minutes)..."
$COMPOSE build --quiet \
    && print_status "Docker images built successfully" \
    || print_error "Failed to build Docker images"

# Step 7: Start core services
print_header "Step 7: Starting Core Services"
echo "Starting core services..."
$COMPOSE up -d qdrant elasticsearch ollama phoenix

echo "Waiting for services to be ready..."
services_healthy=true

if wait_for_http "http://localhost:6333/health" 90; then
  print_status "Qdrant is healthy"
else
  print_error "Qdrant is not responding"
  services_healthy=false
fi

if wait_for_http "http://localhost:9200/_cluster/health" 90; then
  print_status "Elasticsearch is healthy"
else
  print_error "Elasticsearch is not responding"
  services_healthy=false
fi

# Ollama: keep the existing docker exec check
if docker exec ollama ollama list >/dev/null 2>&1; then
  print_status "Ollama is healthy"
else
  print_error "Ollama is not responding"
  services_healthy=false
fi

if wait_for_http "http://localhost:6006" 90; then
  print_status "Phoenix is healthy"
else
  print_error "Phoenix is not responding"
  services_healthy=false
fi

if [ "$services_healthy" = false ]; then
    print_error "Some services failed to start. Check logs with: $COMPOSE logs"
    exit 1
fi

# Step 8: Pull Mistral model
print_header "Step 8: Downloading Mistral-7B Model"

echo "Pulling Mistral-7B model (this will take a few minutes)..."
docker exec ollama ollama pull mistral:7b-instruct-q4_K_M \
    && print_status "Mistral-7B model downloaded" \
    || print_error "Failed to download model"

# Step 9: Initialize databases
print_header "Step 9: Initializing Databases"
echo "Starting backend service..."
$COMPOSE up -d backend

if wait_for_http "http://localhost:8000/health" 90; then
  print_status "Backend API is running"
else
  print_error "Backend API failed to start"
fi

# Step 10: Summary
print_header "Setup Complete!"

echo "All services are running!"
echo ""
echo "Service URLs:"
echo "  - Streamlit UI:        http://localhost:8501"
echo "  - FastAPI Backend:     http://localhost:8000/docs"
echo "  - Phoenix Monitoring:  http://localhost:6006"
echo "  - Qdrant Dashboard:    http://localhost:6333/dashboard"
echo "  - Jupyter Notebook:    http://localhost:8888"
echo ""
echo "Next steps:"
echo "  1. Run data ingestion:    make ingest"
echo "  2. Start the frontend:    $COMPOSE up frontend"
echo "  3. Access the UI:         http://localhost:8501"
echo ""
echo "For help, run:             make help"
echo ""
echo "Happy exploring! 🌍"
