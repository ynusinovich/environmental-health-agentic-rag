# Makefile for Environmental Health RAG System

.PHONY: help up down restart logs clean ingest evaluate format jupyter rebuild wipe fmt lint

# Variables
DOCKER_COMPOSE = docker-compose
PYTHON = python3.13
PROJECT_NAME = environmental-health-rag

# Colors for output
RED = \033[0;31m
GREEN = \033[0;32m
YELLOW = \033[1;33m
NC = \033[0m # No Color

help: ## Show this help message
	@echo "$(GREEN)Environmental Health RAG - Development Commands$(NC)"
	@echo ""
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(YELLOW)%-20s$(NC) %s\n", $$1, $$2}'

# Docker Commands
up: ## Start all services
	@echo "$(GREEN)Starting all services...$(NC)"
	$(DOCKER_COMPOSE) up -d
	@echo "$(GREEN)Services started! Waiting for health checks...$(NC)"
	@sleep 20
	@make health

down: ## Stop all services
	@echo "$(YELLOW)Stopping all services...$(NC)"
	$(DOCKER_COMPOSE) down

rebuild: ## Rebuild all images
	$(DOCKER_COMPOSE) build --no-cache

restart: ## Restart all services
	@echo "$(YELLOW)Restarting all services...$(NC)"
	$(DOCKER_COMPOSE) restart

logs: ## Show logs for all services
	$(DOCKER_COMPOSE) logs -f

logs-backend: ## Show backend logs
	$(DOCKER_COMPOSE) logs -f backend

logs-frontend: ## Show frontend logs
	$(DOCKER_COMPOSE) logs -f frontend

# Service Health
health: ## Check health of all services
	@echo "$(GREEN)Checking service health...$(NC)"
	@echo -n "Qdrant: "
	@curl -s http://localhost:6333/health > /dev/null && echo "$(GREEN)✓$(NC)" || echo "$(RED)✗$(NC)"
	@echo -n "Elasticsearch: "
	@curl -s http://localhost:9200/_cluster/health > /dev/null && echo "$(GREEN)✓$(NC)" || echo "$(RED)✗$(NC)"
	@echo -n "Ollama: "
	@docker exec ollama ollama list > /dev/null 2>&1 && echo "$(GREEN)✓$(NC)" || echo "$(RED)✗$(NC)"
	@echo -n "Backend API: "
	@curl -s http://localhost:8000/health > /dev/null && echo "$(GREEN)✓$(NC)" || echo "$(RED)✗$(NC)"
	@echo -n "Phoenix: "
	@curl -s http://localhost:6006 > /dev/null && echo "$(GREEN)✓$(NC)" || echo "$(RED)✗$(NC)"

# Model Management
pull-model: ## Pull Mistral-7B model
	@echo "$(GREEN)Pulling Mistral-7B model (this may take a while)...$(NC)"
	docker exec ollama ollama pull mistral:7b-instruct-q4_K_M
	@echo "$(GREEN)Model pulled successfully!$(NC)"

pull-model-full: ## Pull full precision Mistral-7B
	@echo "$(GREEN)Pulling full Mistral-7B model...$(NC)"
	docker exec ollama ollama pull mistral:7b-instruct

list-models: ## List available models
	docker exec ollama ollama list

# Data Ingestion
ingest: ## Run data ingestion pipeline
	@echo "$(GREEN)Running data ingestion pipeline...$(NC)"
	$(DOCKER_COMPOSE) --profile ingestion run --rm ingestion
	@echo "$(GREEN)Ingestion complete!$(NC)"

ingest-quick: ## Quick ingestion (sample data only)
	@echo "$(GREEN)Running quick ingestion with sample data...$(NC)"
	$(DOCKER_COMPOSE) --profile ingestion run --rm ingestion python -m src.ingestion.pipeline --sample
	
download-data: ## Download EPA/CDC documents
	@echo "$(GREEN)Downloading environmental health documents...$(NC)"
	mkdir -p data/raw
	cd data/raw && \
	wget -nc "https://ordspub.epa.gov/ords/eims/eimscomm.getfile?p_download_id=542015" || true ; \
	wget -nc "https://downloads.regulations.gov/EPA-HQ-OW-2022-0114-1146/content.pdf" -O cdc_environmental_health.pdf || true
	@echo "$(GREEN)Documents downloaded (best effort)!$(NC)"

# Evaluation
evaluate: ## Run full evaluation suite
	@echo "$(GREEN)Running evaluation suite...$(NC)"
	$(DOCKER_COMPOSE) run --rm backend python -m src.evaluation.evaluate
	@echo "$(GREEN)Evaluation complete! Check Phoenix for results.$(NC)"

evaluate-retrieval: ## Evaluate retrieval only
	$(DOCKER_COMPOSE) run --rm backend python -m src.evaluation.retrieval_eval

evaluate-generation: ## Evaluate generation only
	$(DOCKER_COMPOSE) run --rm backend python -m src.evaluation.generation_eval

# Development
jupyter: ## Start Jupyter notebook server
	@echo "$(GREEN)Starting Jupyter server...$(NC)"
	$(DOCKER_COMPOSE) --profile dev up -d jupyter
	@echo "$(GREEN)Jupyter available at: http://localhost:8888$(NC)"

shell: ## Open shell in backend container
	$(DOCKER_COMPOSE) exec backend /bin/bash

shell-db: ## Open Qdrant dashboard
	@echo "$(GREEN)Opening Qdrant dashboard...$(NC)"
	@echo "Dashboard available at: http://localhost:6333/dashboard"
	@command -v xdg-open > /dev/null && xdg-open http://localhost:6333/dashboard || open http://localhost:6333/dashboard 2>/dev/null || echo "Please open manually"

# Code Quality
lint: ## Run linting
	@echo "$(YELLOW)Running linter...$(NC)"
	$(DOCKER_COMPOSE) run --rm backend ruff check src/

format: ## Format code
	@echo "$(YELLOW)Formatting code...$(NC)"
	$(DOCKER_COMPOSE) run --rm backend black src/
	$(DOCKER_COMPOSE) run --rm backend ruff check --fix src/

type-check: ## Run type checking
	$(DOCKER_COMPOSE) run --rm backend mypy src/

# Database Management
reset-db: ## Reset vector databases
	@echo "$(RED)Warning: This will delete all indexed data!$(NC)"
	@echo "Press Ctrl+C to cancel, or wait 5 seconds to continue..."
	@sleep 5
	$(DOCKER_COMPOSE) down
	rm -rf qdrant_storage/* elasticsearch_data/*
	$(DOCKER_COMPOSE) up -d qdrant elasticsearch
	@echo "$(GREEN)Databases reset!$(NC)"

backup: ## Backup databases
	@echo "$(GREEN)Creating backup...$(NC)"
	mkdir -p backups
	tar -czf backups/qdrant_backup_$$(date +%Y%m%d_%H%M%S).tar.gz qdrant_storage/
	tar -czf backups/elastic_backup_$$(date +%Y%m%d_%H%M%S).tar.gz elasticsearch_data/
	@echo "$(GREEN)Backup created in backups/$(NC)"

# Monitoring
monitor: ## Open all monitoring dashboards
	@echo "$(GREEN)Opening monitoring dashboards...$(NC)"
	@command -v xdg-open > /dev/null && xdg-open http://localhost:6006 || open http://localhost:6006 2>/dev/null || echo "Phoenix: http://localhost:6006"
	@command -v xdg-open > /dev/null && xdg-open http://localhost:6333/dashboard || open http://localhost:6333/dashboard 2>/dev/null || echo "Qdrant: http://localhost:6333/dashboard"

phoenix: ## Open Phoenix monitoring
	@command -v xdg-open > /dev/null && xdg-open http://localhost:6006 || open http://localhost:6006 2>/dev/null || echo "Phoenix: http://localhost:6006"

# Cleanup
clean: ## Clean up temporary files and caches
	@echo "$(YELLOW)Cleaning up...$(NC)"
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .coverage htmlcov .ruff_cache
	@echo "$(GREEN)Cleanup complete!$(NC)"

clean-all: clean ## Clean everything including data
	@echo "$(RED)Warning: This will delete all data and models!$(NC)"
	@echo "Press Ctrl+C to cancel, or wait 5 seconds to continue..."
	@sleep 5
	$(DOCKER_COMPOSE) down -v
	rm -rf qdrant_storage/* elasticsearch_data/* ollama_models/* phoenix_data/* data/processed/* logs/*
	@echo "$(GREEN)Full cleanup complete!$(NC)"
	
wipe:  ## wipe qdrant + elastic indices/collections (data loss!)
	# Qdrant
	curl -s -X DELETE http://localhost:6333/collections/environmental_health || true
	# Elasticsearch (index)
	curl -s -X DELETE http://localhost:9200/environmental_health || true
	@echo "Wipe complete."

# Setup
setup: ## Initial project setup
	@echo "$(GREEN)Setting up project...$(NC)"
	@test -f .env || cp .env.example .env
	@echo "$(YELLOW)Please edit .env and add your API keys$(NC)"
	@make download-data
	@make up
	@make pull-model
	@echo "$(GREEN)Setup complete! Run 'make ingest' to load data.$(NC)"

# Quick Start
quickstart: setup ingest ## Complete quickstart (setup + ingest)
	@echo "$(GREEN)Quickstart complete!$(NC)"
	@echo "Access the application at:"
	@echo "  - UI: http://localhost:8501"
	@echo "  - API: http://localhost:8000/docs"
	@echo "  - Monitoring: http://localhost:6006"

# Info
info: ## Show service URLs
	@echo "$(GREEN)Service URLs:$(NC)"
	@echo "  Streamlit UI:        http://localhost:8501"
	@echo "  FastAPI Backend:     http://localhost:8000/docs"
	@echo "  Phoenix Monitoring:  http://localhost:6006"
	@echo "  Qdrant Dashboard:    http://localhost:6333/dashboard"
	@echo "  Elasticsearch:       http://localhost:9200"
	@echo "  Jupyter Notebook:    http://localhost:8888"

# Default target
.DEFAULT_GOAL := help
