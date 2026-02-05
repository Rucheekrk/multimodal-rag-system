"""
Configuration settings for the RAG system
"""
import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DB_PATH = DATA_DIR / "chroma_db"
IMAGES_PATH = DATA_DIR / "extracted_images"
METADATA_PATH = DATA_DIR / "kb_metadata.json"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
IMAGES_PATH.mkdir(exist_ok=True)

# Model settings
CLIP_MODEL = "openai/clip-vit-base-patch32"
EMBEDDING_DIM = 512

# PDF processing
CHUNK_MAX_TOKENS = 500
MIN_IMAGE_SIZE = 100

# Search settings
TOP_K_RESULTS = 5
DEFAULT_TOP_K = 5

# LLM settings
OLLAMA_MODEL = "llava"
OLLAMA_BASE_URL = "http://localhost:11434"

# Limits
MAX_PDFS_WARNING = 1000
MAX_PDFS_PER_UPLOAD = 50

# UI settings
THUMBNAIL_SIZE = (150, 150)
