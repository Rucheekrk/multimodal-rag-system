"""
Embedding generation using CLIP model
"""
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
from typing import List, Union
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
import config

class Embedder:
    _instance = None
    _model = None
    _processor = None
    
    def __new__(cls):
        """Singleton pattern to load model only once"""
        if cls._instance is None:
            cls._instance = super(Embedder, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize CLIP model (only runs once due to singleton)"""
        if self._model is None:
            print(f"Loading CLIP model: {config.CLIP_MODEL}")
            self._model = CLIPModel.from_pretrained(config.CLIP_MODEL)
            self._processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL)
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self._device)
            self._model.eval()
            print(f"Model loaded on {self._device}")
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for text
        
        Args:
            text: Input text string
            
        Returns:
            Numpy array of shape (embedding_dim,)
        """
        with torch.no_grad():
            inputs = self._processor(text=[text], return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            text_features = self._model.get_text_features(**inputs)
            embedding = text_features.cpu().numpy()[0]
            # Normalize
            embedding = embedding / np.linalg.norm(embedding)
        return embedding
    
    def embed_image(self, image_path: str) -> np.ndarray:
        """
        Generate embedding for image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Numpy array of shape (embedding_dim,)
        """
        with torch.no_grad():
            image = Image.open(image_path).convert('RGB')
            inputs = self._processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            image_features = self._model.get_image_features(**inputs)
            embedding = image_features.cpu().numpy()[0]
            # Normalize
            embedding = embedding / np.linalg.norm(embedding)
        return embedding
    
    def embed_batch_text(self, texts: List[str], batch_size: int = 32) -> List[np.ndarray]:
        """
        Generate embeddings for multiple texts in batches
        
        Args:
            texts: List of text strings
            batch_size: Batch size for processing
            
        Returns:
            List of numpy arrays
        """
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            with torch.no_grad():
                inputs = self._processor(text=batch, return_tensors="pt", padding=True, truncation=True)
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                batch_features = self._model.get_text_features(**inputs)
                batch_embeddings = batch_features.cpu().numpy()
                # Normalize each embedding
                batch_embeddings = batch_embeddings / np.linalg.norm(batch_embeddings, axis=1, keepdims=True)
                embeddings.extend(batch_embeddings)
        
        return embeddings
    
    def embed_batch_images(self, image_paths: List[str], batch_size: int = 16) -> List[np.ndarray]:
        """
        Generate embeddings for multiple images in batches
        
        Args:
            image_paths: List of image file paths
            batch_size: Batch size for processing
            
        Returns:
            List of numpy arrays
        """
        embeddings = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            images = [Image.open(path).convert('RGB') for path in batch_paths]
            
            with torch.no_grad():
                inputs = self._processor(images=images, return_tensors="pt")
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                batch_features = self._model.get_image_features(**inputs)
                batch_embeddings = batch_features.cpu().numpy()
                # Normalize each embedding
                batch_embeddings = batch_embeddings / np.linalg.norm(batch_embeddings, axis=1, keepdims=True)
                embeddings.extend(batch_embeddings)
        
        return embeddings
