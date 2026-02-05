"""
Vector storage and retrieval using ChromaDB
"""
import chromadb
from chromadb.config import Settings
import numpy as np
from typing import List, Dict, Optional
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
import config
import shutil

class VectorStore:
    def __init__(self):
        """Initialize ChromaDB client"""
        self.client = chromadb.PersistentClient(
            path=str(config.CHROMA_DB_PATH),
            settings=Settings(anonymized_telemetry=False)
        )
    
    def sanitize_kb_name(self, kb_name: str) -> str:
        """
        Sanitize KB name for ChromaDB compatibility
        - Replace spaces with underscores
        - Remove special characters
        - Ensure starts/ends with alphanumeric
        """
        import re
        # Replace spaces with underscores
        sanitized = kb_name.replace(' ', '_')
        # Keep only alphanumeric, underscore, hyphen
        sanitized = re.sub(r'[^a-zA-Z0-9_-]', '', sanitized)
        # Ensure starts and ends with alphanumeric
        sanitized = sanitized.strip('_-')
        # Ensure length is within bounds
        if len(sanitized) < 3:
            sanitized = sanitized + "_kb"
        if len(sanitized) > 512:
            sanitized = sanitized[:512]
        return sanitized
    
    def create_collection(self, kb_name: str) -> chromadb.Collection:
        """
        Create or get a collection (knowledge base)
        
        Args:
            kb_name: Name of the knowledge base
            
        Returns:
            ChromaDB collection object
        """
        # Sanitize the name for ChromaDB
        sanitized_name = self.sanitize_kb_name(kb_name)
        
        collection = self.client.get_or_create_collection(
            name=sanitized_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        return collection
    
    def add_to_kb(self, 
                  kb_name: str, 
                  embeddings: List[np.ndarray],
                  documents: List[str],
                  metadatas: List[Dict],
                  ids: List[str]) -> None:
        """
        Add embeddings to knowledge base
        
        Args:
            kb_name: Name of the knowledge base
            embeddings: List of embedding vectors
            documents: List of text content (or image paths)
            metadatas: List of metadata dictionaries
            ids: List of unique IDs
        """
        collection = self.create_collection(kb_name)
        
        # Convert numpy arrays to lists for ChromaDB
        embeddings_list = [emb.tolist() for emb in embeddings]
        
        collection.add(
            embeddings=embeddings_list,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
    
    def search_kb(self, 
                  kb_name: str, 
                  query_embedding: np.ndarray,
                  top_k: int = None) -> Dict:
        """
        Search knowledge base for similar items
        
        Args:
            kb_name: Name of the knowledge base
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            Dictionary with results
        """
        if top_k is None:
            top_k = config.TOP_K_RESULTS
        
        sanitized_name = self.sanitize_kb_name(kb_name)
        
        try:
            collection = self.client.get_collection(name=sanitized_name)
        except Exception:
            return {'error': f'Knowledge base "{kb_name}" not found'}
        
        # Convert numpy array to list
        query_embedding_list = query_embedding.tolist()
        
        results = collection.query(
            query_embeddings=[query_embedding_list],
            n_results=top_k
        )
        
        return {
            'ids': results['ids'][0],
            'documents': results['documents'][0],
            'metadatas': results['metadatas'][0],
            'distances': results['distances'][0]
        }
    
    def delete_kb(self, kb_name: str) -> bool:
        """
        Delete a knowledge base collection
        
        Args:
            kb_name: Name of the knowledge base
            
        Returns:
            True if deleted, False if doesn't exist
        """
        sanitized_name = self.sanitize_kb_name(kb_name)
        
        try:
            self.client.delete_collection(name=sanitized_name)
            
            # Also delete associated images
            kb_image_dir = config.IMAGES_PATH / kb_name
            if kb_image_dir.exists():
                shutil.rmtree(kb_image_dir)
            
            return True
        except Exception:
            return False
    
    def list_collections(self) -> List[str]:
        """Get list of all collections"""
        collections = self.client.list_collections()
        return [col.name for col in collections]
    
    def get_collection_count(self, kb_name: str) -> int:
        """Get number of items in a collection"""
        sanitized_name = self.sanitize_kb_name(kb_name)
        try:
            collection = self.client.get_collection(name=sanitized_name)
            return collection.count()
        except Exception:
            return 0
