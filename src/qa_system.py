"""
Question answering system using RAG with LLaVA
"""
import requests
import json
from typing import Dict, List
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
import config
from PIL import Image
import base64
from io import BytesIO

class QASystem:
    def __init__(self):
        self.ollama_url = f"{config.OLLAMA_BASE_URL}/api/generate"
        self.model = config.OLLAMA_MODEL
    
    def format_context(self, retrieved_items: Dict) -> tuple:
        """
        Format retrieved items into context for LLM
        
        Args:
            retrieved_items: Results from vector search
            
        Returns:
            Tuple of (text_context, image_paths)
        """
        text_parts = []
        image_paths = []
        
        for idx, (doc, metadata, distance) in enumerate(zip(
            retrieved_items['documents'],
            retrieved_items['metadatas'],
            retrieved_items['distances']
        )):
            if metadata['type'] == 'text':
                text_parts.append(
                    f"[Source {idx+1}: {metadata['pdf_name']}, Page {metadata['page_num']}]\n{doc}\n"
                )
            elif metadata['type'] == 'image':
                image_paths.append(doc)
                text_parts.append(
                    f"[Source {idx+1}: Image from {metadata['pdf_name']}, Page {metadata['page_num']}]\n"
                )
        
        text_context = "\n".join(text_parts)
        return text_context, image_paths
    
    def encode_image(self, image_path: str) -> str:
        """Encode image to base64 for Ollama"""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def query_ollama(self, prompt: str, image_paths: List[str] = None) -> str:
        """
        Query Ollama LLaVA model
        
        Args:
            prompt: Text prompt
            image_paths: List of image paths to include
            
        Returns:
            Model response
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }
        
        # Add images if provided
        if image_paths:
            images = [self.encode_image(path) for path in image_paths[:3]]  # Limit to 3 images
            payload["images"] = images
        
        try:
            response = requests.post(self.ollama_url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            return result.get('response', 'No response from model')
        except requests.exceptions.RequestException as e:
            return f"Error calling Ollama: {str(e)}"
        except Exception as e:
            return f"Error: {str(e)}"
    
    def query_rag(self, 
                  user_query: str,
                  retrieved_items: Dict) -> Dict:
        """
        Perform RAG query: retrieve context and generate answer
        
        Args:
            user_query: User's question
            retrieved_items: Results from vector search
            
        Returns:
            Dictionary with answer and metadata
        """
        # Format context
        text_context, image_paths = self.format_context(retrieved_items)
        
        # Create prompt
        prompt = f"""Based on the following context from technical documents, please answer the question.

Context:
{text_context}

Question: {user_query}

Please provide a clear and concise answer based on the provided context. If the context contains relevant images, consider them in your answer. If you cannot answer based on the provided context, say so.

Answer:"""
        
        # Query LLM
        answer = self.query_ollama(prompt, image_paths)
        
        return {
            'answer': answer,
            'sources': {
                'text_sources': [m for m in retrieved_items['metadatas'] if m['type'] == 'text'],
                'image_sources': [m for m in retrieved_items['metadatas'] if m['type'] == 'image'],
                'image_paths': image_paths
            },
            'num_sources': len(retrieved_items['documents'])
        }
