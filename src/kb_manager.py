"""
Knowledge base metadata management
"""
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import sys
sys.path.append(str(Path(__file__).parent.parent))
import config

class KBManager:
    def __init__(self):
        self.metadata_path = config.METADATA_PATH
        self.metadata = self.load_metadata()
    
    def load_metadata(self) -> Dict:
        """Load metadata from JSON file"""
        if self.metadata_path.exists():
            with open(self.metadata_path, 'r') as f:
                return json.load(f)
        return {}
    
    def save_metadata(self):
        """Save metadata to JSON file"""
        with open(self.metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def create_kb(self, kb_name: str) -> bool:
        """
        Create a new knowledge base entry
        
        Args:
            kb_name: Name of the knowledge base
            
        Returns:
            True if created, False if already exists
        """
        if kb_name in self.metadata:
            return False
        
        self.metadata[kb_name] = {
            'pdfs': [],
            'created': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_chunks': 0,
            'total_images': 0
        }
        self.save_metadata()
        return True
    
    def kb_exists(self, kb_name: str) -> bool:
        """Check if knowledge base exists"""
        return kb_name in self.metadata
    
    def add_pdf_to_kb(self, kb_name: str, pdf_name: str, num_chunks: int, num_images: int) -> bool:
        """
        Add PDF to knowledge base metadata
        
        Args:
            kb_name: Name of the knowledge base
            pdf_name: Name of the PDF file
            num_chunks: Number of text chunks extracted
            num_images: Number of images extracted
            
        Returns:
            True if added, False if PDF already exists in KB
        """
        if kb_name not in self.metadata:
            self.create_kb(kb_name)
        
        # Check for duplicate
        if pdf_name in self.metadata[kb_name]['pdfs']:
            return False
        
        # Add PDF
        self.metadata[kb_name]['pdfs'].append(pdf_name)
        self.metadata[kb_name]['last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.metadata[kb_name]['total_chunks'] += num_chunks
        self.metadata[kb_name]['total_images'] += num_images
        
        self.save_metadata()
        return True
    
    def get_kb_info(self, kb_name: str) -> Optional[Dict]:
        """Get information about a knowledge base"""
        return self.metadata.get(kb_name)
    
    def list_all_kbs(self) -> List[str]:
        """Get list of all knowledge base names"""
        return list(self.metadata.keys())
    
    def delete_kb(self, kb_name: str) -> bool:
        """
        Delete knowledge base metadata
        
        Args:
            kb_name: Name of the knowledge base
            
        Returns:
            True if deleted, False if doesn't exist
        """
        if kb_name in self.metadata:
            del self.metadata[kb_name]
            self.save_metadata()
            return True
        return False
    
    def get_kb_stats(self) -> Dict:
        """Get statistics for all knowledge bases"""
        stats = {
            'total_kbs': len(self.metadata),
            'total_pdfs': sum(len(kb['pdfs']) for kb in self.metadata.values()),
            'total_chunks': sum(kb['total_chunks'] for kb in self.metadata.values()),
            'total_images': sum(kb['total_images'] for kb in self.metadata.values())
        }
        return stats
    
    def check_storage_limit(self, kb_name: str) -> Dict:
        """
        Check if knowledge base is approaching storage limits
        
        Returns:
            Dictionary with warning flags
        """
        if kb_name not in self.metadata:
            return {'warning': False}
        
        kb_info = self.metadata[kb_name]
        num_pdfs = len(kb_info['pdfs'])
        
        warning = {
            'warning': False,
            'message': '',
            'num_pdfs': num_pdfs,
            'limit': config.MAX_PDFS_WARNING
        }
        
        if num_pdfs >= config.MAX_PDFS_WARNING:
            warning['warning'] = True
            warning['message'] = f"⚠️ Knowledge base has {num_pdfs} PDFs. Performance may degrade with large collections."
        
        return warning
