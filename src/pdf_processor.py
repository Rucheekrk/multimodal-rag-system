"""
PDF processing: text extraction, chunking, and image extraction
"""
import fitz  # PyMuPDF
from PIL import Image
import io
from pathlib import Path
from typing import List, Dict
import sys
sys.path.append(str(Path(__file__).parent.parent))
import config

class PDFProcessor:
    def __init__(self, min_image_size=None, max_chunk_tokens=None):
        self.min_image_size = min_image_size or config.MIN_IMAGE_SIZE
        self.max_chunk_tokens = max_chunk_tokens or config.CHUNK_MAX_TOKENS
    
    def extract_text_chunks(self, pdf_path: str, pdf_name: str) -> List[Dict]:
        """
        Extract text from PDF and chunk by paragraphs
        
        Args:
            pdf_path: Path to PDF file
            pdf_name: Name of PDF file
            
        Returns:
            List of dictionaries containing chunk data
        """
        doc = fitz.open(pdf_path)
        chunks = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            
            # Skip empty pages
            if not text.strip():
                continue
            
            # Split by double newlines (paragraphs)
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
            
            current_chunk = ""
            for para in paragraphs:
                # Rough token estimate (1 token ≈ 4 chars)
                para_tokens = len(para) / 4
                
                # If paragraph itself is too long, split it by sentences
                if para_tokens > self.max_chunk_tokens:
                    # Save current chunk if exists
                    if current_chunk.strip():
                        chunks.append({
                            'pdf_name': pdf_name,
                            'page_num': page_num + 1,
                            'type': 'text',
                            'content': current_chunk.strip(),
                            'char_count': len(current_chunk.strip())
                        })
                        current_chunk = ""
                    
                    # Split long paragraph by sentences
                    sentences = para.replace('!', '.').replace('?', '.').split('.')
                    sentences = [s.strip() + '.' for s in sentences if s.strip()]
                    
                    temp_chunk = ""
                    for sentence in sentences:
                        if len(temp_chunk + sentence) / 4 < self.max_chunk_tokens:
                            temp_chunk += sentence + " "
                        else:
                            if temp_chunk.strip():
                                chunks.append({
                                    'pdf_name': pdf_name,
                                    'page_num': page_num + 1,
                                    'type': 'text',
                                    'content': temp_chunk.strip(),
                                    'char_count': len(temp_chunk.strip())
                                })
                            temp_chunk = sentence + " "
                    
                    # Add remaining sentences
                    if temp_chunk.strip():
                        current_chunk = temp_chunk
                    continue
                
                # Normal case: paragraph fits in chunk size
                estimated_tokens = len(current_chunk + para) / 4
                
                if estimated_tokens < self.max_chunk_tokens:
                    current_chunk += para + "\n\n"
                else:
                    if current_chunk.strip():
                        chunks.append({
                            'pdf_name': pdf_name,
                            'page_num': page_num + 1,
                            'type': 'text',
                            'content': current_chunk.strip(),
                            'char_count': len(current_chunk.strip())
                        })
                    current_chunk = para + "\n\n"
            
            # Add remaining chunk for this page
            if current_chunk.strip():
                chunks.append({
                    'pdf_name': pdf_name,
                    'page_num': page_num + 1,
                    'type': 'text',
                    'content': current_chunk.strip(),
                    'char_count': len(current_chunk.strip())
                })
        
        doc.close()
        return chunks
    
    def extract_images(self, pdf_path: str, pdf_name: str, kb_name: str) -> List[Dict]:
        """
        Extract images from PDF
        
        Args:
            pdf_path: Path to PDF file
            pdf_name: Name of PDF file
            kb_name: Knowledge base name (for organizing images)
            
        Returns:
            List of dictionaries containing image data
        """
        # Create KB-specific image directory
        kb_image_dir = config.IMAGES_PATH / kb_name
        kb_image_dir.mkdir(exist_ok=True)
        
        doc = fitz.open(pdf_path)
        images = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images(full=True)
            
            for img_index, img in enumerate(image_list):
                try:
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    
                    # Load image to check size
                    img_pil = Image.open(io.BytesIO(image_bytes))
                    width, height = img_pil.size
                    
                    # Filter small images (logos, icons)
                    if width >= self.min_image_size and height >= self.min_image_size:
                        # Save image with unique name
                        pdf_stem = Path(pdf_name).stem
                        img_filename = f"{pdf_stem}_page{page_num+1}_img{img_index}.png"
                        img_path = kb_image_dir / img_filename
                        
                        # Convert to RGB if necessary
                        if img_pil.mode in ('RGBA', 'LA', 'P'):
                            img_pil = img_pil.convert('RGB')
                        
                        img_pil.save(img_path)
                        
                        images.append({
                            'pdf_name': pdf_name,
                            'page_num': page_num + 1,
                            'type': 'image',
                            'content': str(img_path),
                            'width': width,
                            'height': height
                        })
                except Exception as e:
                    print(f"Warning: Could not extract image {img_index} from page {page_num+1}: {e}")
                    continue
        
        doc.close()
        return images
    
    def process_pdf(self, pdf_path: str, kb_name: str) -> Dict:
        """
        Process a single PDF: extract text chunks and images
        
        Args:
            pdf_path: Path to PDF file
            kb_name: Knowledge base name
            
        Returns:
            Dictionary with text_chunks and images lists
        """
        pdf_name = Path(pdf_path).name
        
        print(f"Processing: {pdf_name}")
        
        # Extract text chunks
        text_chunks = self.extract_text_chunks(pdf_path, pdf_name)
        print(f"  - Extracted {len(text_chunks)} text chunks")
        
        # Extract images
        images = self.extract_images(pdf_path, pdf_name, kb_name)
        print(f"  - Extracted {len(images)} images")
        
        return {
            'pdf_name': pdf_name,
            'text_chunks': text_chunks,
            'images': images,
            'total_items': len(text_chunks) + len(images)
        }
