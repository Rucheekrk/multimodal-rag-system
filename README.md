# Multimodal RAG System

A Retrieval-Augmented Generation (RAG) system that processes technical PDFs with text and images, enabling multimodal question answering.

## Features

- 📚 **Multiple Knowledge Bases**: Create separate collections for different document sets
- 📄 **PDF Processing**: Extracts text chunks and images from PDFs
- 🖼️ **Multimodal Embeddings**: Uses CLIP to embed both text and images in shared space
- 🔍 **Semantic Search**: Find relevant information across text and images
- 💬 **Question Answering**: Uses LLaVA for multimodal RAG responses
- 📊 **Interactive UI**: Streamlit interface for easy management

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Ollama and LLaVA

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull LLaVA model
ollama pull llava
```

### 3. Verify Ollama is Running

```bash
ollama list
```

You should see `llava` in the list.

## Usage

### Run the Application

```bash
streamlit run app.py
```

### Workflow

#### Tab 1: Manage Knowledge Bases
1. Create a new KB or select existing one
2. Upload PDFs (up to 50 at once)
3. Click "Process PDFs" to extract and embed content
4. View all KBs and delete if needed

#### Tab 2: Ask Questions
1. Select a knowledge base
2. Enter your question
3. Adjust number of results (top-k)
4. Click "Get Answer"
5. View answer with sources (text + images)

#### Tab 3: Inspect Knowledge Base
1. Select a KB to view statistics
2. Browse sample chunks and images
3. Filter by specific PDF

## Project Structure

```
multimodal-rag-system/
├── src/
│   ├── pdf_processor.py      # PDF extraction
│   ├── embedder.py            # CLIP embeddings
│   ├── vector_store.py        # ChromaDB operations
│   ├── kb_manager.py          # Metadata management
│   └── qa_system.py           # RAG with LLaVA
├── data/
│   ├── chroma_db/             # Vector database
│   ├── extracted_images/      # PDF images
│   └── kb_metadata.json       # KB metadata
├── app.py                     # Streamlit UI
├── config.py                  # Settings
└── requirements.txt
```

## Configuration

Edit `config.py` to customize:
- Embedding model
- Chunk size
- Image filtering
- Top-k results
- Storage limits

## Troubleshooting

### Ollama not found
```bash
# Check if Ollama is running
ollama list

# Start Ollama service
ollama serve
```

### CUDA out of memory
- Reduce batch size in embedder.py
- Use CPU instead: Set device to "cpu" in embedder.py

### Large knowledge bases slow
- Increase `MAX_PDFS_WARNING` in config.py
- Consider using FAISS for >10k vectors

## Future Enhancements

- [ ] Add more LLM options (GPT-4V, Claude)
- [ ] Support more file types (DOCX, PPTX)
- [ ] Advanced filtering and search
- [ ] Conversation history
- [ ] Authentication and user management

## License

MIT
