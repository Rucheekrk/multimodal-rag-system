"""
Streamlit UI for Multimodal RAG System
"""
import streamlit as st
import tempfile
import shutil
from pathlib import Path
import pandas as pd
from PIL import Image
import io

# Import our modules
from src.pdf_processor import PDFProcessor
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.kb_manager import KBManager
from src.qa_system import QASystem
import config

# Page config
st.set_page_config(
    page_title="Multimodal RAG System",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if 'kb_manager' not in st.session_state:
    st.session_state.kb_manager = KBManager()
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = VectorStore()
if 'embedder' not in st.session_state:
    st.session_state.embedder = None  # Lazy load
if 'qa_system' not in st.session_state:
    st.session_state.qa_system = QASystem()

# Title
st.title("📚 Multimodal RAG System")
st.markdown("Build knowledge bases from PDFs and ask questions using text and images")

# Create tabs
tab1, tab2, tab3 = st.tabs(["📁 Manage Knowledge Bases", "💬 Ask Questions", "📊 Inspect Knowledge Base"])

# ============================================================================
# TAB 1: MANAGE KNOWLEDGE BASES
# ============================================================================
with tab1:
    st.header("Manage Knowledge Bases")
    
    # Section A: Create/Select KB
    st.subheader("1. Select or Create Knowledge Base")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        kb_action = st.radio(
            "Choose action:",
            ["Create New KB", "Add to Existing KB"],
            key="kb_action"
        )
    
    with col2:
        if kb_action == "Create New KB":
            kb_name = st.text_input(
                "Knowledge Base Name:",
                placeholder="e.g., Medical_Reports_2024",
                key="new_kb_name"
            )
        else:
            existing_kbs = st.session_state.kb_manager.list_all_kbs()
            if existing_kbs:
                kb_name = st.selectbox(
                    "Select Knowledge Base:",
                    existing_kbs,
                    key="existing_kb_name"
                )
            else:
                st.warning("No existing knowledge bases. Please create a new one.")
                kb_name = None
    
    st.divider()
    
    # Section B: Upload PDFs
    st.subheader("2. Upload PDFs")
    
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=['pdf'],
        accept_multiple_files=True,
        key="pdf_uploader"
    )
    
    if uploaded_files:
        st.info(f"📄 {len(uploaded_files)} PDF(s) selected")
        
        # Check upload limit
        if len(uploaded_files) > config.MAX_PDFS_PER_UPLOAD:
            st.error(f"⚠️ Maximum {config.MAX_PDFS_PER_UPLOAD} PDFs per upload. Please select fewer files.")
        else:
            # Show file names
            with st.expander("View selected files"):
                for f in uploaded_files:
                    st.write(f"• {f.name}")
    
    # Process button
    if st.button("🚀 Process PDFs", type="primary", disabled=not uploaded_files or not kb_name):
        if kb_action == "Create New KB":
            # Create new KB
            if st.session_state.kb_manager.kb_exists(kb_name):
                st.error(f"❌ Knowledge base '{kb_name}' already exists. Please choose a different name.")
            else:
                st.session_state.kb_manager.create_kb(kb_name)
                st.success(f"✅ Created new knowledge base: '{kb_name}'")
        
        # Check storage limits
        limit_check = st.session_state.kb_manager.check_storage_limit(kb_name)
        if limit_check['warning']:
            st.warning(limit_check['message'])
        
        # Initialize components
        if st.session_state.embedder is None:
            with st.spinner("Loading embedding model (first time only)..."):
                st.session_state.embedder = Embedder()
        
        pdf_processor = PDFProcessor()
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        all_embeddings = []
        all_documents = []
        all_metadatas = []
        all_ids = []
        
        skipped_pdfs = []
        processed_pdfs = []
        
        # Process each PDF
        for idx, uploaded_file in enumerate(uploaded_files):
            pdf_name = uploaded_file.name
            
            # Check for duplicates
            if not st.session_state.kb_manager.add_pdf_to_kb(kb_name, pdf_name, 0, 0):
                skipped_pdfs.append(pdf_name)
                status_text.warning(f"⚠️ Skipping {pdf_name} (already in KB)")
                continue
            
            status_text.info(f"Processing {pdf_name}... ({idx+1}/{len(uploaded_files)})")
            
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name
            
            try:
                # Process PDF
                result = pdf_processor.process_pdf(tmp_path, kb_name)
                
                text_chunks = result['text_chunks']
                images = result['images']
                
                # Generate embeddings for text chunks
                if text_chunks:
                    texts = [chunk['content'] for chunk in text_chunks]
                    text_embeddings = st.session_state.embedder.embed_batch_text(texts)
                    
                    for chunk, embedding in zip(text_chunks, text_embeddings):
                        chunk_id = f"{kb_name}_{pdf_name}_text_{len(all_ids)}"
                        all_embeddings.append(embedding)
                        all_documents.append(chunk['content'])
                        all_metadatas.append({
                            'pdf_name': chunk['pdf_name'],
                            'page_num': chunk['page_num'],
                            'type': 'text'
                        })
                        all_ids.append(chunk_id)
                
                # Generate embeddings for images
                if images:
                    image_paths = [img['content'] for img in images]
                    image_embeddings = st.session_state.embedder.embed_batch_images(image_paths)
                    
                    for img, embedding in zip(images, image_embeddings):
                        img_id = f"{kb_name}_{pdf_name}_image_{len(all_ids)}"
                        all_embeddings.append(embedding)
                        all_documents.append(img['content'])  # Store image path
                        all_metadatas.append({
                            'pdf_name': img['pdf_name'],
                            'page_num': img['page_num'],
                            'type': 'image'
                        })
                        all_ids.append(img_id)
                
                # Update metadata with correct counts
                st.session_state.kb_manager.metadata[kb_name]['pdfs'].remove(pdf_name)
                st.session_state.kb_manager.add_pdf_to_kb(
                    kb_name, pdf_name, len(text_chunks), len(images)
                )
                
                processed_pdfs.append(pdf_name)
                
            except Exception as e:
                st.error(f"Error processing {pdf_name}: {str(e)}")
            finally:
                # Clean up temp file
                Path(tmp_path).unlink(missing_ok=True)
            
            # Update progress
            progress_bar.progress((idx + 1) / len(uploaded_files))
        
        # Add all embeddings to vector store
        if all_embeddings:
            status_text.info("Adding embeddings to vector store...")
            st.session_state.vector_store.add_to_kb(
                kb_name=kb_name,
                embeddings=all_embeddings,
                documents=all_documents,
                metadatas=all_metadatas,
                ids=all_ids
            )
        
        # Show results
        progress_bar.progress(1.0)
        status_text.empty()
        
        if processed_pdfs:
            st.success(f"✅ Successfully processed {len(processed_pdfs)} PDF(s)")
            kb_info = st.session_state.kb_manager.get_kb_info(kb_name)
            st.info(f"""
            **Knowledge Base: '{kb_name}'**
            - Total PDFs: {len(kb_info['pdfs'])}
            - Total Chunks: {kb_info['total_chunks']}
            - Total Images: {kb_info['total_images']}
            """)
        
        if skipped_pdfs:
            st.warning(f"⚠️ Skipped {len(skipped_pdfs)} duplicate PDF(s): {', '.join(skipped_pdfs)}")
    
    st.divider()
    
    # Section C: View All KBs
    st.subheader("3. Existing Knowledge Bases")
    
    all_kbs = st.session_state.kb_manager.list_all_kbs()
    
    if not all_kbs:
        st.info("No knowledge bases yet. Create one above!")
    else:
        # Create DataFrame for display
        kb_data = []
        for kb_name in all_kbs:
            info = st.session_state.kb_manager.get_kb_info(kb_name)
            kb_data.append({
                'Name': kb_name,
                'PDFs': len(info['pdfs']),
                'Chunks': info['total_chunks'],
                'Images': info['total_images'],
                'Created': info['created'],
                'Last Updated': info['last_updated']
            })
        
        df = pd.DataFrame(kb_data)
        st.dataframe(df, use_container_width=True)
        
        # Export to CSV
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Export Statistics to CSV",
            data=csv,
            file_name="kb_statistics.csv",
            mime="text/csv"
        )
        
        # Show details and delete options
        st.subheader("Knowledge Base Details")
        
        for kb_name in all_kbs:
            with st.expander(f"📚 {kb_name}"):
                info = st.session_state.kb_manager.get_kb_info(kb_name)
                
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.write("**PDFs in this knowledge base:**")
                    for pdf in info['pdfs']:
                        st.write(f"• {pdf}")
                    
                    st.write(f"\n**Statistics:**")
                    st.write(f"- Text chunks: {info['total_chunks']}")
                    st.write(f"- Images: {info['total_images']}")
                    st.write(f"- Created: {info['created']}")
                    st.write(f"- Last updated: {info['last_updated']}")
                
                with col2:
                    if st.button(f"🗑️ Delete", key=f"delete_{kb_name}"):
                        if st.session_state.vector_store.delete_kb(kb_name):
                            st.session_state.kb_manager.delete_kb(kb_name)
                            st.success(f"Deleted '{kb_name}'")
                            st.rerun()
                        else:
                            st.error("Error deleting KB")

# ============================================================================
# TAB 2: ASK QUESTIONS
# ============================================================================
with tab2:
    st.header("Ask Questions")
    
    all_kbs = st.session_state.kb_manager.list_all_kbs()
    
    if not all_kbs:
        st.warning("⚠️ No knowledge bases available. Please create one in the 'Manage Knowledge Bases' tab.")
    else:
        # Select KB
        selected_kb = st.selectbox(
            "Select Knowledge Base:",
            all_kbs,
            key="query_kb_select"
        )
        
        # Show KB info
        kb_info = st.session_state.kb_manager.get_kb_info(selected_kb)
        st.info(f"📊 {len(kb_info['pdfs'])} PDFs • {kb_info['total_chunks']} chunks • {kb_info['total_images']} images")
        
        # Query input
        user_query = st.text_area(
            "Your Question:",
            placeholder="e.g., What are the key findings in the research?",
            height=100,
            key="user_query"
        )
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            top_k = st.slider(
                "Number of results to retrieve:",
                min_value=1,
                max_value=10,
                value=config.DEFAULT_TOP_K,
                key="top_k_slider"
            )
        
        with col2:
            st.write("")  # Spacing
            st.write("")  # Spacing
            search_button = st.button("🔍 Get Answer", type="primary", disabled=not user_query)
        
        if search_button and user_query:
            # Initialize embedder if needed
            if st.session_state.embedder is None:
                with st.spinner("Loading embedding model..."):
                    st.session_state.embedder = Embedder()
            
            with st.spinner("Searching knowledge base..."):
                # Generate query embedding
                query_embedding = st.session_state.embedder.embed_text(user_query)
                
                # Search vector store
                search_results = st.session_state.vector_store.search_kb(
                    kb_name=selected_kb,
                    query_embedding=query_embedding,
                    top_k=top_k
                )
                
                if 'error' in search_results:
                    st.error(search_results['error'])
                else:
                    # Generate answer using RAG
                    with st.spinner("Generating answer..."):
                        rag_result = st.session_state.qa_system.query_rag(
                            user_query=user_query,
                            retrieved_items=search_results
                        )
                    
                    # Display answer
                    st.subheader("Answer:")
                    st.markdown(f"**{rag_result['answer']}**")
                    
                    st.divider()
                    
                    # Display sources
                    with st.expander("📄 Retrieved Sources", expanded=True):
                        st.write(f"**Found {rag_result['num_sources']} relevant sources**")
                        
                        # Text sources
                        text_sources = rag_result['sources']['text_sources']
                        if text_sources:
                            st.subheader("Text Chunks:")
                            for idx, (doc, meta, dist) in enumerate(zip(
                                search_results['documents'],
                                search_results['metadatas'],
                                search_results['distances']
                            )):
                                if meta['type'] == 'text':
                                    with st.container():
                                        st.write(f"**Source {idx+1}** (Similarity: {1-dist:.2%})")
                                        st.write(f"📄 {meta['pdf_name']} - Page {meta['page_num']}")
                                        st.text_area(
                                            f"Content {idx+1}",
                                            value=doc,
                                            height=150,
                                            key=f"text_source_{idx}",
                                            label_visibility="collapsed"
                                        )
                                        st.divider()
                        
                        # Image sources
                        image_sources = rag_result['sources']['image_sources']
                        if image_sources:
                            st.subheader("Images:")
                            
                            # Create columns for image grid
                            cols = st.columns(3)
                            img_idx = 0
                            
                            for idx, (doc, meta, dist) in enumerate(zip(
                                search_results['documents'],
                                search_results['metadatas'],
                                search_results['distances']
                            )):
                                if meta['type'] == 'image':
                                    with cols[img_idx % 3]:
                                        st.write(f"**Image {img_idx+1}** (Similarity: {1-dist:.2%})")
                                        st.write(f"📄 {meta['pdf_name']} - Page {meta['page_num']}")
                                        
                                        # Display thumbnail
                                        try:
                                            img = Image.open(doc)
                                            img.thumbnail(config.THUMBNAIL_SIZE)
                                            st.image(img, use_container_width=True)
                                            
                                            # Click to expand
                                            if st.button(f"🔍 View Full Size", key=f"img_btn_{idx}"):
                                                st.session_state[f'show_full_img_{idx}'] = True
                                            
                                            # Show full size in dialog/modal
                                            if st.session_state.get(f'show_full_img_{idx}', False):
                                                full_img = Image.open(doc)
                                                st.image(full_img, caption=f"{meta['pdf_name']} - Page {meta['page_num']}")
                                                if st.button(f"✖️ Close", key=f"close_img_{idx}"):
                                                    st.session_state[f'show_full_img_{idx}'] = False
                                                    st.rerun()
                                        
                                        except Exception as e:
                                            st.error(f"Error loading image: {e}")
                                        
                                        img_idx += 1

# ============================================================================
# TAB 3: INSPECT KNOWLEDGE BASE
# ============================================================================
with tab3:
    st.header("Inspect Knowledge Base")
    
    all_kbs = st.session_state.kb_manager.list_all_kbs()
    
    if not all_kbs:
        st.warning("⚠️ No knowledge bases available.")
    else:
        # Select KB
        inspect_kb = st.selectbox(
            "Select Knowledge Base to Inspect:",
            all_kbs,
            key="inspect_kb_select"
        )
        
        kb_info = st.session_state.kb_manager.get_kb_info(inspect_kb)
        
        # Section A: Statistics
        st.subheader("📊 Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total PDFs", len(kb_info['pdfs']))
        with col2:
            st.metric("Text Chunks", kb_info['total_chunks'])
        with col3:
            st.metric("Images", kb_info['total_images'])
        with col4:
            total_items = kb_info['total_chunks'] + kb_info['total_images']
            st.metric("Total Items", total_items)
        
        st.divider()
        
        # Section B: PDFs List
        st.subheader("📄 PDFs in this Knowledge Base")
        for pdf in kb_info['pdfs']:
            st.write(f"• {pdf}")
        
        st.divider()
        
        # Section C: Sample Data
        st.subheader("🔍 Sample Data")
        
        # Get sample from ChromaDB
        try:
            collection = st.session_state.vector_store.client.get_collection(inspect_kb)
            
            # Get all data (limited for display)
            sample_size = min(10, collection.count())
            sample_data = collection.get(limit=sample_size)
            
            # Filter by PDF if selected
            pdf_filter = st.selectbox(
                "Filter by PDF:",
                ["All PDFs"] + kb_info['pdfs'],
                key="pdf_filter"
            )
            
            # Separate text and images
            text_samples = []
            image_samples = []
            
            for doc, meta in zip(sample_data['documents'], sample_data['metadatas']):
                if pdf_filter != "All PDFs" and meta['pdf_name'] != pdf_filter:
                    continue
                
                if meta['type'] == 'text':
                    text_samples.append((doc, meta))
                else:
                    image_samples.append((doc, meta))
            
            # Display text samples
            if text_samples:
                st.write("**Sample Text Chunks:**")
                for idx, (doc, meta) in enumerate(text_samples[:5]):
                    with st.expander(f"Text {idx+1}: {meta['pdf_name']} - Page {meta['page_num']}"):
                        st.write(doc)
            
            # Display image samples
            if image_samples:
                st.write("**Sample Images:**")
                cols = st.columns(3)
                for idx, (img_path, meta) in enumerate(image_samples[:6]):
                    with cols[idx % 3]:
                        try:
                            img = Image.open(img_path)
                            img.thumbnail(config.THUMBNAIL_SIZE)
                            st.image(img, caption=f"{meta['pdf_name']} - Page {meta['page_num']}")
                            
                            # Click to view full size
                            if st.button(f"View Full", key=f"inspect_img_{idx}"):
                                st.session_state[f'inspect_full_{idx}'] = True
                            
                            if st.session_state.get(f'inspect_full_{idx}', False):
                                full_img = Image.open(img_path)
                                st.image(full_img)
                                if st.button(f"Close", key=f"inspect_close_{idx}"):
                                    st.session_state[f'inspect_full_{idx}'] = False
                                    st.rerun()
                        except Exception as e:
                            st.error(f"Error loading image: {e}")
            
            if not text_samples and not image_samples:
                st.info("No data matches the selected filter.")
        
        except Exception as e:
            st.error(f"Error loading data: {e}")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>Multimodal RAG System • Built with Streamlit, ChromaDB, CLIP, and LLaVA</p>
</div>
""", unsafe_allow_html=True)
