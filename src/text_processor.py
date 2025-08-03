import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import logging

logger = logging.getLogger(__name__)

def chunk_text(text, size, overlap):
    try:
        words = text.split()
        chunks = [" ".join(words[i:i + size]) for i in range(0, len(words), size - overlap)]
        logger.info(f"Created {len(chunks)} chunks from text.")
        st.write(f"Created {len(chunks)} chunks from text.")
        return chunks
    except Exception as e:
        logger.error(f"Error chunking text: {e}")
        st.error(f"Error chunking text: {e}")
        raise

@st.cache_data
def build_index(_chunks, _file_name, model_name):
    try:
        embedder = SentenceTransformer(model_name)
        embeddings = embedder.encode(_chunks, convert_to_numpy=True, show_progress_bar=False)
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
        logger.info(f"FAISS index built with {len(_chunks)} embeddings.")
        st.write(f"FAISS index built with {len(_chunks)} embeddings.")
        return index, embeddings, embedder
    except Exception as e:
        logger.error(f"Error building index: {e}")
        st.error(f"Error building index: {e}")
        raise