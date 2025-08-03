import streamlit as st
import yaml
import os
import logging
import asyncio
import time
from src.file_loader import load_pdf_text, load_txt_text, load_docx_text
from src.text_processor import chunk_text, build_index
from src.llm_handler import get_answer, estimate_tokens
from src.cache_manager import save_cache, load_cache
from llama_cpp import Llama

# Load configuration
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Setup logging
logging.basicConfig(
    filename=config['logging']['file'],
    level=getattr(logging, config['logging']['level']),
    format='%(asctime)s %(levelname)s %(name)s %(message)s'
)
logger = logging.getLogger(__name__)

# Load CSS
with open("static/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Initialize LLM
@st.cache_resource
def load_llm():
    try:
        if not os.path.exists(config['llm']['model_path']):
            raise FileNotFoundError(f"Model file not found at {config['llm']['model_path']}")
        llm = Llama(
            model_path=config['llm']['model_path'],
            n_ctx=config['llm']['context_window'],
            verbose=False
        )
        logger.info("LLM loaded successfully.")
        return llm
    except Exception as e:
        logger.error(f"Failed to load LLM: {e}")
        st.error(f"Failed to load LLM: {e}. Please ensure the model file exists.")
        st.stop()

llm = load_llm()

# Streamlit UI
st.set_page_config(page_title=config['app']['title'], layout="wide")
st.title(config['app']['title'])

# Sidebar for configuration
with st.sidebar:
    st.header("Settings")
    chunk_size = st.number_input("Chunk Size", min_value=100, max_value=500, value=config['embedding']['chunk_size'])
    top_k = st.number_input("Top K Chunks", min_value=1, max_value=5, value=config['embedding']['top_k'])
    model_options = ["all-MiniLM-L12-v2", "all-MiniLM-L6-v2"]
    selected_model = st.selectbox("Embedding Model", model_options, index=model_options.index(config['embedding']['model_name']))

# File uploader with size limit
uploaded_file = st.file_uploader(
    "Upload a story file (PDF, TXT, or DOCX)",
    type=config['app']['supported_file_types'],
    help=f"Max file size: {config['app']['max_file_size_mb']}MB"
)

if uploaded_file:
    # Validate file size
    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > config['app']['max_file_size_mb']:
        st.error(f"File size ({file_size_mb:.2f}MB) exceeds maximum limit ({config['app']['max_file_size_mb']}MB).")
        st.stop()

    with st.spinner("Reading and indexing the story..."):
        try:
            # Load cached data if available
            cache_data = load_cache(config['cache']['directory'], uploaded_file.name)
            if cache_data:
                chunks, index, embedder = cache_data['chunks'], cache_data['index'], cache_data['embedder']
            else:
                file_type = uploaded_file.name.split(".")[-1].lower()
                logger.info(f"Processing file type: {file_type}")
                st.write(f"Processing file type: {file_type}")
                
                if file_type == "pdf":
                    story_text = load_pdf_text(uploaded_file)
                elif file_type == "txt":
                    story_text = load_txt_text(uploaded_file)
                elif file_type == "docx":
                    story_text = load_docx_text(uploaded_file)
                else:
                    st.error("Unsupported file type.")
                    st.stop()

                chunks = chunk_text(story_text, chunk_size, config['embedding']['chunk_overlap'])
                index, embeddings, embedder = build_index(chunks, uploaded_file.name, selected_model)
                save_cache(
                    {"chunks": chunks, "index": index, "embedder": embedder},
                    config['cache']['directory'],
                    uploaded_file.name
                )

            st.success("Story loaded! Start chatting below.")
        except Exception as e:
            logger.error(f"Error processing file: {e}")
            st.error(f"Error processing file: {e}")
            st.stop()

    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # User input
    user_input = st.chat_input("Ask your question about the story...")
    if user_input:
        # Sanitize input
        user_input = user_input.strip()
        if len(user_input) > 500:
            st.error("Question too long. Please keep it under 500 characters.")
            st.stop()

        with st.spinner("Thinking..."):
            try:
                start_time = time.time()
                answer = asyncio.run(get_answer(
                    user_input, chunks, index, st.session_state.chat_history,
                    embedder, llm, top_k, config['embedding']['max_context_tokens'],
                    config['llm']['max_tokens'], config['llm']['context_window']
                ))
                response_time = time.time() - start_time
                logger.info(f"Response time: {response_time:.2f} seconds")
                st.session_state.chat_history.append(("You", user_input))
                st.session_state.chat_history.append(("Bot", answer))
            except Exception as e:
                logger.error(f"Error processing question: {e}")
                st.error(f"Error processing question: {e}")

    # Show chat history
    for speaker, message in st.session_state.chat_history:
        with st.chat_message(speaker):
            st.markdown(message)

else:
    st.info("Upload a story file to begin chatting with it.")