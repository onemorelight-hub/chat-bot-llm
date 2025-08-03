import streamlit as st
import os
import tempfile
from PyPDF2 import PdfReader
import docx
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from llama_cpp import Llama

# ---------------- CONFIG ----------------
EMBED_MODEL_NAME = 'all-MiniLM-L6-v2'
LLM_MODEL_PATH = "models/mistral-7b-instruct-v0.1.Q4_K_M.gguf"  # Replace with smaller model if needed
CHUNK_SIZE = 200  # Reduced for faster processing
CHUNK_OVERLAP = 50  # Reduced overlap
TOP_K = 1  # Reduced to minimize context
MAX_CONTEXT_TOKENS = 1500  # Reduced to fit smaller context window
# ----------------------------------------

# Initialize embedding model
try:
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    st.write("Embedding model loaded successfully.")
except Exception as e:
    st.error(f"Failed to load embedding model: {e}")
    st.stop()

# Load LLM
def load_llm():
    try:
        if not os.path.exists(LLM_MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {LLM_MODEL_PATH}")
        llm = Llama(model_path=LLM_MODEL_PATH, n_ctx=2048, verbose=False)  # Reduced context window
        st.write("LLM loaded successfully.")
        return llm
    except Exception as e:
        st.error(f"Failed to load LLM: {e}. Please ensure the model file exists at {LLM_MODEL_PATH}.")
        st.stop()

llm = load_llm()

# --------- File Loaders ----------
def load_pdf_text(uploaded_file):
    try:
        reader = PdfReader(uploaded_file)
        text = "\n".join([page.extract_text() or "" for page in reader.pages])
        st.write(f"PDF file read successfully. Extracted {len(text)} characters.")
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        st.stop()

def load_txt_text(uploaded_file):
    try:
        text = uploaded_file.read().decode('utf-8')
        st.write(f"TXT file read successfully. Extracted {len(text)} characters.")
        return text
    except Exception as e:
        st.error(f"Error reading TXT: {e}")
        st.stop()

def load_docx_text(uploaded_file):
    try:
        doc = docx.Document(uploaded_file)
        text = "\n".join([para.text for para in doc.paragraphs])
        st.write(f"DOCX file read successfully. Extracted {len(text)} characters.")
        return text
    except Exception as e:
        st.error(f"Error reading DOCX: {e}")
        st.stop()

# --------- Chunking ----------
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    try:
        words = text.split()
        chunks = [" ".join(words[i:i + size]) for i in range(0, len(words), size - overlap)]
        st.write(f"Created {len(chunks)} chunks from text.")
        return chunks
    except Exception as e:
        st.error(f"Error chunking text: {e}")
        st.stop()

# --------- Embedding & Index ----------
@st.cache_data
def build_index(_chunks, _file_name):
    try:
        embeddings = embedder.encode(_chunks, convert_to_numpy=True)
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
        st.write(f"FAISS index built with {len(_chunks)} embeddings.")
        return index, embeddings
    except Exception as e:
        st.error(f"Error building index: {e}")
        st.stop()

# --------- Token Estimation ----------
def estimate_tokens(text):
    return len(text) // 4

# --------- Retrieval + Answering ----------
def get_answer(question, chunks, index, chat_history):
    try:
        q_embedding = embedder.encode([question])
        distances, indices = index.search(q_embedding, TOP_K)
        context = "\n\n".join([chunks[i] for i in indices[0]])

        # Limit context size
        context_tokens = estimate_tokens(context)
        if context_tokens > MAX_CONTEXT_TOKENS:
            context = context[:MAX_CONTEXT_TOKENS * 4]
            st.warning("Context truncated to fit within token limit.")

        history_prompt = ""
        for speaker, msg in chat_history[-1:]:  # Only last exchange
            if speaker == "You":
                history_prompt += f"Question: {msg}\n"
            else:
                history_prompt += f"Answer: {msg}\n"

        # Strict, concise prompt
        prompt = f"""[INST] Answer the question using only the provided story context. If the answer is not in the context, say "The provided context does not contain enough information to answer this question."

Context:
{context}

Question: {question}
Answer: [/INST]"""

        prompt_tokens = estimate_tokens(prompt)
        if prompt_tokens > 2048:
            st.error(f"Prompt too long ({prompt_tokens} tokens). Try a shorter question or smaller file.")
            st.stop()

        response = llm(prompt, max_tokens=200, stop=["</s>"])  # Reduced max_tokens
        answer = response['choices'][0]['text'].strip()

        # Basic hallucination check
        answer_embedding = embedder.encode([answer])
        context_embedding = embedder.encode([context])
        similarity = np.dot(answer_embedding, context_embedding.T) / (
            np.linalg.norm(answer_embedding) * np.linalg.norm(context_embedding)
        )
        if similarity < 0.5:
            st.warning("The answer may contain information not grounded in the provided context.")

        return answer
    except Exception as e:
        st.error(f"Error generating answer: {e}")
        st.stop()

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="📚 Offline Story Chatbot", layout="wide")
st.title("📖 Chat with a Story (Offline, Local AI)")

# Check for model file
if not os.path.exists(LLM_MODEL_PATH):
    st.error(f"Model file not found at {LLM_MODEL_PATH}. Please download the Mistral-7B model (e.g., from Hugging Face) and place it in the 'models' directory.")
    st.stop()

uploaded_file = st.file_uploader("Upload a story file (PDF, TXT, or DOCX)", type=["pdf", "txt", "docx"])

if uploaded_file:
    with st.spinner("Reading and indexing the story..."):
        try:
            file_type = uploaded_file.name.split(".")[-1].lower()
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

            chunks = chunk_text(story_text)
            index, _ = build_index(chunks, uploaded_file.name)  # Cache based on file name
            st.success("Story loaded! Start chatting below.")
        except Exception as e:
            st.error(f"Error processing file: {e}")
            st.stop()

    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # User input
    user_input = st.chat_input("Ask your question about the story...")

    if user_input:
        with st.spinner("Thinking..."):
            try:
                answer = get_answer(user_input, chunks, index, st.session_state.chat_history)
                st.session_state.chat_history.append(("You", user_input))
                st.session_state.chat_history.append(("Bot", answer))
            except Exception as e:
                st.error(f"Error processing question: {e}")

    # Show chat history
    for speaker, message in st.session_state.chat_history:
        with st.chat_message(speaker):
            st.markdown(message)

else:
    st.info("Upload a story file to begin chatting with it.")