import streamlit as st
from PyPDF2 import PdfReader
import docx
import logging

logger = logging.getLogger(__name__)

def load_pdf_text(uploaded_file):
    try:
        reader = PdfReader(uploaded_file)
        text = "\n".join([page.extract_text() or "" for page in reader.pages])
        logger.info(f"PDF file read successfully. Extracted {len(text)} characters.")
        st.write(f"PDF file read successfully. Extracted {len(text)} characters.")
        return text
    except Exception as e:
        logger.error(f"Error reading PDF: {e}")
        st.error(f"Error reading PDF: {e}")
        raise

def load_txt_text(uploaded_file):
    try:
        text = uploaded_file.read().decode('utf-8')
        logger.info(f"TXT file read successfully. Extracted {len(text)} characters.")
        st.write(f"TXT file read successfully. Extracted {len(text)} characters.")
        return text
    except Exception as e:
        logger.error(f"Error reading TXT: {e}")
        st.error(f"Error reading TXT: {e}")
        raise

def load_docx_text(uploaded_file):
    try:
        doc = docx.Document(uploaded_file)
        text = "\n".join([para.text for para in doc.paragraphs])
        logger.info(f"DOCX file read successfully. Extracted {len(text)} characters.")
        st.write(f"DOCX file read successfully. Extracted {len(text)} characters.")
        return text
    except Exception as e:
        logger.error(f"Error reading DOCX: {e}")
        st.error(f"Error reading DOCX: {e}")
        raise