import os
import pickle
import logging
import streamlit as st

logger = logging.getLogger(__name__)

def save_cache(data, cache_dir, file_name):
    try:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"{file_name}_cache.pkl")
        with open(cache_path, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"Cache saved to {cache_path}")
    except Exception as e:
        logger.error(f"Error saving cache: {e}")
        st.error(f"Error saving cache: {e}")
        raise

def load_cache(cache_dir, file_name):
    try:
        cache_path = os.path.join(cache_dir, f"{file_name}_cache.pkl")
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                data = pickle.load(f)
            logger.info(f"Cache loaded from {cache_path}")
            return data
        return None
    except Exception as e:
        logger.error(f"Error loading cache: {e}")
        st.error(f"Error loading cache: {e}")
        raise