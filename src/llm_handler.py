import streamlit as st
import numpy as np
from llama_cpp import Llama
import logging

logger = logging.getLogger(__name__)

def estimate_tokens(text):
    return len(text) // 4

async def get_answer(question, chunks, index, chat_history, embedder, llm, top_k, max_context_tokens, max_tokens, context_window):
    try:
        q_embedding = embedder.encode([question])
        distances, indices = index.search(q_embedding, top_k)
        context = "\n\n".join([chunks[i] for i in indices[0]])

        context_tokens = estimate_tokens(context)
        if context_tokens > max_context_tokens:
            context = context[:max_context_tokens * 4]
            logger.warning("Context truncated to fit within token limit.")
            st.warning("Context truncated to fit within token limit.")

        history_prompt = ""
        for speaker, msg in chat_history[-1:]:
            if speaker == "You":
                history_prompt += f"Question: {msg}\n"
            else:
                history_prompt += f"Answer: {msg}\n"

        prompt = f"""[INST] Answer the question using only the provided story context. If the answer is not in the context, say "The provided context does not contain enough information to answer this question."

Context:
{context}

Question: {question}
Answer: [/INST]"""

        prompt_tokens = estimate_tokens(prompt)
        logger.debug(f"Prompt tokens: {prompt_tokens}, Context window: {context_window}")
        if prompt_tokens > context_window:
            logger.error(f"Prompt too long ({prompt_tokens} tokens).")
            st.error(f"Prompt too long ({prompt_tokens} tokens). Try a shorter question or smaller file.")
            raise ValueError("Prompt exceeds context window")

        response = llm(prompt, max_tokens=max_tokens, stop=["</s>"])
        answer = response['choices'][0]['text'].strip()

        # Hallucination check
        answer_embedding = embedder.encode([answer])
        context_embedding = embedder.encode([context])
        similarity = np.dot(answer_embedding, context_embedding.T) / (
            np.linalg.norm(answer_embedding) * np.linalg.norm(context_embedding)
        )
        if similarity < 0.5:
            logger.warning("Answer may contain information not grounded in context.")
            st.warning("The answer may contain information not grounded in the provided context.")

        logger.info("Answer generated successfully.")
        return answer
    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        st.error(f"Error generating answer: {e}")
        raise