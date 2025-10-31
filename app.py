import streamlit as st
import pdfplumber
import re
import os
import google.generativeai as genai
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Configure Google Generative AI
google_api_key = st.sidebar.text_input("Enter your Google Gemini API Key", type="password")
if google_api_key:
    os.environ["GOOGLE_API_KEY"] = google_api_key
    genai.configure(api_key=google_api_key)
else:
    st.sidebar.warning("Please enter your Google Gemini API Key to use the app.")
    st.stop() # Stop the app if no API key is provided

def extract_questions_from_pdf(pdf_file):
    questions = []
    all_text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                all_text += text + "\n---\n"

    st.text_area("Raw Text Extracted from Questions PDF (for debugging)", all_text, height=300)

    # Extract questions from all_text
    question_pattern = re.compile(r'(\d+\.\s.*?)(?=\d+\.\s|\Z)', re.DOTALL)
    matches = question_pattern.findall(all_text) # Search in all_text now
    for match in matches:
        full_question_block = match.strip()

        # Extract the question number and the actual question text
        num_match = re.match(r'(\d+\.\s)(.*)', full_question_block, re.DOTALL)
        if num_match:
            question_number_prefix = num_match.group(1)
            remaining_block = num_match.group(2).strip()
        else:
            question_number_prefix = ""
            remaining_block = full_question_block

        # Try to separate question from options
        option_match = re.search(r'([a-d]\.\s.*(?:\n(?!\d+\.\s)[a-d]\.\s.*)*)', remaining_block, re.DOTALL)

        if option_match:
            options_text_block = option_match.group(1).strip()
            question_text = remaining_block.replace(options_text_block, '').strip()

            raw_options = re.findall(r'([a-d]\.\s.*?)(?=[a-d]\.\s|\Z)', options_text_block, re.DOTALL)
            cleaned_options = [opt.strip() for opt in raw_options]

            questions.append({"question": question_number_prefix + question_text, "options": cleaned_options})
        else:
            questions.append({"question": question_number_prefix + remaining_block, "options": []})
    return questions

def get_text_chunks(text, chunk_size=10000, chunk_overlap=1000):
    # Simple text splitter
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - chunk_overlap
        if start >= len(text) - chunk_overlap: # Avoid tiny last chunks
            break
    return chunks

embedding_cache = {}
def get_embedding(text):
    if text in embedding_cache:
        return embedding_cache[text]
    else:
        embedding = genai.embed_content(model='models/embedding-001', content=text)['embedding']
        embedding_cache[text] = embedding
        return embedding

def find_relevant_chunks(query, text_chunks, top_k=3):
    # Pre-filter chunks based on keywords
    query_keywords = set(query.lower().split())
    relevant_chunks = []
    for chunk in text_chunks:
        chunk_keywords = set(chunk.lower().split())
        if query_keywords.intersection(chunk_keywords):
            relevant_chunks.append(chunk)

    if not relevant_chunks:
        relevant_chunks = text_chunks

    query_embedding = get_embedding(query)
    similarities = []
    for i, chunk in enumerate(relevant_chunks):
        chunk_embedding = get_embedding(chunk)
        similarity = cosine_similarity([query_embedding], [chunk_embedding])[0][0]
        similarities.append((similarity, i))
    
    similarities.sort(key=lambda x: x[0], reverse=True)
    top_chunks = [relevant_chunks[i] for _, i in similarities[:top_k]]
    return "\n\n".join(top_chunks)

def get_rag_answer(question, context):
    model = genai.GenerativeModel('gemini-2.5-flash-preview-09-2025')
    prompt = f"""
    Answer the question as detailed as possible from the provided context. If it's a multiple-choice question, state the correct option and provide a brief reason based on the context.
    If the answer is not in the provided context, just say, "Answer is not available in the context", don't try to make up an answer.

    Context:\n{context}\n
    Question:\n{question}\n
    Answer and Reason:
    """
    response = model.generate_content(prompt)
    return response.text

st.title("Question Answer App")

st.header("Upload Questions PDF")
questions_pdf = st.file_uploader("Choose a PDF file with questions", type="pdf")

st.header("Upload Knowledge Base PDF (Optional)")
knowledge_base_pdf = st.file_uploader("Choose a PDF file for knowledge base", type="pdf")

if questions_pdf:
    questions = extract_questions_from_pdf(questions_pdf)

    knowledge_base_text = ""
    if knowledge_base_pdf:
        with pdfplumber.open(knowledge_base_pdf) as pdf:
            for page in pdf.pages:
                knowledge_base_text += page.extract_text()
        
        processed_chunks = get_text_chunks(knowledge_base_text)

    if questions:
        st.header("Extracted Questions")
        for i, q in enumerate(questions):
            st.write(f"**Question {i+1}:** {q['question']}")
            if q['options']:
                st.write("**Options:**")
                for opt in q['options']:
                    st.write(f"- {opt}")

        answer_all = st.button("Answer All Questions")
        
        selected_question_index = st.selectbox("Or select a single question to answer", range(len(questions)), format_func=lambda x: f"Question {x+1}")

        if answer_all:
            st.header("Answers")
            for i, q in enumerate(questions):
                st.subheader(f"Answer for Question {i+1}: {q['question']}")
                if knowledge_base_pdf:
                    context = find_relevant_chunks(q['question'], processed_chunks)
                    rag_answer = get_rag_answer(q['question'], context)
                    
                    # Check if RAG explicitly stated no answer in context
                    if "answer is not available in the context" in rag_answer.lower():
                        st.write("Answer not found in knowledge base. Querying Gemini directly...")
                        model = genai.GenerativeModel('gemini-2.5-flash-preview-09-2025')
                        prompt = f"""
                        Answer the following question. If it's a multiple-choice question, state the correct option and provide a brief reason.

                        Question:\n{q['question']}\n
                        Answer and Reason:
                        """
                        response = model.generate_content(prompt)
                        st.write(response.text)
                    else:
                        st.write(rag_answer)
                else:
                    model = genai.GenerativeModel('gemini-2.5-flash-preview-09-2025')
                    prompt = f"""
                    Answer the following question. If it's a multiple-choice question, state the correct option and provide a brief reason.

                    Question:\n{q['question']}\n
                    Answer and Reason:
                    """
                    response = model.generate_content(prompt)
                    st.write(response.text)

        if st.button("Answer Selected Question"):
            st.header("Answer")
            if knowledge_base_pdf:
                context = find_relevant_chunks(questions[selected_question_index]['question'], processed_chunks)
                rag_answer = get_rag_answer(questions[selected_question_index]['question'], context)

                # Check if RAG explicitly stated no answer in context
                if "answer is not available in the context" in rag_answer.lower():
                    st.write("Answer not found in knowledge base. Querying Gemini directly...")
                    model = genai.GenerativeModel('gemini-2.5-flash-preview-09-2025')
                    prompt = f"""
                    Answer the following question. If it's a multiple-choice question, state the correct option and provide a brief reason.

                    Question:\n{questions[selected_question_index]['question']}\n
                    Answer and Reason:
                    """
                    response = model.generate_content(prompt)
                    st.write(response.text)
                else:
                    st.write(rag_answer)
            else:
                model = genai.GenerativeModel('gemini-2.5-flash-preview-09-2025')
                prompt = f"""
                Answer the following question. If it's a multiple-choice question, state the correct option and provide a brief reason.

                Question:\n{questions[selected_question_index]['question']}\n
                Answer and Reason:
                """
                response = model.generate_content(prompt)
                st.write(response.text)
    else:
        st.warning("No questions extracted from the uploaded PDF. Please check the PDF format.")
else:
    st.info("Please upload a Questions PDF to begin.")
