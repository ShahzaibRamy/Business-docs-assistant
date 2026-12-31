import streamlit as st
import google.generativeai as genai
from PyPDF2 import PdfReader
import chromadb

st.title("Business Docs Assistant")

api_key = st.sidebar.text_input("Gemini API Key likho", type="password")
uploaded_files = st.file_uploader("PDF upload karo", type="pdf", accept_multiple_files=True)

def embed_texts(texts, key, task):
    genai.configure(api_key=key)
    result = genai.embed_content(model="models/gemini-embedding-001", content=texts, task_type=task)
    return result["embedding"]

def build_index(files, key):
        client = chromadb.Client()
    try:
        client.delete_collection(name="docs")
    except Exception:
        pass
    collection = client.create_collection(name="docs")
    docs = []
    metas = []
    ids = []

    for f in files:
        reader = PdfReader(f)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if not text.strip():
                continue
            start = 0
            while start < len(text):
                chunk = text[start:start+1000]
                docs.append(chunk)
                metas.append({"file": f.name, "page": i+1})
                ids.append(str(len(docs)))
                start += 800

    if docs:
        embeddings = embed_texts(docs, key, "RETRIEVAL_DOCUMENT")
        collection.add(documents=docs, embeddings=embeddings, metadatas=metas, ids=ids)
    return collection

if uploaded_files:
    if st.button("Index banao"):
        if not api_key:
            st.warning("Pehle left side mein Gemini API Key likho")
        else:
            with st.spinner("PDF parh raha hai, thora ruk jao..."):
                st.session_state.collection = build_index(uploaded_files, api_key)
                st.success("Ho gaya! Ab sawal pooch sakte ho")

question = st.text_input("Sawal poochho")

if st.button("Ask"):
    if not api_key:
        st.warning("Pehle left side mein Gemini API Key likho")
    elif "collection" not in st.session_state:
        st.warning("Pehle PDF upload karke Index banao dabao")
    elif not question:
        st.warning("Sawal likho")
    else:
        collection = st.session_state.collection
        q_emb = embed_texts([question], api_key, "RETRIEVAL_QUERY")
        results = collection.query(query_embeddings=q_emb, n_results=4)

        context_parts = []
        sources = []
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            context_parts.append(f"[{meta['file']} - Page {meta['page']}]\n{doc}")
            sources.append(f"{meta['file']} - Page {meta['page']}")

        context = "\n\n".join(context_parts)
        prompt = f"""Neeche diye gaye hisson se hi jawab do. Agar jawab na mile to bolo nahi mila.
Har baat ke baad source bhi likho, maslan (file ka naam, Page number).

Context:
{context}

Sawal: {question}"""

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-3.8-flash")
        with st.spinner("Soch raha hai..."):
            response = model.generate_content(prompt)
            st.write(response.text)

        st.markdown("**Sources:**")
        for s in sources:
            st.write("- " + s)
