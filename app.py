import uuid

import chromadb
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.8-flash"

st.title("Business Docs Assistant")

api_key = st.sidebar.text_input("Gemini API Key likho", type="password")
uploaded_files = st.file_uploader("PDF upload karo", type="pdf", accept_multiple_files=True)


def embed_texts(client, texts, task):
    embeddings = []
    # Ek request mein zyada se zyada 100 texts
    for i in range(0, len(texts), 100):
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i:i + 100],
            config=types.EmbedContentConfig(task_type=task),
        )
        embeddings.extend(e.values for e in result.embeddings)
    return embeddings


def build_index(files, client):
    docs, metas, ids = [], [], []

    for f in files:
        reader = PdfReader(f)
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            # 1000 characters ka chunk, 200 ka overlap
            for start in range(0, len(text), 800):
                chunk = text[start:start + 1000]
                if not chunk.strip():
                    continue
                docs.append(chunk)
                metas.append({"file": f.name, "page": page_no})
                ids.append(str(len(ids)))

    if not docs:
        return None

    embeddings = embed_texts(client, docs, "RETRIEVAL_DOCUMENT")

    db = chromadb.EphemeralClient()
    # Har index ka alag naam, taake users ka data mix na ho
    collection = db.create_collection(name=f"docs-{uuid.uuid4().hex}")
    for i in range(0, len(docs), 1000):
        collection.add(
            documents=docs[i:i + 1000],
            embeddings=embeddings[i:i + 1000],
            metadatas=metas[i:i + 1000],
            ids=ids[i:i + 1000],
        )
    return collection


if uploaded_files and st.button("Index banao"):
    if not api_key:
        st.warning("Pehle left side mein Gemini API Key likho")
    else:
        old = st.session_state.pop("collection", None)
        if old is not None:
            chromadb.EphemeralClient().delete_collection(name=old.name)
        try:
            with st.spinner("PDF parh raha hai, thora ruk jao..."):
                client = genai.Client(api_key=api_key)
                collection = build_index(uploaded_files, client)
            if collection is None:
                st.error("PDF se text nahi mila. Shayad scanned PDF hai, OCR chahiye.")
            else:
                st.session_state.collection = collection
                st.success("Ho gaya! Ab sawal pooch sakte ho")
        except Exception as e:
            st.error(f"Index nahi bana: {e}")

question = st.text_input("Sawal poochho")

if st.button("Ask"):
    if not api_key:
        st.warning("Pehle left side mein Gemini API Key likho")
    elif "collection" not in st.session_state:
        st.warning("Pehle PDF upload karke Index banao dabao")
    elif not question.strip():
        st.warning("Sawal likho")
    else:
        try:
            with st.spinner("Soch raha hai..."):
                client = genai.Client(api_key=api_key)
                collection = st.session_state.collection
                q_emb = embed_texts(client, [question], "RETRIEVAL_QUERY")
                results = collection.query(
                    query_embeddings=q_emb,
                    n_results=min(4, collection.count()),
                )

                context_parts, sources = [], []
                for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
                    source = f"{meta['file']} - Page {meta['page']}"
                    context_parts.append(f"[{source}]\n{doc}")
                    if source not in sources:
                        sources.append(source)

                context = "\n\n".join(context_parts)
                prompt = f"""Neeche diye gaye hisson se hi jawab do. Agar jawab na mile to bolo nahi mila.
Har baat ke baad source bhi likho, maslan (file ka naam, Page number).

Context:
{context}

Sawal: {question}"""

                response = client.models.generate_content(model=CHAT_MODEL, contents=prompt)

            st.write(response.text)
            st.markdown("**Sources:**")
            for s in sources:
                st.write("- " + s)
        except Exception as e:
            st.error(f"Jawab nahi mila: {e}")
