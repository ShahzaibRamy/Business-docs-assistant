import uuid
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.8-flash"
if "auth" not in st.session_state:
    st.session_state.auth = False

 if not st.session_state.auth:
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if password == st.secrets["APP_PASSWORD"]:
            st.session_state.auth = True
            st.rerun()
        else:
            st.error("Galat password")
    st.stop()
st.title("Business Docs Assistant")

api_key = st.sidebar.text_input("Gemini API Key likho", type="password")
uploaded_files = st.file_uploader("PDF upload karo", type="pdf", accept_multiple_files=True)

def get_qdrant():
    return QdrantClient(
        url=st.secrets["QDRANT_URL"],
        api_key=st.secrets["QDRANT_API_KEY"],
    )

def embed_texts(client, texts, task):
    embeddings = []
    for i in range(0, len(texts), 100):
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i:i + 100],
            config=types.EmbedContentConfig(task_type=task),
        )
        embeddings.extend(e.values for e in result.embeddings)
    return embeddings

def build_index(files, client):
    docs, metas = [], []

    for f in files:
        reader = PdfReader(f)
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for start in range(0, len(text), 800):
                chunk = text[start:start + 1000]
                if not chunk.strip():
                    continue
                docs.append(chunk)
                metas.append({"file": f.name, "page": page_no})

    if not docs:
        return None

    embeddings = embed_texts(client, docs, "RETRIEVAL_DOCUMENT")
    vector_size = len(embeddings[0])

    qdrant = get_qdrant()
    collection_name = f"docs-{uuid.uuid4().hex}"

    qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE,
        ),
    )

    points = []
    for i, (doc, meta, emb) in enumerate(zip(docs, metas, embeddings)):
        points.append(
            models.PointStruct(
                id=i,
                vector=emb,
                payload={"text": doc, "file": meta["file"], "page": meta["page"]},
            )
        )
        if len(points) == 1000:
            qdrant.upsert(collection_name=collection_name, points=points)
            points = []

    if points:
        qdrant.upsert(collection_name=collection_name, points=points)

    return collection_name

if uploaded_files and st.button("Index banao"):
    if not api_key:
        st.warning("Pehle left side mein Gemini API Key likho")
    else:
        old_name = st.session_state.pop("collection_name", None)
        if old_name is not None:
            try:
                get_qdrant().delete_collection(collection_name=old_name)
            except Exception:
                pass
        try:
            with st.spinner("PDF parh raha hai, thora ruk jao..."):
                client = genai.Client(api_key=api_key)
                collection_name = build_index(uploaded_files, client)
            if collection_name is None:
                st.error("PDF se text nahi mila. Shayad scanned PDF hai, OCR chahiye.")
            else:
                st.session_state.collection_name = collection_name
                st.success("Ho gaya! Ab sawal pooch sakte ho")
        except Exception as e:
            st.error(f"Index nahi bana: {e}")

question = st.text_input("Sawal poochho")

if st.button("Ask"):
    if not api_key:
        st.warning("Pehle left side mein Gemini API Key likho")
    elif "collection_name" not in st.session_state:
        st.warning("Pehle PDF upload karke Index banao dabao")
    elif not question.strip():
        st.warning("Sawal likho")
    else:
        try:
            with st.spinner("Soch raha hai..."):
                client = genai.Client(api_key=api_key)
                qdrant = get_qdrant()
                collection_name = st.session_state.collection_name
                q_emb = embed_texts(client, [question], "RETRIEVAL_QUERY")

                results = qdrant.query_points(
                    collection_name=collection_name,
                    query=q_emb[0],
                    limit=4,
                )

                context_parts, sources = [], []
                for point in results.points:
                    payload = point.payload
                    source = f"{payload['file']} - Page {payload['page']}"
                    context_parts.append(f"[{source}]\n{payload['text']}")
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
