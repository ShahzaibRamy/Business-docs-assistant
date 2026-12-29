import streamlit as st
import PyPDF2
import google.generativeai as genai
import io

st.set_page_config(page_title="Business Docs Assistant")
st.title("Business Docs Assistant")
st.write("PDF upload karo aur sawal poocho, jawab source ke sath milega.")

api_key = st.sidebar.text_input("Gemini API Key", type="password")
uploaded_files = st.file_uploader("PDF upload karo", type="pdf", accept_multiple_files=True)

def get_text_from_pdfs(files):
    full_text = ""
    for f in files:
        f.seek(0)
        reader = PyPDF2.PdfReader(io.BytesIO(f.read()))
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            full_text += f"\nFile: {f.name}, Page {i+1}:\n{text}\n"
    return full_text

question = st.text_input("Apna sawal likho")

if st.button("Ask"):
    if not api_key:
        st.warning("Pehle left side mein Gemini API Key likho")
    elif not uploaded_files:
        st.warning("Pehle PDF upload karo")
    elif not question:
        st.warning("Pehle sawal likho")
    else:
        with st.spinner("Soch raha hai..."):
            context = get_text_from_pdfs(uploaded_files)
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-2.5-flash")
            prompt = f"""
            You are a business documents assistant.
            Answer only from the document text below.
            If the answer is not in the document, say: Not found in documents.
            At the end, give source like: Source: file name, Page number.

            Document:
            {context}

            Question: {question}
            """
            response = model.generate_content(prompt)
            st.success(response.text)
