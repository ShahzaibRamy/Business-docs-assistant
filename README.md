# Business Docs Assistant

PDF Question Answering app that answers only from your PDF and shows the exact file name and page number for every answer.

## Live Demo
Live Demo: [Yahan apna Streamlit link https://business-docs-assistant-cylcxu4lotrhrxrwptzxrb.streamlit.app/
Note: App is password protected. Contact owner for demo access.

## What it does
- Upload one or more PDFs
- Ask a question in simple language
- Get answer with page level citation
- If answer is not in PDF, it replies "nahi mila" instead of guessing

## Tech Stack
- Python, Streamlit
- Google Gemini for embeddings and chat
- Qdrant Cloud as vector database
- pypdf for PDF reading

## Architecture
PDF -> Text chunks -> Gemini embeddings -> Qdrant Cloud -> Top 4 matching chunks -> Gemini chat -> Answer with citation

## Key Features
- Persistent vector index in Qdrant Cloud, data remains after app restart
- Page level citations with file name and page number
- Hallucination control, replies nahi mila when answer is not found
- Password protected Streamlit app
- Multiple PDF upload support

## How to run locally
1. Clone this repo
2. Install requirements: pip install -r requirements.txt
3. Create file .streamlit/secrets.toml and add QDRANT_URL, QDRANT_API_KEY and APP_PASSWORD
4. Run: streamlit run app.py
5. Enter your Gemini API key in the sidebar

## Test Results
- Question: Junior Computer Operator ki tankhwah kitni hai? Answer: 158,142 Lump-sum, Source: files.pdf Page 1, Result: Correct
- Question: Chuttiyon ke baare mein batao, jo PDF mein nahi hai. Answer: Nahi mila, Result: Correct, no hallucination

## Limitations
- Scanned PDF and image PDF are not supported yet, OCR is needed
- Gemini API key is entered by user in sidebar
- Qdrant free tier limits apply

## What I learned
- How RAG works from chunking to retrieval to answering
- How to use a persistent vector database instead of in memory storage
- How to deploy and protect a Streamlit app
