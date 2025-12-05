write a readme on how to use it

EVA is used like a small web app: put PDFs in a folder, run app.py, and chat with them from your browser.

Prerequisites

- Python 3.10+ and Git installed.
- Mistral API key with access to mistral-embed and a small chat model (for example mistral-small).

Setup

1. Clone or copy the project folder to your machine. [6]
2. Create and activate a virtual environment in the project directory:
   bash
   python3 -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   
3. Install dependencies:
   bash
   pip install fastapi uvicorn mistralai pypdf numpy

Preparing documents

1. Create a data/ folder in the project root if it doesn’t exist.
2. Copy your event PDF(s) into data/ (for example, event_brochure.pdf).  
3. On first run, EVA will read these PDFs, extract text, create up to 100 chunks, and build embeddings; this may take a short time depending on size.

Running EVA
1. From the project directory (with venv active), start the app:
   bash
   python3 app.py
2. Uvicorn will start FastAPI on port 8000 by default; open:
   
   http://localhost:8000
   
   in your browser.

Using the chat interface

- Type questions about the event in the input box, such as:
  - “When does the keynote session start?”  
  - “Who are the speakers on cybersecurity?”  
- EVA embeds your question, finds the most relevant chunks from the indexed PDFs, and uses the Mistral chat model to generate a grounded answer shown in the chat.

Notes and tips

- Embeddings and metadata are cached in vector_index.npz and vector_meta.json; delete these files if you change the PDFs and want EVA to re‑index.
- To limit API usage, MAX_CHUNKS in app.py caps how many chunks are embedded; you can increase it for more coverage or reduce it for stricter free‑tier usage.
