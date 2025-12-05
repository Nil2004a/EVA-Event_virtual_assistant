import os
import time
import asyncio
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pypdf import PdfReader
from mistralai import Mistral

API_KEY = "BVGVTTw5Yze319voqIWwYlJHn4oQV2Lj"
EMBED_MODEL = "mistral-embed"
CHAT_MODEL = "mistral-small"

DATA_DIR = Path("data")
INDEX_PATH = Path("vector_index.npz")
META_PATH = Path("vector_meta.json")

MAX_CHARS_PER_CHUNK = 1200
CHUNK_OVERLAP = 200
TOP_K = 5

BATCH_SIZE = 32
BATCH_SLEEP = 0.3

MAX_CHUNKS = 100

client = Mistral(api_key=API_KEY)

def load_pdfs_from_dir(directory: Path) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    if not directory.exists():
        return docs

    for path in directory.glob("*.pdf"):
        reader = PdfReader(str(path))
        pages_text: List[str] = []
        for page in reader.pages:
            text = page.extract_text() or ""
            text = text.strip()
            if not text:
                continue
            pages_text.append(text)

        if not pages_text:
            continue

        docs.append({"path": str(path), "text": "\n\n".join(pages_text)})
    return docs


def split_into_chunks(text: str) -> List[str]:
    chunks: List[str] = []
    start = 0
    length = len(text)
    max_len = MAX_CHARS_PER_CHUNK
    overlap = CHUNK_OVERLAP

    while start < length:
        end = min(start + max_len, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == length:
            break
        start = end - overlap

    return chunks

def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed texts in small batches using Mistral embeddings API."""
    vectors: List[np.ndarray] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        if not batch:
            continue

        resp = client.embeddings.create(
            model=EMBED_MODEL,
            inputs=batch,
        )

        for item in resp.data:
            vectors.append(np.array(item.embedding, dtype="float32"))

        time.sleep(BATCH_SLEEP)

    if not vectors:
        return np.zeros((0, 1024), dtype="float32")
    return np.vstack(vectors)


def build_vector_index() -> Dict[str, Any]:
    if INDEX_PATH.exists() and META_PATH.exists():
        data = np.load(INDEX_PATH)
        embeddings = data["embeddings"]
        with META_PATH.open("r", encoding="utf-8") as f:
            meta_obj = json.load(f)
        return {
            "embeddings": embeddings,
            "chunks": meta_obj["chunks"],
            "meta": meta_obj["meta"],
        }

    docs = load_pdfs_from_dir(DATA_DIR)
    all_chunks: List[str] = []
    metadata: List[Dict[str, Any]] = []

    for doc in docs:
        doc_chunks = split_into_chunks(doc["text"])
        for idx, chunk in enumerate(doc_chunks):
            all_chunks.append(chunk)
            metadata.append({"source": doc["path"], "chunk_id": idx})

    all_chunks = all_chunks[:MAX_CHUNKS]
    metadata = metadata[:MAX_CHUNKS]

    if not all_chunks:
        return {"embeddings": np.zeros((0, 1024), dtype="float32"), "chunks": [], "meta": []}

    embeddings = embed_texts(all_chunks)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    embeddings = embeddings / norms

    np.savez(INDEX_PATH, embeddings=embeddings)
    with META_PATH.open("w", encoding="utf-8") as f:
        json.dump({"chunks": all_chunks, "meta": metadata}, f)

    return {"embeddings": embeddings, "chunks": all_chunks, "meta": metadata}


VECTOR_INDEX = build_vector_index()


def retrieve_similar_chunks(query: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
    if VECTOR_INDEX["embeddings"].shape[0] == 0:
        return []

    q_vec = embed_texts([query])[0]
    q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-10)

    docs_matrix = VECTOR_INDEX["embeddings"]
    scores = docs_matrix @ q_vec

    top_k = min(top_k, scores.shape[0])
    idxs = np.argpartition(-scores, top_k - 1)[:top_k]
    ranked = sorted(idxs, key=lambda i: float(scores[i]), reverse=True)

    results: List[Dict[str, Any]] = []
    for i in ranked:
        results.append(
            {
                "score": float(scores[i]),
                "text": VECTOR_INDEX["chunks"][i],
                "meta": VECTOR_INDEX["meta"][i],
            }
        )
    return results

def build_rag_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
    context_blocks = []
    for ctx in contexts:
        src = ctx["meta"]["source"]
        score = ctx["score"]
        context_blocks.append(f"[source: {src}, score: {score:.3f}]\n{ctx['text']}\n")

    context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "No context found."
    instructions = (
        "You are an assistant that answers questions about event PDFs.\n"
        "Focus on extracting and summarizing specific details like event dates, "
        "speakers, session titles, and venues.\n"
        "Only use the information in the provided context. If the answer is not present "
        "there, say you cannot find it.\n"
    )
    return f"{instructions}\n\nContext:\n{context_text}\n\nQuestion: {question}\nAnswer:"


def generate_rag_answer(question: str) -> str:
    contexts = retrieve_similar_chunks(question)
    prompt = build_rag_prompt(question, contexts)

    resp = client.chat.complete(
        model=CHAT_MODEL,
        messages=[
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=512,
        top_p=0.9,
    )

    return resp.choices[0].message.content or ""

app = FastAPI(title="EVA: Event virtual assistant")

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <title>EVA: Event virtual assistant</title>
    <style>
        body {
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            margin: 0;
            padding: 0;
            background: #0f172a;
            color: #e5e7eb;
            display: flex;
            flex-direction: column;
            height: 100vh;
        }
        header {
            padding: 12px 20px;
            background: #020617;
            border-bottom: 1px solid #1f2937;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        header h1 {
            font-size: 1.1rem;
            margin: 0;
        }
        #status {
            font-size: 0.8rem;
            color: #6b7280;
        }
        #chat {
            flex: 1;
            padding: 16px;
            overflow-y: auto;
        }
        .msg {
            max-width: 70%;
            padding: 10px 12px;
            border-radius: 10px;
            margin-bottom: 10px;
            white-space: pre-wrap;
        }
        .user {
            background: #1d4ed8;
            margin-left: auto;
        }
        .bot {
            background: #111827;
            border: 1px solid #1f2937;
            margin-right: auto;
        }
        #input-bar {
            padding: 10px;
            background: #020617;
            border-top: 1px solid #1f2937;
            display: flex;
            gap: 8px;
        }
        #messageInput {
            flex: 1;
            padding: 8px 10px;
            border-radius: 8px;
            border: 1px solid #374151;
            background: #020617;
            color: #e5e7eb;
        }
        #sendButton {
            padding: 8px 16px;
            border-radius: 8px;
            border: none;
            background: #22c55e;
            color: #022c22;
            cursor: pointer;
            font-weight: 600;
        }
        #sendButton:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
    </style>
</head>
<body>
    <header>
        <h1>EVA: Event virtual assistant</h1>
        <div id="status">Connecting...</div>
    </header>

    <div id="chat"></div>

    <div id="input-bar">
        <input id="messageInput" type="text" placeholder="Ask about dates, speakers, venues..." />
        <button id="sendButton">Send</button>
    </div>

    <script>
        const chatEl = document.getElementById("chat");
        const inputEl = document.getElementById("messageInput");
        const sendBtn = document.getElementById("sendButton");
        const statusEl = document.getElementById("status");

        let wsUrl = ((location.protocol === "https:") ? "wss://" : "ws://") +
                    location.host + "/ws";

        let ws = new WebSocket(wsUrl);

        ws.onopen = () => {
            statusEl.textContent = "Connected";
        };

        ws.onclose = () => {
            statusEl.textContent = "Disconnected";
        };

        ws.onerror = () => {
            statusEl.textContent = "Error";
        };

        ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            if (data.type === "bot_message") {
                appendMessage(data.text, "bot");
            } else if (data.type === "error") {
                appendMessage("Error: " + data.detail, "bot");
            }
            sendBtn.disabled = false;
        };

        function appendMessage(text, role) {
            const bubble = document.createElement("div");
            bubble.className = "msg " + role;
            bubble.textContent = text;
            chatEl.appendChild(bubble);
            chatEl.scrollTop = chatEl.scrollHeight;
        }

        function sendMessage() {
            const text = inputEl.value.trim();
            if (!text || ws.readyState !== WebSocket.OPEN) return;
            appendMessage(text, "user");
            sendBtn.disabled = true;
            ws.send(JSON.stringify({ type: "user_message", text }));
            inputEl.value = "";
        }

        sendBtn.addEventListener("click", sendMessage);
        inputEl.addEventListener("keydown", (e) => {
            if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(content=HTML_PAGE)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                payload = json.loads(raw)
                if payload.get("type") != "user_message":
                    continue
                question = str(payload.get("text", "")).strip()
                if not question:
                    continue
            except Exception:
                await websocket.send_text(
                    json.dumps({"type": "error", "detail": "Invalid payload"})
                )
                continue

            loop = asyncio.get_running_loop()
            answer = await loop.run_in_executor(None, generate_rag_answer, question)

            resp = {"type": "bot_message", "text": answer}
            await websocket.send_text(json.dumps(resp))
    except WebSocketDisconnect:
        return
    except Exception as exc:
        await websocket.send_text(
            json.dumps({"type": "error", "detail": f"Server error: {exc}"})
        )
        await websocket.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
