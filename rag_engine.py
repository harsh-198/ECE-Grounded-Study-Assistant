from pathlib import Path
import re
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

class RAGEngine:
    def __init__(self, model_name="all-MiniLM-L6-v2", chunk_size=700, overlap=100, threshold=0.30):
        self.model = SentenceTransformer(model_name)
        self.tokenizer = self.model.tokenizer
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.threshold = threshold
        self.chunks = []
        self.embeddings = None

    @property
    def is_ready(self):
        return self.embeddings is not None and len(self.chunks) > 0

    def _read(self, path):
        path = Path(path)
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        if path.suffix.lower() == ".txt":
            return path.read_text(encoding="utf-8", errors="ignore")
        return ""

    def _chunk(self, text):
        text = re.sub(r"\s+", " ", text).strip()
        result, start = [], 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            if end < len(text):
                boundary = text.rfind(". ", start + self.chunk_size // 2, end)
                if boundary > start:
                    end = boundary + 1
            part = text[start:end].strip()
            if part:
                result.append(part)
            if end >= len(text):
                break
            start = max(start + 1, end - self.overlap)
        return result

    def build_index(self, paths):
        self.chunks = []
        for path in paths:
            for n, part in enumerate(self._chunk(self._read(path)), start=1):
                self.chunks.append({"source": Path(path).name, "chunk_id": n, "text": part})
        if not self.chunks:
            self.embeddings = None
            return 0
        self.embeddings = self.model.encode(
            [x["text"] for x in self.chunks],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return len(self.chunks)

    def token_count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def ask(self, question, top_k=3):
        if not self.is_ready:
            return {"found": False, "passages": [], "answer": "No documents have been indexed.", "tokens": 0}
        q_vec = self.model.encode([question], convert_to_numpy=True, normalize_embeddings=True)[0]
        scores = self.embeddings @ q_vec
        ids = np.argsort(scores)[::-1][:top_k]
        passages = []
        for idx in ids:
            score = float(scores[idx])
            if score >= self.threshold:
                item = dict(self.chunks[int(idx)])
                item["score"] = score
                passages.append(item)
        tokens = self.token_count(question) + sum(self.token_count(p["text"]) for p in passages)
        if not passages:
            return {
                "found": False,
                "passages": [],
                "answer": "This information is not available in the provided ECE documents.",
                "tokens": tokens
            }
        best = passages[0]
        return {
            "found": True,
            "passages": passages,
            "answer": best["text"],
            "tokens": tokens
        }
