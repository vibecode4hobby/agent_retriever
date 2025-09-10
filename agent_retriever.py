import os, re, json, math, argparse, textwrap
from collections import Counter
from typing import List, Dict, Tuple

WORD_RE = re.compile(r"[A-Za-z0-9']+")

def tokenize(text: str) -> List[str]:
    return [t.lower() for t in WORD_RE.findall(text)]

def compute_idf(docs_tokens: List[List[str]]) -> Dict[str, float]:
    N = len(docs_tokens)
    df = Counter()
    for toks in docs_tokens:
        df.update(set(toks))
    idf = {}
    for term, d in df.items():
        idf[term] = math.log((1 + N) / (1 + d)) + 1.0
    return idf

def tfidf_vector(tokens: List[str], idf: Dict[str, float]) -> Dict[str, float]:
    tf = Counter(tokens)
    vec = {t: (tf[t] * idf.get(t, 0.0)) for t in tf}
    norm = math.sqrt(sum(v*v for v in vec.values())) or 1.0
    return {t: v / norm for t, v in vec.items()}

def cosine_sim(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
    if len(vec1) > len(vec2):
        vec1, vec2 = vec2, vec1
    return sum(val * vec2.get(key, 0.0) for key, val in vec1.items())

def extract_snippet(text: str, query_terms: List[str], width: int = 120) -> str:
    lower = text.lower()
    indices = []
    for qt in query_terms:
        i = lower.find(qt.lower())
        if i != -1:
            indices.append(i)
    pos = min(indices) if indices else 0
    start = max(0, pos - width//2)
    end = min(len(text), start + width)
    snippet = text[start:end].replace("\n", " ")
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet

class DocRetriever:
    def __init__(self, docs_dir: str):
        self.docs_dir = docs_dir
        self.docs = []      # List[Tuple[str, str]]
        self.tokens = []    # List[List[str]]
        self.idf = {}       # Dict[str, float]
        self.doc_vecs = []  # List[Dict[str, float]]

    def _load_docs(self):
        self.docs.clear()
        for root, _, files in os.walk(self.docs_dir):
            for fn in files:
                if not fn.lower().endswith((".txt", ".md")):
                    continue
                path = os.path.join(root, fn)
                try:
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        txt = f.read()
                    self.docs.append((path, txt))
                except Exception:
                    pass

    def build(self):
        self._load_docs()
        self.tokens = [tokenize(text) for _, text in self.docs]
        self.idf = compute_idf(self.tokens) if self.tokens else {}
        self.doc_vecs = [tfidf_vector(toks, self.idf) for toks in self.tokens]

    def search(self, query: str, topk: int = 3):
        if not self.docs:
            return []
        q_tokens = tokenize(query)
        q_vec = tfidf_vector(q_tokens, self.idf) if self.idf else {}
        scored = []
        for (path, text), dvec in zip(self.docs, self.doc_vecs):
            score = cosine_sim(q_vec, dvec)
            scored.append((score, path, text))
        scored.sort(reverse=True, key=lambda x: x[0])
        results = []
        for score, path, text in scored[:topk]:
            results.append({
                "path": path,
                "score": round(float(score), 6),
                "snippet": extract_snippet(text, q_tokens)
            })
        return results

def main():
    ap = argparse.ArgumentParser(description="Simple agentic doc retriever (TF-IDF + cosine).")
    ap.add_argument("--docs", required=True, help="Path to directory with .txt/.md files")
    ap.add_argument("--query", required=True, help="Natural language query")
    ap.add_argument("--topk", type=int, default=3, help="How many results to show")
    ap.add_argument("--json", action="store_true", help="Return JSON only")
    args = ap.parse_args()

    retr = DocRetriever(args.docs)
    retr.build()
    hits = retr.search(args.query, topk=args.topk)

    if args.json:
        print(json.dumps({"query": args.query, "results": hits}, indent=2))
        return

    if not hits:
        print("No documents found. Make sure your folder has .txt or .md files.")
        return

    print(f"\nQuery: {args.query}\nResults:")
    for i, h in enumerate(hits, 1):
        print(f"\n{i}. {os.path.basename(h['path'])}  (score={h['score']})")
        print(f"   Path: {h['path']}")
        print(f"   Snippet: {h['snippet']}")

    best = hits[0]
    print(f"\nFinal answer: Top match is '{os.path.basename(best['path'])}'.")
    print(f"Open it at: {best['path']}")

if __name__ == '__main__':
    main()
