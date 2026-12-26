"""Lexical (BM25/TF-IDF) and dense (multilingual MiniLM) retrieval over Arabic documents.

BM25 is implemented here from scratch (no dependency) so the ranking maths is
visible in the code. Dense vectors come from a small open multilingual model
through fastembed (ONNX, CPU only, no API key, no GPU).
"""
import math, os, json
import numpy as np
from .text import tokens

# Absolute path to <project>/data, so the embeddings cache works from any working directory.
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

class BM25:
    """Okapi BM25 over an inverted index (dictionary -> postings).

    Same scoring maths as before, but the postings structure is the one from
    Lecture 4: for every term we store the documents that contain it and the
    term frequency inside each. Scoring touches only the postings of the query
    terms instead of every document.
    """
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [tokens(d) for d in docs]
        self.k1, self.b = k1, b
        self.N = len(self.docs)
        self.dl = [len(d) for d in self.docs]
        self.avgdl = sum(self.dl) / max(1, self.N)
        self.postings = {}                      # term -> [(doc_id, tf), ...]
        for i, d in enumerate(self.docs):
            counts = {}
            for t in d:
                counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                self.postings.setdefault(t, []).append((i, c))
        self.idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}

    def scores(self, query):
        out = np.zeros(self.N)
        for t in tokens(query):
            plist = self.postings.get(t)
            if not plist:
                continue
            idf = self.idf[t]
            for i, f in plist:
                out[i] += idf * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        return out

class TFIDFCosine:
    """The course's ranked-retrieval model (Lecture 5): tf-idf weights in the
    vector space model, scored by cosine similarity.

        w(t,d) = (1 + log10 tf(t,d)) * log10(N / df(t))
        score(q,d) = cos(q, d) = (q . d) / (|q| |d|)

    Documents are L2-normalised once, so the score is a plain dot product.
    """
    def __init__(self, docs):
        self.docs = [tokens(d) for d in docs]
        self.N = len(self.docs)
        df = {}
        for d in self.docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log10(self.N / n) if n else 0.0 for t, n in df.items()}
        self.vecs = []
        for d in self.docs:
            counts = {}
            for t in d:
                counts[t] = counts.get(t, 0) + 1
            v = {t: (1 + math.log10(c)) * self.idf.get(t, 0.0) for t, c in counts.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self.vecs.append({t: x / norm for t, x in v.items()})

    def scores(self, query):
        counts = {}
        for t in tokens(query):
            counts[t] = counts.get(t, 0) + 1
        qv = {t: (1 + math.log10(c)) * self.idf.get(t, 0.0) for t, c in counts.items()}
        qn = math.sqrt(sum(x * x for x in qv.values())) or 1.0
        out = np.zeros(self.N)
        for i, v in enumerate(self.vecs):
            s = 0.0
            for t, w in qv.items():
                dw = v.get(t)
                if dw:
                    s += w * dw
            out[i] = s / qn
        return out

def minmax(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def _prefixed(model_name, kind):
    """E5 models need 'query:'/'passage:' prefixes; MiniLM/BGE do not."""
    return (lambda t: f"{kind}: {t}") if "e5" in model_name.lower() else (lambda t: t)

class DenseIndex:
    """Multilingual sentence embeddings via fastembed (ONNX, CPU).

    Document vectors are cached to data/emb_<model>.npy. Dense retrieval is
    optional: if fastembed or the model is unavailable at query time (for
    example the cache exists on a machine without fastembed installed),
    scores() returns zeros and warns once, so the hybrid degrades to
    BM25-only instead of crashing the recommendation pipeline.
    """
    def __init__(self, docs, model_name=DEFAULT_MODEL, cache_dir=DATA_DIR):
        self.model_name = model_name
        self.N = len(docs)
        self.model = None
        self.available = True
        self._warned = False
        safe = model_name.replace("/", "_")
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, f"emb_{safe}.npy")
        if os.path.exists(cache):
            self.M = np.load(cache)
            if self.M.shape[0] != self.N:
                self._unavailable(f"embedding cache has {self.M.shape[0]} rows for {self.N} docs")
        else:
            try:
                model = self._load_model()
                pre = _prefixed(model_name, "passage")
                vecs = list(model.embed([pre(d) for d in docs]))
                self.M = np.vstack(vecs)
                self.M = self.M / np.linalg.norm(self.M, axis=1, keepdims=True)
                np.save(cache, self.M)
            except Exception as e:
                self.M = np.zeros((self.N, 0))
                self._unavailable(str(e))

    def _unavailable(self, reason):
        self.available = False
        if not self._warned:
            print(f"[warn] dense retrieval unavailable ({reason}); falling back to BM25-only")
            self._warned = True

    def _load_model(self):
        if self.model is None:
            from fastembed import TextEmbedding
            self.model = TextEmbedding(model_name=self.model_name)
        return self.model

    def _embed_query(self, q):
        model = self._load_model()
        pre = _prefixed(self.model_name, "query")
        v = np.vstack(list(model.embed([pre(q)])))[0]
        return v / np.linalg.norm(v)

    def scores(self, query):
        if not self.available:
            return np.zeros(self.N)
        try:
            return self.M @ self._embed_query(query)
        except Exception as e:
            self._unavailable(str(e))
            return np.zeros(self.N)

class Hybrid:
    """alpha * BM25 + (1 - alpha) * dense, each min-max normalised over all documents."""
    def __init__(self, docs, model_name=DEFAULT_MODEL, cache_dir=DATA_DIR):
        self.bm25 = BM25(docs)
        self.dense = None
        try:
            self.dense = DenseIndex(docs, model_name, cache_dir)
        except Exception as e:                      # dense stays optional
            print("[warn] dense index unavailable:", e)

    def parts(self, query):
        lex = minmax(self.bm25.scores(query))
        den = minmax(self.dense.scores(query)) if self.dense is not None else np.zeros_like(lex)
        return lex, den

    def scores(self, query, alpha=0.5):
        lex, den = self.parts(query)
        return alpha * lex + (1 - alpha) * den