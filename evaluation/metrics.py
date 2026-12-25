"""WER/CER, ROUGE and retrieval metrics. Every number is computed from the inputs."""
import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence

from src.utils.arabic import normalize_arabic


def _align(ref: Sequence, hyp: Sequence):
    """Levenshtein alignment -> (hits, substitutions, deletions, insertions)."""
    # each cell: (cost, hits, subs, dels, ins)
    prev = [(j, 0, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, r in enumerate(ref, 1):
        cur = [(i, 0, 0, i, 0)]
        for j, h in enumerate(hyp, 1):
            c, H, S, D, I = prev[j - 1]
            diag = (c, H + 1, S, D, I) if r == h else (c + 1, H, S + 1, D, I)
            c, H, S, D, I = prev[j]
            up = (c + 1, H, S, D + 1, I)
            c, H, S, D, I = cur[j - 1]
            left = (c + 1, H, S, D, I + 1)
            cur.append(min(diag, up, left, key=lambda x: x[0]))
        prev = cur
    return prev[-1][1:]


@dataclass
class WERMetrics:
    wer: float
    cer: float
    mer: float
    hits: int
    substitutions: int
    deletions: int
    insertions: int
    num_samples: int

    @property
    def accuracy(self) -> float:
        return max(0.0, 1.0 - self.wer)

    def grade(self) -> str:
        for limit, name in ((0.05, "Excellent"), (0.10, "Very good"), (0.20, "Good")):
            if self.wer <= limit:
                return name
        return "Needs improvement"

    def to_dict(self) -> Dict:
        return {"WER": round(self.wer, 4), "CER": round(self.cer, 4), "MER": round(self.mer, 4),
                "Accuracy": round(self.accuracy, 4), "Grade": self.grade(),
                "Samples": self.num_samples}


def compute_wer(references: List[str], hypotheses: List[str]) -> WERMetrics:
    if len(references) != len(hypotheses) or not references:
        raise ValueError("references and hypotheses must be non-empty and the same length")
    H = S = D = I = 0
    char_errors = char_total = 0
    for ref, hyp in zip(references, hypotheses):
        r, h = normalize_arabic(ref), normalize_arabic(hyp)
        a = _align(r.split(), h.split())
        H, S, D, I = H + a[0], S + a[1], D + a[2], I + a[3]
        c = _align(r, h)
        char_errors += sum(c[1:])
        char_total += len(r)
    errors = S + D + I
    return WERMetrics(errors / max(H + S + D, 1), char_errors / max(char_total, 1),
                      errors / max(H + errors, 1), H, S, D, I, len(references))


@dataclass
class ROUGEMetrics:
    rouge1_p: float
    rouge1_r: float
    rouge1_f: float
    rouge2_p: float
    rouge2_r: float
    rouge2_f: float
    rougeL_p: float
    rougeL_r: float
    rougeL_f: float
    num_samples: int

    def grade(self) -> str:
        for limit, name in ((0.45, "Excellent"), (0.35, "Good"), (0.25, "Fair")):
            if self.rouge1_f >= limit:
                return name
        return "Needs improvement"

    def to_dict(self) -> Dict:
        return {"ROUGE-1 F1": round(self.rouge1_f, 4), "ROUGE-2 F1": round(self.rouge2_f, 4),
                "ROUGE-L F1": round(self.rougeL_f, 4), "Grade": self.grade(),
                "Samples": self.num_samples}


def _prf(overlap: int, n_hyp: int, n_ref: int):
    p = overlap / n_hyp if n_hyp else 0.0
    r = overlap / n_ref if n_ref else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _lcs(a, b) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def compute_rouge(references: List[str], hypotheses: List[str]) -> ROUGEMetrics:
    if len(references) != len(hypotheses) or not references:
        raise ValueError("references and hypotheses must be non-empty and the same length")
    total = [0.0] * 9
    for ref, hyp in zip(references, hypotheses):
        r, h = normalize_arabic(ref).split(), normalize_arabic(hyp).split()
        row = []
        for n in (1, 2):
            rg = Counter(zip(*[r[i:] for i in range(n)]))
            hg = Counter(zip(*[h[i:] for i in range(n)]))
            row += _prf(sum((rg & hg).values()), sum(hg.values()), sum(rg.values()))
        row += _prf(_lcs(r, h), len(h), len(r))
        total = [t + v for t, v in zip(total, row)]
    n = len(references)
    return ROUGEMetrics(*[t / n for t in total], num_samples=n)


@dataclass
class SearchMetrics:
    precision_at_k: Dict[int, float]
    recall_at_k: Dict[int, float]
    ndcg_at_k: Dict[int, float]
    hit_rate_at_k: Dict[int, float]
    mrr: float
    num_queries: int

    def grade(self) -> str:
        for limit, name in ((0.8, "Excellent"), (0.65, "Good"), (0.5, "Fair")):
            if self.mrr >= limit:
                return name
        return "Needs improvement"

    def to_dict(self) -> Dict:
        d = {}
        for label, values in (("P", self.precision_at_k), ("R", self.recall_at_k),
                              ("NDCG", self.ndcg_at_k), ("Hit", self.hit_rate_at_k)):
            d.update({f"{label}@{k}": round(v, 4) for k, v in values.items()})
        d.update({"MRR": round(self.mrr, 4), "Queries": self.num_queries})
        return d


def compute_search_metrics(retrieved, relevant, k_values=(1, 3, 5)) -> SearchMetrics:
    if len(retrieved) != len(relevant) or not retrieved:
        raise ValueError("retrieved and relevant must be non-empty and the same length")
    ks = list(k_values)
    P, R, N, Hit = ({k: 0.0 for k in ks} for _ in range(4))
    mrr = 0.0
    for ranked, rel in zip(retrieved, relevant):
        rel = set(rel)
        gains = [1 if d in rel else 0 for d in ranked]
        mrr += next((1 / i for i, g in enumerate(gains, 1) if g), 0.0)
        for k in ks:
            found = sum(gains[:k])
            P[k] += found / k
            R[k] += found / len(rel) if rel else 0.0
            Hit[k] += 1.0 if found else 0.0
            dcg = sum(g / math.log2(i + 1) for i, g in enumerate(gains[:k], 1))
            ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(rel)) + 1))
            N[k] += dcg / ideal if ideal else 0.0
    n = len(retrieved)
    avg = lambda d: {k: v / n for k, v in d.items()}
    return SearchMetrics(avg(P), avg(R), avg(N), avg(Hit), mrr / n, n)
