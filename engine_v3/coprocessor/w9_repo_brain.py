"""W9 — Hybrid Repo Brain (CCD1, 0% VRAM) + 4-Branch Verified Search + Optional Git Ref Hook."""

from __future__ import annotations

import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from engine_v3.coprocessor.w6_sandbox_pool import SandboxPool

try:
    import blake3 as _blake3  # type: ignore
except ImportError:
    _blake3 = None

_BRAIN_CORES: set[int] = {10, 11, 12, 13, 26, 27, 28, 29}
_DIFF_BLOCK_RE = re.compile(r"```(?:diff|patch)?\s*\n(.*?)```", re.DOTALL)


def _hash_bytes(b: bytes) -> str:
    if _blake3 is not None:
        return _blake3.blake3(b).hexdigest()
    import hashlib
    return hashlib.sha256(b).hexdigest()


@dataclass
class RepoChunk:
    rel_path: str
    text: str
    symbols: list[str]
    imports: list[str]
    blake3_hex: str


@dataclass
class SearchHit:
    rel_path: str
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    pagerank: float
    rerank_score: float
    symbols: list[str] = field(default_factory=list)


class HybridRepoBrain:
    """BLAKE3 Merkle-synced AST+PageRank + Tantivy BM25 + FastEmbed CPU + FlashRank CPU (0% VRAM)."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        extensions: tuple[str, ...] = (".py",),
        max_files: int = 200,
        embed_model: str = "BAAI/bge-small-en-v1.5",
        rerank_model: str = "ms-marco-TinyBERT-L-2-v2",
        enable_neural: bool = True,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.extensions = extensions
        self.max_files = int(max_files)
        self.enable_neural = bool(enable_neural)
        self._file_hashes: dict[str, str] = {}
        self._chunks: dict[str, RepoChunk] = {}
        self._embeddings: dict[str, np.ndarray] = {}
        self._pagerank: dict[str, float] = {}
        self._tantivy_index = None
        self._embedder = None
        self._reranker = None
        self._ts_parser = None
        self._init_cpu_models(embed_model, rerank_model)

    def _init_cpu_models(self, embed_model: str, rerank_model: str) -> None:
        if hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, _BRAIN_CORES)
            except OSError:
                pass
        try:
            import tree_sitter_python as tspython
            from tree_sitter import Language, Parser
            self._ts_parser = Parser(Language(tspython.language()))
        except Exception:
            self._ts_parser = None

        if self.enable_neural:
            prev_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            try:
                from fastembed import TextEmbedding
                self._embedder = TextEmbedding(model_name=embed_model, providers=["CPUExecutionProvider"], threads=4)
                from flashrank import Ranker
                self._reranker = Ranker(model_name=rerank_model)
            finally:
                if prev_cuda is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda

    def _extract_py_ast(self, raw: bytes) -> tuple[list[str], list[str]]:
        if self._ts_parser is None:
            return [], []
        tree = self._ts_parser.parse(raw)
        symbols: list[str] = []
        imports: list[str] = []

        def _walk(node) -> None:
            t = node.type
            if t in ("function_definition", "class_definition"):
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    symbols.append(raw[name_node.start_byte : name_node.end_byte].decode("utf-8", errors="ignore"))
            elif t == "import_from_statement":
                mod = node.child_by_field_name("module_name")
                if mod is not None:
                    imports.append(raw[mod.start_byte : mod.end_byte].decode("utf-8", errors="ignore"))
            elif t == "import_statement":
                for ch in node.named_children:
                    if ch.type == "dotted_name":
                        imports.append(raw[ch.start_byte : ch.end_byte].decode("utf-8", errors="ignore"))
            for ch in node.children:
                _walk(ch)

        _walk(tree.root_node)
        return symbols[:64], imports[:64]

    def _compute_pagerank(self) -> None:
        files = sorted(self._chunks.keys())
        n = len(files)
        if n == 0:
            self._pagerank = {}
            return
        idx = {f: i for i, f in enumerate(files)}
        stem_map: dict[str, str] = {}
        for f in files:
            mod = f[:-3].replace("/", ".") if f.endswith(".py") else f
            stem_map[mod] = f
            stem_map[Path(f).stem] = f
        out_edges: list[list[int]] = [[] for _ in range(n)]
        for i, f in enumerate(files):
            for imp in self._chunks[f].imports:
                target = stem_map.get(imp) or stem_map.get(imp.split(".")[-1])
                if target is not None and target != f:
                    out_edges[i].append(idx[target])
        pr = np.full(n, 1.0 / n, dtype=np.float64)
        d = 0.85
        for _ in range(20):
            nxt = np.full(n, (1.0 - d) / n, dtype=np.float64)
            for i in range(n):
                if out_edges[i]:
                    share = d * pr[i] / len(out_edges[i])
                    for j in out_edges[i]:
                        nxt[j] += share
                else:
                    nxt += d * pr[i] / n
            pr = nxt
        self._pagerank = {files[i]: float(pr[i]) for i in range(n)}

    def _rebuild_tantivy(self) -> None:
        import tantivy
        sb = tantivy.SchemaBuilder()
        sb.add_text_field("path", stored=True)
        sb.add_text_field("symbols", stored=False)
        sb.add_text_field("body", stored=False)
        schema = sb.build()
        idx = tantivy.Index(schema)
        writer = idx.writer(heap_size=15_000_000)
        for ch in self._chunks.values():
            writer.add_document(
                tantivy.Document(path=ch.rel_path, symbols=" ".join(ch.symbols), body=ch.text[:16384])
            )
        writer.commit()
        idx.reload()
        self._tantivy_index = idx

    def sync(self) -> dict[str, int | float]:
        """BLAKE3 Merkle incremental sync; only re-parses and re-embeds changed files."""
        t0 = time.perf_counter_ns()
        seen: set[str] = set()
        updated = 0
        new_docs: list[str] = []
        new_keys: list[str] = []
        candidates: list[Path] = []
        for p in sorted(self.repo_root.rglob("*")):
            if not p.is_file() or p.suffix not in self.extensions:
                continue
            rel = str(p.relative_to(self.repo_root))
            if any(part.startswith(".") or part in ("__pycache__", "build", "node_modules", ".venv") for part in p.parts):
                continue
            candidates.append(p)
            if len(candidates) >= self.max_files:
                break

        for p in candidates:
            rel = str(p.relative_to(self.repo_root))
            seen.add(rel)
            raw = p.read_bytes()
            h = _hash_bytes(raw)
            if self._file_hashes.get(rel) == h:
                continue
            txt = raw.decode("utf-8", errors="replace")
            syms, imps = self._extract_py_ast(raw) if p.suffix == ".py" else ([], [])
            self._file_hashes[rel] = h
            self._chunks[rel] = RepoChunk(rel_path=rel, text=txt, symbols=syms, imports=imps, blake3_hex=h)
            new_keys.append(rel)
            new_docs.append(f"{rel}\n{' '.join(syms)}\n{txt[:2000]}")
            updated += 1

        removed = [k for k in list(self._chunks.keys()) if k not in seen]
        for k in removed:
            self._chunks.pop(k, None)
            self._file_hashes.pop(k, None)
            self._embeddings.pop(k, None)

        if updated > 0 or removed or self._tantivy_index is None:
            if new_docs and self._embedder is not None:
                vecs = list(self._embedder.embed(new_docs))
                for k, v in zip(new_keys, vecs):
                    arr = np.asarray(v, dtype=np.float32)
                    nrm = float(np.linalg.norm(arr))
                    self._embeddings[k] = arr / (nrm if nrm > 1e-12 else 1.0)
            self._compute_pagerank()
            self._rebuild_tantivy()
        ms = (time.perf_counter_ns() - t0) / 1e6
        return {"files": len(self._chunks), "updated": updated, "removed": len(removed), "sync_ms": round(ms, 2)}

    def query(self, q: str, *, top_k: int = 5, use_rerank: bool = True) -> tuple[list[SearchHit], float]:
        t0 = time.perf_counter_ns()
        if self._tantivy_index is None:
            self.sync()
        k_cand = max(top_k * 3, 12)
        bm25_ranks: dict[str, int] = {}
        assert self._tantivy_index is not None
        safe_q = re.sub(r"[^A-Za-z0-9_]+", " ", q).strip()
        if safe_q:
            searcher = self._tantivy_index.searcher()
            parsed = self._tantivy_index.parse_query(safe_q, ["path", "symbols", "body"])
            res = searcher.search(parsed, k_cand)
            for rank, (_score, addr) in enumerate(res.hits, start=1):
                doc = searcher.doc(addr)
                bm25_ranks[doc["path"][0]] = rank

        dense_ranks: dict[str, int] = {}
        if self._embedder is not None and self._embeddings:
            qv = np.asarray(next(iter(self._embedder.embed([q]))), dtype=np.float32)
            qn = float(np.linalg.norm(qv))
            qv = qv / (qn if qn > 1e-12 else 1.0)
            scored = sorted(
                ((float(np.dot(qv, v)), p) for p, v in self._embeddings.items()),
                reverse=True,
            )[:k_cand]
            for rank, (_s, p) in enumerate(scored, start=1):
                dense_ranks[p] = rank

        all_paths = set(bm25_ranks.keys()) | set(dense_ranks.keys())
        rrf_k = 60.0
        fused: list[tuple[float, str]] = []
        for p in all_paths:
            sc = 0.0
            if p in bm25_ranks:
                sc += 1.0 / (rrf_k + bm25_ranks[p])
            if p in dense_ranks:
                sc += 1.0 / (rrf_k + dense_ranks[p])
            sc += 0.15 * self._pagerank.get(p, 0.0)
            fused.append((sc, p))
        fused.sort(reverse=True)
        top_cands = fused[:k_cand]

        rerank_map: dict[str, float] = {}
        if use_rerank and self._reranker is not None and top_cands:
            from flashrank import RerankRequest
            passages = [
                {"id": i, "text": f"{p}\n{' '.join(self._chunks[p].symbols)}\n{self._chunks[p].text[:900]}", "meta": p}
                for i, (_sc, p) in enumerate(top_cands)
            ]
            rr = self._reranker.rerank(RerankRequest(query=q, passages=passages))
            for item in rr:
                rerank_map[str(item["meta"])] = float(item["score"])
            top_cands.sort(key=lambda x: (rerank_map.get(x[1], -1e9), x[0]), reverse=True)

        hits = [
            SearchHit(
                rel_path=p,
                score=round(sc, 6),
                bm25_rank=bm25_ranks.get(p),
                dense_rank=dense_ranks.get(p),
                pagerank=round(self._pagerank.get(p, 0.0), 5),
                rerank_score=round(rerank_map.get(p, 0.0), 5),
                symbols=self._chunks[p].symbols[:8],
            )
            for sc, p in top_cands[:top_k]
        ]
        ms = (time.perf_counter_ns() - t0) / 1e6
        return hits, round(ms, 2)


def stamp_verified_ref(repo_dir: str | Path, ref_prefix: str = "refs/zerolattice-verified") -> str:
    """Stamp optional verified git ref before review: <ref_prefix>/<branch> -> HEAD."""
    rd = str(Path(repo_dir).resolve())
    branch = subprocess.check_output(["git", "-C", rd, "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    safe_branch = branch.replace("/", "-")
    ref = f"{ref_prefix}/{safe_branch}"
    subprocess.check_call(["git", "-C", rd, "update-ref", ref, "HEAD"])
    return ref


def _extract_patch(text: str) -> str:
    m = _DIFF_BLOCK_RE.search(text)
    return m.group(1).strip() if m else text.strip()


@dataclass
class BranchOutcome:
    branch_idx: int
    passed: bool
    returncode: int
    stdout: str
    stderr: str
    patch: str
    elapsed_ms: float


@dataclass
class VerifiedSearchResult:
    winner_idx: int | None
    passing_indices: list[int]
    critic_used: bool
    verified_ref: str | None
    branches: list[BranchOutcome]


class FourBranchVerifiedSearch:
    """4 parallel temp=0.6 rollouts -> W6 OverlayFS parallel tests -> 1-turn Diff Critic -> optional ref stamp."""

    def __init__(self, pool: SandboxPool) -> None:
        self.pool = pool

    def run(
        self,
        repo_dir: str | Path,
        prompt: str,
        test_cmd: list[str],
        generate_fn: Callable[[str, float, int], str],
        *,
        critic_fn: Callable[[str, list[BranchOutcome]], int] | None = None,
        stamp_verified_ref_flag: bool = True,
    ) -> VerifiedSearchResult:
        rd = Path(repo_dir).resolve()
        with ThreadPoolExecutor(max_workers=4) as ex:
            patches = [_extract_patch(f.result()) for f in [ex.submit(generate_fn, prompt, 0.6, i) for i in range(4)]]

        import base64
        import shlex

        # Each branch applies its patch (base64-decoded to avoid heredoc breakout) then runs test_cmd.
        cmds: list[list[str]] = []
        safe_test_cmd = shlex.join(test_cmd)
        for i, patch in enumerate(patches):
            norm_patch = patch if (not patch or patch.endswith("\n")) else (patch + "\n")
            b64 = base64.b64encode(norm_patch.encode("utf-8")).decode("ascii")
            script = (
                "set -e; "
                f"printf '%s' '{b64}' | base64 -d > /tmp/branch.patch; "
                "if [ -s /tmp/branch.patch ]; then git apply --whitespace=nowarn /tmp/branch.patch; fi; "
                + safe_test_cmd
            )
            cmds.append(["bash", "-lc", script])

        res_list = self.pool.run_parallel_4(rd, cmds, timeout_s=30.0)
        outcomes = [
            BranchOutcome(
                branch_idx=i,
                passed=(r.returncode == 0 and not r.timed_out),
                returncode=r.returncode,
                stdout=r.stdout[-1000:],
                stderr=r.stderr[-1000:],
                patch=patches[i],
                elapsed_ms=round(r.elapsed_ms, 2),
            )
            for i, r in enumerate(res_list)
        ]
        passing = [o for o in outcomes if o.passed]
        winner_idx: int | None = None
        critic_used = False
        if len(passing) == 1:
            winner_idx = passing[0].branch_idx
        elif len(passing) >= 2:
            critic_used = True
            if critic_fn is not None:
                winner_idx = int(critic_fn(prompt, passing))
            else:
                winner_idx = min(passing, key=lambda o: len(o.patch)).branch_idx
        verified_ref: str | None = None
        if winner_idx is not None and stamp_verified_ref_flag:
            verified_ref = stamp_verified_ref(rd)
        return VerifiedSearchResult(
            winner_idx=winner_idx,
            passing_indices=[o.branch_idx for o in passing],
            critic_used=critic_used,
            verified_ref=verified_ref,
            branches=outcomes,
        )
