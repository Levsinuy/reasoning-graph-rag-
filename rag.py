# -*- coding: utf-8 -*-
"""RAG: база знаний проекта и семантический/лексический поиск по ней.

Назначение
----------
Даёт ботам и CLI «память о проекте»: ответы на вопросы (/ask, /how) строятся
на найденных в базе фрагментах, а не на памяти LLM. База собирается из:

  * rgraph/engine_kb.py  — встроенная база знаний об устройстве движка;
  * documents/           — документы проекта (.txt/.md/.docx);
  * README.md            — документация проекта;
  * out/memory.json      — память вводных пользователя (MemoryStore).

Два бэкенда поиска (косинусное сходство в обоих):

  * embeddings — OpenAI-совместимый /embeddings endpoint (env RG_EMBED_*,
    по умолчанию RG_LLM_*); чанк хранит плотный вектор;
  * TF-IDF (фолбэк) — чистая stdlib, работает офлайн: лёгкий русский
    стемминг окончаний, разреженные векторы {терм: tf-idf}.

Индекс персистентный: out/rag_index.json (чанки + векторы/термы).
Повторная индексация дедуплицируется по SHA(source + текст чанка), поэтому
добавление того же файла дважды не порождает дублей. Если индекс собран с
эмбеддингами, а при поиске embedder недоступен — поиск честно падает обратно
на TF-IDF по текстам чанков.

Логика движка (engine.py) от RAG не зависит: RAG используют QA-ветвь
(rgraph/explain.py), объяснитель (RAG-контекст в payload) и CLI.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional


SCHEMA = 1
DEFAULT_RAG_PATH = Path(__file__).resolve().parent.parent / "out" / "rag_index.json"
CHUNK_MAX_CHARS = 700          # целевой размер чанка
CHUNK_MIN_CHARS = 120          # короче — приклеиваем к предыдущему
SNIPPET_CHARS = 420            # обрезка текста чанка в выдаче
MIN_SCORE = 0.01               # отсечение мусора в context_for

_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")
_VOWELS = set("аеёиоуыэюяaeiouy")

# Русские падежные окончания (длинные сначала); срезаем не более одного,
# если остаётся ≥3 символа и основание не становится согласным наголову.
_ENDINGS = (
    "ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "иях", "ях",
    "ах", "ой", "ей", "ов", "ев", "ам", "ям", "ы", "и", "а", "я", "е",
    "у", "ю", "ь", "о",
)


# ---------------------------------------------------------------------------
# Чанкинг и токенизация
# ---------------------------------------------------------------------------


def _split_sentences(paragraph: str) -> list:
    parts = re.split(r"(?<=[.!?…])\s+", paragraph)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, max_chars: int = CHUNK_MAX_CHARS,
               min_chars: int = CHUNK_MIN_CHARS) -> list:
    """Нарезать текст на чанки по абзацам (короткие склеиваем, длинные
    режем по предложениям). Пустые чанки не возвращаются."""
    if not text or not text.strip():
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units = []
    for p in paragraphs:
        if len(p) <= max_chars:
            units.append(p)
        else:
            cur = ""
            for s in _split_sentences(p):
                if cur and len(cur) + len(s) + 1 > max_chars:
                    units.append(cur)
                    cur = s
                else:
                    cur = f"{cur} {s}".strip()
            if cur:
                units.append(cur)
    chunks = []
    for u in units:
        # короткие куски приклеиваем к предыдущему, пока влезает в лимит
        if chunks and (len(chunks[-1]) < min_chars or len(u) < min_chars) \
                and len(chunks[-1]) + len(u) + 1 <= max_chars:
            chunks[-1] = f"{chunks[-1]} {u}".strip()
        else:
            chunks.append(u)
    return [c.strip() for c in chunks if c.strip()]


def _stem(word: str) -> str:
    """Лёгкий стемминг: срезаем одно падежное окончание (для TF-IDF фолбэка)."""
    w = word.lower()
    if len(w) <= 3:
        return w
    for end in _ENDINGS:
        if w.endswith(end) and len(w) - len(end) >= 3:
            base = w[:-len(end)]
            # не оголяем слово до согласной россыпи: оставляем гласную в основе
            if any(c in _VOWELS for c in base):
                return base
            break
    return w


def _tokenize(text: str) -> list:
    """Слова нижним регистром с лёгким стеммингом (цифры — как есть)."""
    out = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        out.append(raw if raw.isdigit() else _stem(raw))
    return out


def _sha(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Эмбеддинги (OpenAI-совместимый /embeddings)
# ---------------------------------------------------------------------------


class OpenAICompatEmbedder:
    """Батчевый вызов /embeddings у OpenAI-совместимого API (Z.ai, OpenAI, vLLM, ollama)."""

    def __init__(self, base_url: str, api_key: str, model: str,
                 timeout: float = 60.0, batch_size: int = 16):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.batch_size = batch_size

    def embed(self, texts: list) -> list:
        """Список текстов -> список векторов (float). Бросает исключение при ошибке."""
        import requests  # локальный импорт: ядро работает и без requests

        vectors = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t[:4000] for t in texts[i:i + self.batch_size]]
            resp = requests.post(
                f"{self.base_url}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": batch},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            vectors.extend(item["embedding"] for item in data)
        return vectors


def embedder_from_env() -> Optional[OpenAICompatEmbedder]:
    """RG_EMBED_BASE_URL/_API_KEY/_MODEL поверх RG_LLM_BASE_URL/_API_KEY/_MODEL."""
    base = os.environ.get("RG_EMBED_BASE_URL") or os.environ.get("RG_LLM_BASE_URL")
    key = os.environ.get("RG_EMBED_API_KEY") or os.environ.get("RG_LLM_API_KEY")
    model = os.environ.get("RG_EMBED_MODEL") or os.environ.get("RG_LLM_EMBED_MODEL")
    if base and key and model:
        return OpenAICompatEmbedder(base_url=base, api_key=key, model=model)
    return None


def _cosine(a: list, b: list) -> float:
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


# ---------------------------------------------------------------------------
# Чтение источников
# ---------------------------------------------------------------------------


def read_text_file(path) -> str:
    """Текст файла (.txt/.md/.json — как есть; .docx — через python-docx)."""
    path = Path(path)
    if path.suffix.lower() == ".docx":
        try:
            import docx  # python-docx; необязательная зависимость
        except ImportError:
            return ""
        try:
            d = docx.Document(str(path))
        except Exception:
            return ""
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:  # содержимое таблиц тоже индексируем
            for row in t.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n\n".join(parts)
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def default_source_paths(base_dir: Optional[Path] = None) -> list:
    """Документы проекта: documents/*.{txt,md,docx,json} + README.md."""
    base = Path(base_dir) if base_dir else \
        Path(__file__).resolve().parent.parent
    paths = []
    docs = base / "documents"
    if docs.is_dir():
        for p in sorted(docs.iterdir()):
            if p.suffix.lower() in (".txt", ".md", ".docx", ".json") \
                    and p.is_file():
                paths.append(p)
    readme = base / "README.md"
    if readme.is_file():
        paths.append(readme)
    return paths


# ---------------------------------------------------------------------------
# RagStore
# ---------------------------------------------------------------------------


class RagStore:
    """Персистентный индекс чанков: JSON-файл, дедупликация, два бэкенда поиска."""

    def __init__(self, path: Optional[Path] = None, embedder=None):
        self.path = Path(path) if path else DEFAULT_RAG_PATH
        self.embedder = embedder if embedder is not None else embedder_from_env()

    # -- низкоуровневое ------------------------------------------------------

    def _load(self) -> dict:
        if not self.path.is_file():
            return {"schema": SCHEMA, "backend": "tfidf", "next_id": 1,
                    "chunks": []}
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return {"schema": SCHEMA, "backend": "tfidf", "next_id": 1,
                    "chunks": []}
        if not isinstance(data, dict) or not isinstance(data.get("chunks"), list):
            return {"schema": SCHEMA, "backend": "tfidf", "next_id": 1,
                    "chunks": []}
        # нормализация записей: одна битая (руками отредактированный файл,
        # прерванная запись) не должна ронять весь поиск/индексацию
        chunks = []
        for c in data["chunks"]:
            if not isinstance(c, dict) or not c.get("id") or not c.get("sha"):
                continue
            chunks.append(c)
        data["chunks"] = chunks
        # next_id = за сохранённым значением и за максимальным существующим id,
        # иначе после удаления записей новые id пересекаются со старыми
        max_id = 0
        for c in chunks:
            m = re.match(r"c(\d+)$", str(c.get("id", "")))
            if m:
                max_id = max(max_id, int(m.group(1)))
        try:
            stored = int(data.get("next_id", 1))
        except (TypeError, ValueError):
            stored = 1
        data["next_id"] = max(stored, max_id + 1, 1)
        return data

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    # -- наполнение ------------------------------------------------------------

    def add_text(self, text: str, source: str, title: str = "",
                 kind: str = "doc") -> int:
        """Добавить текст (нарежется на чанки). Возвращает число новых чанков."""
        pieces = chunk_text(text)
        if not pieces:
            return 0
        data = self._load()
        existing = {c.get("sha") for c in data["chunks"]}
        new = []
        for piece in pieces:
            sha = _sha(f"{source}\x00{piece}")
            if sha in existing:
                continue
            existing.add(sha)
            new.append({
                "id": f"c{data['next_id']:05d}",
                "source": source,
                "title": title or (Path(source).name if source else ""),
                "kind": kind,
                "text": piece,
                "sha": sha,
                "ts": _dt.datetime.now().isoformat(timespec="seconds"),
                "terms": dict(Counter(_tokenize(piece))),
                "vector": None,
            })
            data["next_id"] += 1
        if not new:
            return 0
        if self.embedder is not None:
            try:
                vectors = self.embedder.embed([c["text"] for c in new])
                for c, v in zip(new, vectors):
                    c["vector"] = v
                data["backend"] = f"embed:{self.embedder.model}"
            except Exception:
                # эмбеддинг не удался (сеть/env): чанки остаются без векторов —
                # честная метка бэкенда, чтобы поиск не смешивал пространства
                data["backend"] = "tfidf"
        data["chunks"].extend(new)
        self._save(data)
        return len(new)

    def ingest_paths(self, paths: Iterable, kind: str = "doc") -> dict:
        """Проиндексировать файлы. Возвращает {путь: число новых чанков}."""
        report = {}
        for p in paths:
            p = Path(p)
            text = read_text_file(p)
            n = self.add_text(text, source=str(p), title=p.name, kind=kind)
            report[str(p)] = n
        return report

    def ingest_memory(self, memory) -> int:
        """Проиндексировать записи памяти вводных (kind="memory")."""
        added = 0
        for e in memory.all_entries():
            parts = [e.get("input_text") or "", e.get("summary_excerpt") or "",
                     e.get("explanation") or ""]
            text = "\n".join(p for p in parts if p.strip())
            if not text.strip():
                continue
            title = f"Вводная {e.get('id', '?')} от {(e.get('ts') or '')[:10]}"
            added += self.add_text(
                text, source="memory", title=title, kind="memory")
        return added

    def ingest_defaults(self, extra_paths: Iterable = (),
                        include_memory: bool = True,
                        base_dir: Optional[Path] = None) -> dict:
        """Стандартная индексация: база знаний движка + документы + память."""
        from .engine_kb import section_texts

        report = {}
        for sid, title, text in section_texts():
            n = self.add_text(text, source=f"engine_kb:{sid}",
                              title=title, kind="engine")
            report[f"engine_kb:{sid}"] = n
        report.update(self.ingest_paths(default_source_paths(base_dir),
                                        kind="doc"))
        for p in extra_paths:
            report.update(self.ingest_paths([p], kind="doc"))
        if include_memory:
            try:
                from .memory import MemoryStore, DEFAULT_MEMORY_PATH
                if DEFAULT_MEMORY_PATH.is_file():
                    report["memory"] = self.ingest_memory(
                        MemoryStore(DEFAULT_MEMORY_PATH))
            except Exception:
                pass
        return report

    # -- поиск -----------------------------------------------------------------

    def _score_tfidf(self, query: str, chunks: list) -> list:
        q_tokens = _tokenize(query)
        if not q_tokens or not chunks:
            return []
        N = len(chunks)
        df = Counter()
        for c in chunks:
            df.update(c.get("terms", {}).keys())
        q_counter = Counter(q_tokens)
        q_len = len(q_tokens)
        q_vec = {t: (cnt / q_len) * (math.log((N + 1) / (df.get(t, 0) + 1)) + 1.0)
                 for t, cnt in q_counter.items()}
        q_norm = math.sqrt(sum(w * w for w in q_vec.values())) or 1.0
        scored = []
        for c in chunks:
            terms = c.get("terms") or {}
            total = sum(terms.values()) or 1
            d_vec = {t: (cnt / total) * (math.log((N + 1) / (df.get(t, 0) + 1)) + 1.0)
                     for t, cnt in terms.items()}
            dot = sum(w * q_vec[t] for t, w in d_vec.items() if t in q_vec)
            d_norm = math.sqrt(sum(w * w for w in d_vec.values())) or 1.0
            scored.append((dot / (q_norm * d_norm), c))
        scored.sort(key=lambda x: (-x[0], x[1]["id"]))
        return scored

    def search(self, query: str, k: int = 4,
               kinds: Optional[tuple] = None) -> list:
        """Top-k чанков: [{score, source, title, kind, text}]."""
        data = self._load()
        chunks = [c for c in data["chunks"]
                  if kinds is None or c.get("kind") in kinds]
        if not chunks:
            return []
        ranked = []
        use_embed = self.embedder is not None and any(c.get("vector") for c in chunks)
        if use_embed and any(not c.get("vector") for c in chunks):
            # смешанный индекс (есть чанки без векторов — сбой эмбеддинга при
            # индексации): сравнивать косинус с TF-IDF в одной выдаче нельзя —
            # честно считаем ВСЕ чанки по TF-IDF, иначе безвекторные чанки
            # становятся невидимыми для поиска
            use_embed = False
        if use_embed and data.get("backend") != f"embed:{self.embedder.model}":
            # индекс строился другой моделью эмбеддингов: векторы из другого
            # пространства (и другой размерности) — косинус бессмыслен
            use_embed = False
        if use_embed:
            try:
                qv = self.embedder.embed([query])[0]
            except Exception:
                qv = None
            if qv is not None:
                for c in chunks:
                    v = c.get("vector")
                    if v:
                        ranked.append((_cosine(qv, v), c))
        if not ranked:
            ranked = self._score_tfidf(query, chunks)
        ranked.sort(key=lambda x: (-x[0], x[1]["id"]))
        return [{
            "score": round(s, 4),
            "source": c.get("source", ""),
            "title": c.get("title", ""),
            "kind": c.get("kind", "doc"),
            "text": c.get("text", ""),
        } for s, c in ranked[:max(1, k)] if s > 0.0]

    def context_for(self, query: str, k: int = 4,
                    kinds: Optional[tuple] = None,
                    max_chars: int = 2000) -> str:
        """Отформатированный RAG-контекст для LLM (или '' если ничего релевантного)."""
        hits = [h for h in self.search(query, k=k, kinds=kinds)
                if h["score"] >= MIN_SCORE]
        if not hits:
            return ""
        lines = ["Фрагменты базы знаний проекта (RAG), найденные по запросу:"]
        used = 0
        for i, h in enumerate(hits, 1):
            snippet = h["text"][:SNIPPET_CHARS]
            block = (f"[{i}] score={h['score']} | {h['source']}"
                     + (f" — {h['title']}" if h["title"] else "")
                     + f"\n{snippet}")
            if used + len(block) > max_chars and i > 1:
                break
            lines.append(block)
            used += len(block) + 2
        return "\n\n".join(lines)

    # -- состояние ---------------------------------------------------------------

    def stats(self) -> dict:
        data = self._load()
        by_kind = Counter(c.get("kind", "?") for c in data["chunks"])
        sources = sorted({c.get("source", "") for c in data["chunks"]})
        return {
            "chunks": len(data["chunks"]),
            "kinds": dict(by_kind),
            "sources": sources,
            "backend": data.get("backend", "tfidf"),
            "embedder": (self.embedder.model if self.embedder else None),
            "path": str(self.path),
        }

    def clear(self) -> None:
        self._save({"schema": SCHEMA, "backend": "tfidf", "next_id": 1,
                    "chunks": []})
