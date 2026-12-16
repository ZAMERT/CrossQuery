"""Interactive Chinese-to-English technical question retrieval."""

import json
import os
import re
from pathlib import Path
from time import perf_counter

from .indexing import Index
from .io import read_jsonl, unique
from .reranking import CrossEncoderReranker, RerankPlan


PRESETS = ("fast", "balanced", "quality")

FORUM_URLS = {
    "android": "https://android.stackexchange.com",
    "programmers": "https://softwareengineering.stackexchange.com",
    "unix": "https://unix.stackexchange.com",
}

BACK_PROMPT = (
    "Translate the following Chinese question into English. "
    "Output only the translation.\n\n{text}"
)


class InteractiveSearch:
    def __init__(self, args):
        from openai import OpenAI

        catalog_path = Path(args.catalog).resolve()
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        root = (catalog_path.parent / catalog["project_root"]).resolve()

        corpus_path = root / catalog["data"] / "corpus.jsonl"

        if not corpus_path.exists():
            raise FileNotFoundError(
                f"Corpus not found: {corpus_path}"
            )

        # Locate the dense index.
        if args.index:
            index_path = Path(args.index).resolve()
        else:
            index_path = None
            profile = catalog["indexes"]["bge-m3-2048"]

            for candidate in profile["paths"]:
                path = root / candidate
                manifest_path = path / "manifest.json"

                if manifest_path.exists():
                    manifest = json.loads(
                        manifest_path.read_text(encoding="utf-8")
                    )

                    if (
                        manifest.get("backend") == "dense"
                        and manifest.get("max_length") == 2048
                    ):
                        index_path = path
                        break

            if index_path is None:
                raise FileNotFoundError(
                    "Dense index not found. Build it first "
                    "using the README instructions."
                )

        self.top_k = args.top_k
        self.preset = args.preset

        if self.top_k <= 0:
            raise ValueError("top-k must be positive")

        # Load corpus and index only once.
        print("Loading corpus...")
        self.documents = unique(
            read_jsonl(corpus_path), "doc_id"
        )

        print("Loading dense index and encoder...")
        self.index = Index(
            index_path,
            corpus_path,
            device=args.device,
            query_max_length=catalog["retrieval"]["query_max_length"],
        )

        if self.index.backend != "dense":
            raise ValueError("Interactive search requires a dense index")

        if args.forum == "all":
            self.forums = self.index.manifest["forums"]
        else:
            if args.forum not in self.index.manifest["forums"]:
                raise ValueError(f"Forum not indexed: {args.forum}")
            self.forums = [args.forum]

        # Reuse the preset defined in the experiment catalog.
        system = catalog["systems"][f"crossquery-{args.preset}"]

        reranker_config = {
            **catalog["reranker"],
            "depth": system["depth"],
            "queries": {
                "zh": "zh",
                "en": "en",
            },
            "fusion": {
                "method": "minmax",
                "weights": system["weights"],
            },
        }

        self.depth = system["depth"]

        self.plan = RerankPlan.from_config(
            reranker_config,
            top_k=max(self.top_k, self.depth),
        )

        print("Loading cross-encoder reranker...")
        self.reranker = CrossEncoderReranker(
            reranker_config,
            self.plan,
            device=args.device,
        )

        # OpenAI-compatible translation endpoint.
        api_key = os.environ.get(args.api_key_env)

        if not api_key:
            if args.base_url.startswith(
                ("http://localhost:", "http://127.0.0.1:")
            ):
                api_key = "ollama"
            else:
                raise ValueError(
                    f"Set the {args.api_key_env} environment variable"
                )

        self.client = OpenAI(
            base_url=args.base_url,
            api_key=api_key,
            timeout=120.0,
        )

        self.translation_model = args.translation_model

    def translate(self, text):
        response = self.client.chat.completions.create(
            model=self.translation_model,
            temperature=0,
            messages=[
                {
                    "role": "user",
                    "content": BACK_PROMPT.format(text=text),
                }
            ],
        )

        translation = response.choices[0].message.content or ""

        translation = re.sub(
            r"<think>.*?</think>",
            "",
            translation,
            flags=re.S,
        ).strip()

        if not translation:
            raise ValueError("Translation model returned empty text")

        return translation

    def search(self, text):
        text = text.strip()

        if not text:
            raise ValueError("Query cannot be empty")

        start = perf_counter()

        # Stage 1: Chinese-to-English translation.
        translated = self.translate(text)

        # Stage 2: Dense retrieval.
        candidate_k = max(self.top_k, self.depth)
        hits = []

        for forum in self.forums:
            hits.extend(
                self.index.search(
                    translated,
                    forum,
                    candidate_k,
                )
            )

        hits = sorted(
            hits,
            key=lambda hit: (-hit[1], hit[0]),
        )[:candidate_k]

        # Stage 3: Cross-encoder reranking.
        query = {
            "zh": text,
            "en": translated,
        }

        if hits:
            hits, _, _ = self.reranker.rank(
                query,
                hits,
                self.documents,
            )

        elapsed = perf_counter() - start

        return translated, hits[:self.top_k], elapsed

    def display(self, text):
        translated, hits, elapsed = self.search(text)

        print(f"\nTranslated query: {translated}")
        print(f"Preset: {self.preset}")
        print(f"Latency: {elapsed:.2f}s")
        print("-" * 70)

        for rank, (doc_id, dense_score) in enumerate(hits, 1):
            doc = self.documents[doc_id]

            forum = doc["forum"]
            title = doc.get("title") or doc_id
            body = doc.get("body", "")
            source_id = doc.get("source_doc_id")

            snippet = " ".join(body.split())[:300]

            print(f"\n[{rank}] {title}")
            print(
                f"Forum: {forum} | "
                f"Dense score: {dense_score:.4f}"
            )

            if source_id and forum in FORUM_URLS:
                print(
                    f"URL: {FORUM_URLS[forum]}"
                    f"/questions/{source_id}"
                )

            if snippet:
                print(f"{snippet}..." if len(body) > 300 else snippet)

        if not hits:
            print("No results found.")

        print()

    def run(self, query=None):
        if query is not None:
            self.display(query)
            return

        print("\nCrossQuery Interactive Search")
        print(f"Preset: {self.preset}")
        print(f"Forums: {', '.join(self.forums)}")
        print("Enter a Chinese technical question.")
        print("Type 'exit' or 'quit' to stop.\n")

        while True:
            try:
                text = input("Query > ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break

            if text.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            if not text:
                continue

            try:
                self.display(text)
            except Exception as exc:
                print(f"Search failed: {exc}")


def interactive_command(args):
    searcher = InteractiveSearch(args)
    searcher.run(args.query)