from __future__ import annotations

import argparse
from pathlib import Path

from pydantic import TypeAdapter

from .catalogue import load_products
from .evaluate import audit, evaluate
from .judgments import build_data
from .models import BGE, MINILM, Models, fetch_model
from .offline import build_vectors, load_vectors
from .opensearch_backend import client, publish
from .pipeline import open_pipeline
from .schema import MODES, BackendName, Filters, Mode, SearchRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="Retail search lab. Run from the repository root.")
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("data", "models", "embed", "index"):
        subs.add_parser(name)
    audit_cmd = subs.add_parser("audit")
    audit_cmd.add_argument("--output", type=Path, default=Path("runs/ann-audit.csv"))
    for name in ("evaluate", "query"):
        cmd = subs.add_parser(name)
        cmd.add_argument("--backend", choices=("local", "opensearch"), default="opensearch")
        if name == "evaluate":
            cmd.add_argument("--output", type=Path)
            cmd.add_argument("--repeats", type=int, default=3)
        else:
            cmd.add_argument("text")
            cmd.add_argument("--mode", choices=MODES, default="rrf")
            cmd.add_argument("--limit", type=int, default=10)
            cmd.add_argument("--filters", default="{}")
    args = parser.parse_args()
    if args.action == "data":
        build_data()
    elif args.action == "models":
        for spec in (BGE, MINILM):
            fetch_model(spec)
    elif args.action == "embed":
        print(build_vectors(load_products(), Models()).model_dump_json(indent=2))
    elif args.action == "index":
        products = load_products()
        meta, vectors = load_vectors(products)
        c = client()
        try:
            name = publish(c, products, vectors, meta)
            print(
                f"index={name} count={c.count(index=name)['count']} OpenSearch={c.info()['version']['number']}"
            )
        finally:
            c.close()
    elif args.action == "audit":
        audit(args.output)
    else:
        backend = TypeAdapter(BackendName).validate_python(args.backend)
        engine = open_pipeline(backend)
        try:
            if args.action == "evaluate":
                evaluate(engine, args.output or Path("runs") / backend, args.repeats)
            else:
                req = SearchRequest(
                    query=args.text,
                    mode=TypeAdapter(Mode).validate_python(args.mode),
                    limit=args.limit,
                    filters=Filters.model_validate_json(args.filters),
                )
                print(engine.search(req).model_dump_json(indent=2))
        finally:
            engine.close()
