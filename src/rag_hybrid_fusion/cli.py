"""CLI for rag-hybrid-fusion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import HybridFusion


def build_parser():
    p = argparse.ArgumentParser(
        prog="rag-hybrid-fusion", description="Fuse two ranking JSON files with RRF."
    )
    p.add_argument(
        "rankings",
        nargs="+",
        type=Path,
        help="JSON files mapping source name to ordered doc id lists",
    )
    p.add_argument("--k", type=int, default=60)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        merged: dict[str, list[str]] = {}
        for path in args.rankings:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and all(isinstance(v, list) for v in data.values()):
                merged.update(data)
            elif isinstance(data, list):
                merged[path.stem] = [str(x) for x in data]
            else:
                raise ValueError("ranking files must be lists or source->list objects")
        results = HybridFusion(rrf_k=args.k).rrf(merged, top_k=args.top_k)
        data = [r.to_dict() for r in results]
        print(
            json.dumps(data, indent=2)
            if args.json
            else "\n".join(f"{r.doc_id}: {r.score:.4f}" for r in results)
        )
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
