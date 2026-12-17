#!/usr/bin/env python3
"""Convenience launcher for the data-clean workbench."""
from __future__ import annotations

import argparse
import sys


def main() -> None:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--config", default=None, help="path to workbench JSON config")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--dataset", default=None, help="initial dataset name from scan list")
    ap.add_argument("--data-root", default=None, help="explicit dataset directory")
    ap.add_argument("--review-root", default=None)
    ap.add_argument("--prov", default=None)
    ap.add_argument("--decisions", default=None)
    args, _unknown = ap.parse_known_args()

    from workbench import server

    argv = [sys.argv[0], "--host", args.host, "--port", str(args.port)]
    for flag, value in (
        ("--config", args.config),
        ("--dataset", args.dataset),
        ("--data-root", args.data_root),
        ("--review-root", args.review_root),
        ("--prov", args.prov),
        ("--decisions", args.decisions),
    ):
        if value is not None:
            argv += [flag, str(value)]
    sys.argv = argv
    server.main()


if __name__ == "__main__":
    main()