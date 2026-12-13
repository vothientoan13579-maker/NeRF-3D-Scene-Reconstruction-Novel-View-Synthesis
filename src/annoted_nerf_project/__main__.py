"""Module entrypoint allowing `python -m annoted_nerf_project ...`."""

from __future__ import annotations

import sys

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
