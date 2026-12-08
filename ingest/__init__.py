"""Ingestion package: the whole dataset folder -> SQLite.

Modules:
    parse.py       transcript .txt -> Turn / Meeting objects (no database knowledge)
    sources.py     readers for CREDITS.txt and questions.json
    audit.py       measures the format of every file before anything trusts it
    speakers.py    candidate name/role claims, each pinned to a supporting turn
    db.py          SQLite schema + inserts (no parsing knowledge)
    run_ingest.py  command-line entry point that wires them together

The split matters: parsing, verification and storage change for different
reasons. Keeping them apart means a schema change never requires re-reading the
parser, the parser can be tested with zero database, and the audit can run even
when parsing fails.
"""
