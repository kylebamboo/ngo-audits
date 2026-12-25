"""CLI entrypoint for Phase 2 historical fault-line normalizer."""

from __future__ import annotations

import argparse
import json
import sys

from normalize.awards import build_award_rollups_and_doge_bridge
from normalize.crosswalk import build_entity_crosswalk
from normalize.reconcile import build_cross_ledger_reconciliation_summary
from normalize.subawards import build_unified_subawards


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="usaid-normalize", description="usaid-audit Phase 2 normalizer")
    parser.add_argument("--no-db", action="store_true", help="Skip PostgreSQL upserts (write Parquet only)")
    args = parser.parse_args(argv)

    cw = build_entity_crosswalk(write_postgres=not args.no_db)
    aw = build_award_rollups_and_doge_bridge(write_postgres=not args.no_db)
    sub = build_unified_subawards()
    reconcile = build_cross_ledger_reconciliation_summary()

    print(
        json.dumps(
            {
                "crosswalk": cw.__dict__,
                "awards": aw.__dict__,
                "unified_subawards": sub.__dict__,
                "cross_ledger_reconciliation_summary": reconcile.__dict__,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
