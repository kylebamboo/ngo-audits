"""CLI entrypoint for Phase 1 Stage 1A -> Stage 1B ingestion and M1 storage gate audit."""

from __future__ import annotations

import argparse
import json
import sys

from common.config import PARQUET_DIR
from common.parquet_io import audit_parquet_lake
from ingest.doge_receipts import ingest_doge_receipts
from ingest.export_hf import export_hf_usaid_dataset
from ingest.fac_single_audits import ingest_fac_single_audits
from ingest.foreign_assistance import ingest_foreign_assistance
from ingest.irs990 import ingest_irs990_teos_year
from ingest.irs_eo_bmf import ingest_irs_eo_bmf
from ingest.seeds import build_stage1a_seeds
from ingest.usaspending import ingest_usaspending_prime_year, ingest_usaspending_subawards_year


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="usaid-ingest", description="usaid-audit Phase 1 ingester")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fa = sub.add_parser("foreign-assistance", help="Ingest ForeignAssistance.gov Complete CSV")
    p_fa.add_argument("--no-db", action="store_true")

    p_doge = sub.add_parser("doge", help="Ingest api.doge.gov receipts")
    p_doge.add_argument("--max-pages", type=int, default=None)
    p_doge.add_argument("--no-db", action="store_true")

    p_fac = sub.add_parser("fac", help="Ingest FAC Single Audits (GSA 2016+ and Census 1998-2015)")
    p_fac.add_argument("--no-gsa", action="store_true")
    p_fac.add_argument("--no-historic", action="store_true")
    p_fac.add_argument("--historic-years", type=int, nargs="*", default=None)
    p_fac.add_argument("--no-db", action="store_true")

    p_usasp = sub.add_parser("usaspending", help="Ingest USAspending prime awards for fiscal years")
    p_usasp.add_argument("--years", type=int, nargs="+", required=True)
    p_usasp.add_argument("--agencies", nargs="+", default=["072", "019", "077"])
    p_usasp.add_argument("--kinds", nargs="+", default=["contracts", "assistance"])
    p_usasp.add_argument("--force", action="store_true")
    p_usasp.add_argument("--no-db", action="store_true")

    p_sub = sub.add_parser("usaspending-subawards", help="Ingest USAspending sub-awards for fiscal years")
    p_sub.add_argument("--years", type=int, nargs="+", required=True)
    p_sub.add_argument("--agencies", nargs="+", default=["072", "019", "077"])
    p_sub.add_argument("--force", action="store_true")
    p_sub.add_argument("--no-db", action="store_true")

    p_seeds = sub.add_parser("seeds", help="Build Stage 1A completion seed filters")
    p_seeds.add_argument("--no-db", action="store_true")

    p_990 = sub.add_parser("irs990", help="Ingest scoped two-tier IRS 990 TEOS XMLs for a year")
    p_990.add_argument("--year", type=int, required=True)
    p_990.add_argument("--max-zips", type=int, default=None)
    p_990.add_argument("--max-xmls-per-zip", type=int, default=None)
    p_990.add_argument("--no-db", action="store_true")

    p_bmf = sub.add_parser("eo-bmf", help="Ingest IRS Exempt Organizations Business Master File (EO BMF)")
    p_bmf.add_argument("--no-db", action="store_true")

    sub.add_parser("audit-gate", help="Inspect Parquet ZSTD compliance and disk footprint")
    p_hf = sub.add_parser("export-hf", help="Export USAID Parquet subsets into usaid/ Hugging Face repo")
    p_hf.add_argument("--usaid-only-fa", action="store_true", help="Restrict foreign_assistance subset strictly to USAID rows")

    args = parser.parse_args(argv)

    if args.cmd == "foreign-assistance":
        res = ingest_foreign_assistance(record_db=not args.no_db)
        print(json.dumps(res.__dict__, default=str, indent=2))
    elif args.cmd == "doge":
        res = ingest_doge_receipts(max_pages_per_kind=args.max_pages, record_db=not args.no_db)
        print(json.dumps(res.__dict__, default=str, indent=2))
    elif args.cmd == "fac":
        aud, ids = ingest_fac_single_audits(
            include_gsa=not args.no_gsa,
            include_historic=not args.no_historic,
            historic_years=args.historic_years,
            record_db=not args.no_db,
        )
        print(json.dumps({"audits": aud.__dict__, "identifiers": ids.__dict__}, default=str, indent=2))
    elif args.cmd == "usaspending":
        out = []
        for yr in args.years:
            res_list = ingest_usaspending_prime_year(
                fiscal_year=yr,
                agency_codes=tuple(args.agencies),
                award_kinds=tuple(args.kinds),
                record_db=not args.no_db,
                force=args.force,
            )
            out.extend(r.__dict__ for r in res_list)
        print(json.dumps(out, default=str, indent=2))
    elif args.cmd == "usaspending-subawards":
        out = []
        for yr in args.years:
            res_list = ingest_usaspending_subawards_year(
                fiscal_year=yr,
                agency_codes=tuple(args.agencies),
                record_db=not args.no_db,
                force=args.force,
            )
            out.extend(r.__dict__ for r in res_list)
        print(json.dumps(out, default=str, indent=2))
    elif args.cmd == "seeds":
        e_res, nz_res = build_stage1a_seeds(record_db=not args.no_db)
        print(json.dumps({"fac_eins": e_res.__dict__, "usasp_name_zip": nz_res.__dict__}, default=str, indent=2))
    elif args.cmd == "irs990":
        summary = ingest_irs990_teos_year(
            filing_year=args.year,
            max_zips=args.max_zips,
            max_xmls_per_zip=args.max_xmls_per_zip,
            record_db=not args.no_db,
        )
        print(
            json.dumps(
                {
                    "filing_year": summary.filing_year,
                    "total_xml_parsed": summary.total_xml_parsed,
                    "tier2_matched_count": summary.tier2_matched_count,
                    "tier2_match_rate": round(summary.tier2_match_rate, 6),
                    "core": summary.core_result.__dict__,
                    "part7": summary.part7_result.__dict__,
                    "part7b": summary.part7b_result.__dict__,
                    "sched_f": summary.sched_f_result.__dict__,
                    "sched_i": summary.sched_i_result.__dict__,
                    "sched_j": summary.sched_j_result.__dict__,
                    "sched_l": summary.sched_l_result.__dict__,
                    "sched_r": summary.sched_r_result.__dict__,
                },
                default=str,
                indent=2,
            )
        )
    elif args.cmd == "eo-bmf":
        res = ingest_irs_eo_bmf(record_db=not args.no_db)
        print(json.dumps(res.__dict__, default=str, indent=2))
    elif args.cmd == "audit-gate":
        rows = audit_parquet_lake(PARQUET_DIR)
        total_mb = round(sum(float(r["mb"]) for r in rows), 3)
        all_zstd = all(bool(r["is_zstd_only"]) for r in rows)
        print(
            json.dumps(
                {
                    "file_count": len(rows),
                    "total_mb": total_mb,
                    "total_gb": round(total_mb / 1024.0, 4),
                    "all_zstd": all_zstd,
                    "files": rows,
                },
                indent=2,
            )
        )
    elif args.cmd == "export-hf":
        manifest = export_hf_usaid_dataset(usaid_only_foreign_assistance=args.usaid_only_fa)
        print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
