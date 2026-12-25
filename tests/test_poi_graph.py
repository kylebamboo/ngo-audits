"""Unit tests for the local Wikipedia + Wikidata Person-of-Interest (POI) Graph & Workbench POI API."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from common.parquet_io import write_arrow_sorted_zstd_parquet
from detectors.d06_kinship_appropriations_cycle import _name_tokens
from ingest.poi_graph import _title_case_person, is_plausible_seed_match, parse_wiki_infobox_signals
from workbench.queries import get_poi_ego_graph, get_poi_paths, get_poi_summary, search_poi_nodes


def test_wiki_infobox_parser_and_title_case_normalizer() -> None:
    assert _title_case_person("SAMANTHA J POWER") == "Samantha Power"
    assert _title_case_person("DAVID MCCORMICK") == "David McCormick"
    assert _title_case_person("JAMES O BRIEN") == "James O'Brien"
    assert _name_tokens("KELLY O BRIEN") == ("KELLY", "", "O BRIEN")
    assert _title_case_person("SINGLE") == ""

    # Historical / off-domain homonym rejection gate (C4 regression)
    assert is_plausible_seed_match(
        {"birth_year": 1280, "death_year": 1323, "description": "Scottish noblewoman"},
        {"start_year": 2021},
    ) is False
    assert is_plausible_seed_match(
        {"birth_year": 1788, "death_year": 1852, "description": "First Lady of the United States"},
        {"start_year": 2021},
    ) is False
    assert is_plausible_seed_match(
        {"birth_year": 1848, "death_year": 1907, "description": "Canadian politician"},
        {"start_year": 2021},
    ) is False
    assert is_plausible_seed_match(
        {"birth_year": 1970, "death_year": None, "description": "American diplomat and academic"},
        {"start_year": 2021},
    ) is True

    sample_wikitext = """
    {{Infobox officeholder
    | name = Jane Sample
    | spouse = {{marriage|[[John Example|John Example]]|1995}}<ref>bio</ref>
    | alma_mater = [[Georgetown University]]
    | occupation = Diplomat, nonprofit executive
    }}
    She previously served as Deputy Administrator at [[USAID]] before joining the board of [[Atlantic Council]] and [[Pact Inc]].
    """
    sig = parse_wiki_infobox_signals(sample_wikitext)
    assert sig["infobox"]["spouse"] == "John Example"
    assert sig["infobox"]["alma_mater"] == "Georgetown University"
    assert "USAID" in sig["fa_mentions"]
    assert "Atlantic Council" in sig["fa_mentions"]


def test_poi_workbench_queries_on_synthetic_stage1c_graph(tmp_path: Path) -> None:
    s1c = tmp_path / "stage1c"
    s1c.mkdir(parents=True, exist_ok=True)

    nodes = [
        {
            "node_id": "WD:Q100",
            "node_type": "PERSON",
            "wikidata_qid": "Q100",
            "name_raw": "Tim Kaine",
            "name_norm": "TIM KAINE",
            "birth_year": 1958,
            "wikipedia_title": "Tim Kaine",
            "wikipedia_revid": 123456789,
            "wikipedia_url": "https://en.wikipedia.org/w/index.php?oldid=123456789",
            "seed_sources_csv": "CONGRESS_OVERSIGHT",
            "usaid_exposure_const_2026": 0.0,
            "metadata_json": "{}",
        },
        {
            "node_id": "WD:Q200",
            "node_type": "PERSON",
            "wikidata_qid": "Q200",
            "name_raw": "Anne Holton",
            "name_norm": "ANNE HOLTON",
            "birth_year": 1958,
            "wikipedia_title": "Anne Holton",
            "wikipedia_revid": 987654321,
            "wikipedia_url": "https://en.wikipedia.org/w/index.php?oldid=987654321",
            "seed_sources_csv": "WIKIDATA_HOP2_RELATIVE",
            "usaid_exposure_const_2026": 0.0,
            "metadata_json": "{}",
        },
        {
            "node_id": "EIN:540536100",
            "node_type": "ORG",
            "wikidata_qid": None,
            "name_raw": "CHILDFUND INTERNATIONAL USA",
            "name_norm": "CHILDFUND INTERNATIONAL USA",
            "birth_year": None,
            "wikipedia_title": "",
            "wikipedia_revid": None,
            "wikipedia_url": "",
            "seed_sources_csv": "IRS990_USAID_LINKED_ORG",
            "usaid_exposure_const_2026": 210_000_000.0,
            "metadata_json": "{}",
        },
    ]
    edges = [
        {
            "edge_id": "e1",
            "src_id": "WD:Q100",
            "dst_id": "WD:Q200",
            "relation_type": "SPOUSE",
            "start_year": None,
            "end_year": None,
            "source_ledger": "WIKIDATA_SPARQL",
            "compensation_usd": 0.0,
            "provenance_url": "https://www.wikidata.org/wiki/Q100#P26",
            "wikipedia_revid": 123456789,
            "evidence_json": "{}",
        },
        {
            "edge_id": "e2",
            "src_id": "WD:Q200",
            "dst_id": "EIN:540536100",
            "relation_type": "IRS990_PART7:BOARD_TRUSTEE_UNPAID",
            "start_year": 2022,
            "end_year": 2024,
            "source_ledger": "IRS990_SCHEDULES_PART7",
            "compensation_usd": 0.0,
            "provenance_url": "https://en.wikipedia.org/w/index.php?oldid=987654321",
            "wikipedia_revid": 987654321,
            "evidence_json": "{}",
        },
    ]
    paths = [
        {
            "path_id": "p1",
            "path_type": "KINSHIP_TO_USAID_NGO",
            "hop_count": 2,
            "person_a_id": "WD:Q100",
            "person_a_name": "Tim Kaine",
            "person_b_id": "WD:Q200",
            "person_b_name": "Anne Holton",
            "relation_chain": "SPOUSE->IRS990_PART7:BOARD_TRUSTEE_UNPAID",
            "org_id": "EIN:540536100",
            "org_name": "CHILDFUND INTERNATIONAL USA",
            "ein": "540536100",
            "usaid_exposure_const_2026": 210_000_000.0,
            "compensation_usd": 0.0,
            "provenance_json": "{}",
        }
    ]
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist(nodes), s1c / "poi_nodes.parquet", order_by="node_id")
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist(edges), s1c / "poi_edges.parquet", order_by="edge_id")
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist(paths), s1c / "poi_revolving_door_paths.parquet", order_by="path_id")
    (s1c / "poi_graph_summary.json").write_text(json.dumps({"nodes_total": 3, "edges_total": 2, "paths_total": 1}), encoding="utf-8")

    assert get_poi_summary(parquet_root=tmp_path)["nodes_total"] == 3
    hits = search_poi_nodes("Kaine", parquet_root=tmp_path)
    assert len(hits) == 1 and hits[0]["node_id"] == "WD:Q100"
    ego = get_poi_ego_graph("WD:Q100", hops=2, parquet_root=tmp_path)
    assert ego["center_id"] == "WD:Q100"
    assert len(ego["elements"]) == 5  # 3 nodes + 2 edges across 2 hops
    p_rows = get_poi_paths(parquet_root=tmp_path)
    assert len(p_rows) == 1 and p_rows[0]["ein"] == "540536100"
