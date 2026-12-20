import json
import zipfile
from dataclasses import replace

import numpy as np
import pytest

from semeval2027.clustering import cluster_usages, mean_target_embedding, target_context
from semeval2027.data import Usage, load_gold, load_usages, ordered_periods, safe_extract_zip, usage_members
from semeval2027.experiment import evaluate_assignments, evaluate_dynamics
from semeval2027.metrics import bcubed, jsd, sense_distributions, spearman, transition_scores
from semeval2027.submission import (
    validate_rankings,
    validate_subtask1,
    validate_subtask2,
    write_subtask1,
    write_subtask2,
)


def tiny_usages():
    return [
        Usage("mouse", "a", "A mouse ate cheese.", "2000-2009", 2001, 2, 7),
        Usage("mouse", "b", "The computer mouse clicked.", "2010-2019", 2012, 12, 17),
    ]


def test_jsonl_loader_supports_organizer_schema_and_unicode():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "u.jsonl"
        p.write_text(json.dumps({"word":"café","sentence_id":"1","text":"é café","start":"2","end":"6","year":"2000","period_label":"2000-2004"}, ensure_ascii=False)+"\n", encoding="utf-8")
        got = load_usages(p)
    assert got[0].text[got[0].start:got[0].end] == "café"


def test_loader_rejects_bad_offsets_and_duplicate_ids(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"word":"x","sentence_id":"1","text":"x","start":0,"end":2,"period_label":"2000-2001"}\n')
    with pytest.raises(ValueError, match="offsets"):
        load_usages(p)
    p.write_text(''.join('{"word":"x","sentence_id":"1","text":"x","start":0,"end":1,"period_label":"2000-2001"}\n' for _ in range(2)))
    with pytest.raises(ValueError, match="Duplicate"):
        load_usages(p)


def test_sample_archive_loads_without_definitions():
    import pathlib
    candidates = [pathlib.Path("input_data_development.zip"), pathlib.Path("data/raw/input_data_development.zip")]
    archive = next((p for p in candidates if p.exists()), None)
    if archive is None:
        pytest.skip("Optional downloaded sample archive is absent")
    rows = load_usages(archive)
    assert len(rows) == 581
    assert {u.word for u in rows} == {"motiv", "kvinna"}


def test_safe_zip_extraction_and_traversal_rejection(tmp_path):
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("SV/usages.jsonl", "{}\n")
    out = tmp_path / "out"
    files = safe_extract_zip(good, out)
    assert files[0].read_text() == "{}\n"
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../escape.txt", "no")
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract_zip(bad, tmp_path / "bad_out")


def test_multiple_language_archive_members_are_discoverable(tmp_path):
    archive = tmp_path / "all_languages.zip"
    row = json.dumps({"word":"lead","sentence_id":"x","text":"lead here","start":0,"end":4,"year":2000,"period_label":"2000-2001"})
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("EN/usages.jsonl", row+"\n")
        z.writestr("SV/usages.jsonl", row.replace("lead", "leda")+"\n")
        z.writestr("EN/definitions.jsonl", "{}\n")
    members = usage_members(archive)
    assert members == ["EN/usages.jsonl", "SV/usages.jsonl"]
    assert load_usages(archive, members[0])[0].word == "lead"
    assert load_usages(archive, members[1])[0].word == "leda"


def test_offsets_mask_inflected_form_and_unicode():
    usage = Usage("kvinna", "1", "bland alla kvinnor syns café", "1880-1883", 1881, 11, 18)
    assert usage.text[usage.start:usage.end] == "kvinnor"
    assert "TARGET" in target_context(usage)


def test_subword_pooling_uses_every_overlapping_piece():
    hidden = np.array([[0.,0.],[1.,2.],[3.,4.],[5.,6.]])
    offsets = np.array([[0,0],[0,2],[2,4],[4,7]])
    np.testing.assert_allclose(mean_target_embedding(hidden, offsets, 1, 6), [3,4])
    with pytest.raises(ValueError, match="No token offsets"):
        mean_target_embedding(hidden, offsets, 10, 11)


def test_clustering_is_unsupervised_and_nonempty():
    rows = [Usage("x", str(i), s, "2000-2001", 2000, s.index("x"), s.index("x")+1) for i,s in enumerate([
        "x dog barked loudly", "x dog played outside", "x car drove fast", "x car stopped soon"])]
    labels = cluster_usages(rows, mode="word", distance_threshold=0.6)
    assert set(labels) == {u.key for u in rows}
    assert all(v for v in labels.values())
    kmeans = cluster_usages(rows, mode="word", method="kmeans", n_clusters=2)
    assert set(kmeans) == {u.key for u in rows}


def test_precomputed_contextual_embeddings_can_be_clustered():
    rows = [Usage("x", str(i), "x context", "2000-2001", 2000, 0, 1) for i in range(4)]
    vectors = np.array([[1.,0.],[.99,.01],[0.,1.],[.01,.99]])
    output = cluster_usages(rows, embeddings=vectors, distance_threshold=.2)
    assert output[rows[0].key] == output[rows[1].key]
    assert output[rows[2].key] == output[rows[3].key]
    assert output[rows[0].key] != output[rows[2].key]


def test_bcubed_exact_overlap_and_validation():
    gold = {"a":{"animal"},"b":{"animal","pet"},"c":{"device"}}
    assert bcubed(gold, gold)["f1"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="identifiers"):
        bcubed(gold, {"a":{"x"}})
    with pytest.raises(ValueError, match="at least one"):
        bcubed({"a":set()}, {"a":{"x"}})


def test_multiple_sense_assignments_are_supported():
    gold = {"a":{"1"}, "b":{"1","2"}, "c":{"2"}}
    predicted = {"a":{"x"}, "b":{"x","y"}, "c":{"y"}}
    assert bcubed(gold, predicted)["f1"] == pytest.approx(1.0)


def test_fractional_sense_distributions():
    rows = tiny_usages()
    assignments = {("mouse","a"):{"1","2"}, ("mouse","b"):{"2"}}
    got = sense_distributions(rows, assignments)
    assert got["mouse"]["2000-2009"] == {"1":pytest.approx(.5), "2":pytest.approx(.5)}


def test_periods_order_numerically_not_alphabetically():
    rows = [replace(tiny_usages()[0], period_label="2000-2001"), replace(tiny_usages()[1], period_label="1880-1881")]
    assert ordered_periods(rows)["mouse"] == ["1880-1881", "2000-2001"]


def test_jsd_hand_computable_values_and_stability():
    assert jsd({"a":1.0},{"a":1.0}) == pytest.approx(0.0)
    assert jsd({"a":1.0},{"b":1.0}) == pytest.approx(1.0)
    assert np.isfinite(jsd({"a":1.0},{"a":0.5,"b":0.5}))
    with pytest.raises(ValueError, match="summing"):
        jsd({"a":.2},{"a":1.0})


def test_spearman_ranking():
    assert spearman([3,2,1],[30,20,10]) == pytest.approx(1.0)
    assert spearman([1,2,3],[30,20,10]) == pytest.approx(-1.0)


def test_temporal_predictions_ignore_year():
    rows = tiny_usages()
    labels = {u.key:{"1" if u.sentence_id=="a" else "2"} for u in rows}
    before = transition_scores(rows, labels)
    after = transition_scores([replace(u, year=1881-u.start*20) for u in rows], labels)
    assert before == after


def test_ranking_validator_checks_all_transitions_and_values():
    rows = tiny_usages()
    assignments = {u.key:{"1" if u.sentence_id=="a" else "2"} for u in rows}
    scores = transition_scores(rows, assignments)
    validate_rankings(rows, scores)
    with pytest.raises(ValueError, match="Transition mismatch"):
        validate_rankings(rows, [])
    scores[0]["score"] = float("nan")
    with pytest.raises(ValueError, match="Invalid JSD"):
        validate_rankings(rows, scores)


def test_evaluate_per_word_macro_and_dynamics():
    rows = tiny_usages()
    labels = {u.key:{str(i+1)} for i,u in enumerate(rows)}
    assert evaluate_assignments(rows, labels, labels)["macro"]["f1"] == pytest.approx(1)
    assert evaluate_dynamics(rows, labels, labels)["n_transitions"] == 1


def test_submission_exact_observed_schema_roundtrip(tmp_path):
    rows = tiny_usages()
    pred = {u.key:{str(i+3)} for i,u in enumerate(rows)}
    path = tmp_path / "submission.zip"
    write_subtask1(rows, pred, path, "SV")
    validate_subtask1(rows, path, "SV")
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == ["SV_subtask1.jsonl"]
        record = json.loads(z.read(z.namelist()[0]).splitlines()[0])
    assert set(record) == {"word","period_label","sentence_id","label"}
    assert record["label"] == [3]


def test_task2_submission_exact_observed_schema_roundtrip(tmp_path):
    rows = tiny_usages()
    pred = {u.key: i for i, u in enumerate(rows)}
    path = tmp_path / "task2_submission.zip"
    write_subtask2(rows, pred, path, "SV")
    validate_subtask2(rows, path, "SV")
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == ["SV_subtask2.jsonl"]
        record = json.loads(z.read(z.namelist()[0]).splitlines()[0])
    assert set(record) == {"word", "sentence_id", "label"}
    assert record["label"] == 0


def test_cli_processes_multiple_language_zip_members_separately(tmp_path):
    from semeval2027.cli import main
    archive = tmp_path / "multi.zip"
    payload = lambda word: json.dumps({"word":word,"sentence_id":"1","text":word+" in context","start":0,"end":len(word),"year":2000,"period_label":"2000-2001"}) + "\n"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("EN/usages.jsonl", payload("lead"))
        z.writestr("RU/usages.jsonl", payload("мир"))
    config = tmp_path / "tfidf.json"
    config.write_text(json.dumps({"encoder":"tfidf","language":"SV","features":"word","clusterer":"agglomerative","distance_threshold":.99,"multi_margin":0}))
    main(["predict","--input",str(archive),"--config",str(config),"--output",str(tmp_path/"all.zip"),
          "--rankings",str(tmp_path/"rankings.jsonl"),"--ranking-distance-threshold","0.5",
          "--ranking-multi-margin","0.0"])
    assert (tmp_path / "EN_subtask1.zip").exists()
    assert (tmp_path / "RU_subtask1.zip").exists()
    assert (tmp_path / "rankings.jsonl").exists()


def test_gold_loader_reads_only_subtask1_annotations(tmp_path):
    p = tmp_path / "gold.jsonl"
    p.write_text('{"word":"x","sentence_id":"1","label":[2,3]}\n')
    assert load_gold(p) == {("x","1"):{"2","3"}}

