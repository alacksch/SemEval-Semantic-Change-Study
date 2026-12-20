"""Small command-line entry point for data-driven inference and evaluation."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from .clustering import (
    cluster_usages,
    load_or_extract_transformer_targets,
    load_or_extract_xl_lexeme_targets,
)
from .data import load_gold, load_usages, usage_members
from .experiment import evaluate_assignments, evaluate_dynamics, sweep_dev
from .submission import validate_rankings, validate_subtask1, write_rankings, write_subtask1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="semeval-subtask1")
    sub = parser.add_subparsers(dest="command", required=True)
    pred = sub.add_parser("predict", help="Generate the observed Subtask 1a upload format and local 1b scores")
    pred.add_argument("--input", required=True)
    pred.add_argument("--output", default=None, help="Output ZIP; multi-language inputs create one ZIP per language in this folder")
    pred.add_argument("--rankings", default="outputs/predictions/subtask1b_rankings.jsonl")
    pred.add_argument("--config", default=None)
    pred.add_argument("--language", default=None)
    pred.add_argument("--features", choices=["word", "char", "word_char"], default=None)
    pred.add_argument("--encoder", choices=["tfidf", "transformer", "xl-lexeme"], default=None)
    pred.add_argument("--model", default=None)
    pred.add_argument("--revision", default=None, help="Model repository revision (commit hash)")
    pred.add_argument("--clusterer", choices=["agglomerative", "kmeans"], default=None)
    pred.add_argument("--n-clusters", type=int, default=None, help="Used only with kmeans")
    pred.add_argument("--distance-threshold", type=float, default=None)
    pred.add_argument("--multi-margin", type=float, default=None)
    pred.add_argument("--ranking-distance-threshold", type=float, default=None,
                      help="Optional independent clustering threshold for local Subtask 1b rankings")
    pred.add_argument("--ranking-multi-margin", type=float, default=None,
                      help="Optional independent overlap margin for local Subtask 1b rankings")
    ev = sub.add_parser("evaluate", help="Evaluate unsupervised predictions on labeled dev data")
    ev.add_argument("--input", required=True)
    ev.add_argument("--gold", required=True)
    ev.add_argument("--features", choices=["word", "char", "word_char"], default="word")
    ev.add_argument("--distance-threshold", type=float, default=0.99)
    ev.add_argument("--multi-margin", type=float, default=0.0)
    ev.add_argument("--clusterer", choices=["agglomerative", "kmeans"], default="agglomerative")
    ev.add_argument("--n-clusters", type=int, default=4)
    sweep = sub.add_parser("sweep", help="Run a small dev-only unsupervised parameter sweep")
    sweep.add_argument("--input", required=True)
    sweep.add_argument("--gold", required=True)
    sweep.add_argument("--output", default="outputs/metrics/dev_sweep.json")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "predict":
        root = Path(__file__).resolve().parents[2]
        config_path = Path(args.config) if args.config else root / "configs/default.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        values = {"language": "SV", "encoder": "tfidf", "features": "word", "transformer_model": "intfloat/multilingual-e5-small",
                  "transformer_revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
                  "clusterer": "agglomerative", "n_clusters": 4, "distance_threshold": 0.99, "multi_margin": 0.0}
        values.update(config)
        for key in ("language", "encoder", "features", "clusterer", "n_clusters", "distance_threshold", "multi_margin"):
            override = args.language if key == "language" else getattr(args, key, None)
            if override is not None:
                values[key] = override
        if args.model is not None:
            values["transformer_model"] = args.model
        elif values["encoder"] == "xl-lexeme" and os.environ.get("SEMEVAL_MODEL"):
            values["transformer_model"] = os.environ["SEMEVAL_MODEL"]
        if args.revision is not None:
            values["transformer_revision"] = args.revision
        elif os.environ.get("SEMEVAL_MODEL_REVISION"):
            values["transformer_revision"] = os.environ["SEMEVAL_MODEL_REVISION"]
        if values["encoder"] == "xl-lexeme":
            configured_model = Path(values["transformer_model"])
            if not configured_model.is_absolute() and (root / configured_model).exists():
                values["transformer_model"] = str((root / configured_model).resolve())
        if values["encoder"] in {"transformer", "xl-lexeme"}:
            os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
        members = usage_members(args.input)
        output_arg = Path(args.output) if args.output else root / "outputs/predictions/SV_subtask1.zip"
        rankings = []
        for member in members:
            language = member.split("/")[0].upper() if "/" in member and member.split("/")[0].upper() in {"EN","SV","IT","ES","NL","RU"} else values["language"].upper()
            usages = load_usages(args.input, member=member)
            if values["encoder"] == "transformer":
                embeddings = load_or_extract_transformer_targets(
                    usages, root / "outputs/cache/embeddings", values["transformer_model"],
                    revision=values["transformer_revision"],
                )
            elif values["encoder"] == "xl-lexeme":
                embeddings = load_or_extract_xl_lexeme_targets(
                    usages, root / "outputs/cache/embeddings", values["transformer_model"],
                    revision=values.get("transformer_revision") or None,
                )
            else:
                embeddings = None
            predictions = cluster_usages(usages, values["features"], values["distance_threshold"], values["multi_margin"],
                                         embeddings, values["clusterer"], values["n_clusters"])
            target = output_arg if len(members) == 1 else output_arg.parent / f"{language}_subtask1.zip"
            write_subtask1(usages, predictions, target, language)
            validate_subtask1(usages, target, language)
            from .metrics import transition_scores
            if args.ranking_distance_threshold is not None or args.ranking_multi_margin is not None:
                ranking_predictions = cluster_usages(
                    usages,
                    values["features"],
                    args.ranking_distance_threshold if args.ranking_distance_threshold is not None
                    else values["distance_threshold"],
                    args.ranking_multi_margin if args.ranking_multi_margin is not None
                    else values["multi_margin"],
                    embeddings,
                    values["clusterer"],
                    values["n_clusters"],
                )
            else:
                ranking_predictions = predictions
            language_scores = transition_scores(usages, ranking_predictions)
            for row in language_scores:
                row["language"] = language
                rankings.append(row)
            validate_rankings(usages, language_scores)
            logging.info("Wrote %d assignments for %s from %d usages to %s", len(predictions), language, len(usages), target)
        write_rankings(rankings, args.rankings)
    elif args.command == "evaluate":
        usages, gold = load_usages(args.input), load_gold(args.gold)
        predictions = cluster_usages(usages, args.features, args.distance_threshold, args.multi_margin,
                                     method=args.clusterer, n_clusters=args.n_clusters)
        print(json.dumps({"subtask1a": evaluate_assignments(usages, gold, predictions),
                          "subtask1b": {k:v for k,v in evaluate_dynamics(usages, gold, predictions).items() if k != "predicted" and k != "gold"}},
                         indent=2, ensure_ascii=False))
    elif args.command == "sweep":
        usages, gold = load_usages(args.input), load_gold(args.gold)
        rows = sweep_dev(usages, gold)
        target = Path(args.output); target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(rows[:5], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
