"""Command line entry point: ``python -m hyperpilot.cli --help``.

The CLI is what CI runs, so every claim in the README can be reproduced with a
single copy-pasteable command.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import get_settings
from .data import DATASETS
from .models import PRIMARY_METRIC
from .optimize import compare_strategies, run_study
from .registry import Registry
from .search import STRATEGY_LABELS
from .spaces import MODEL_NAMES
from .store import get_store


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", default="breast_cancer", choices=sorted(DATASETS))
    parser.add_argument("--model", default="hist_gradient_boosting", choices=MODEL_NAMES)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-rows", type=int, default=12000, help="subsample cap for big datasets")
    parser.add_argument("--local-store", action="store_true", help="ignore MONGODB_URI")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hyperpilot", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one optimization study")
    _add_common(run)
    run.add_argument("--strategy", default="hybrid", choices=sorted(STRATEGY_LABELS))
    run.add_argument("--tag", action="append", default=[], dest="tags")
    run.add_argument("--notes", default="")
    run.add_argument("--promote", action="store_true", help="submit the winner to the registry gate")

    cmp_ = sub.add_parser("compare", help="run every strategy on one shared split")
    _add_common(cmp_)
    cmp_.add_argument(
        "--strategies",
        default="random,optuna,gemini,hybrid",
        help="comma-separated subset of: " + ",".join(sorted(STRATEGY_LABELS)),
    )

    promote = sub.add_parser("promote", help="re-run the gate for a saved study's best params")
    promote.add_argument("study_id")
    promote.add_argument("--force", action="store_true")
    promote.add_argument("--local-store", action="store_true")

    rollback = sub.add_parser("rollback", help="restore the previous champion")
    rollback.add_argument("key", help="registry key, e.g. adult__hist_gradient_boosting")
    rollback.add_argument("--to-version", default=None)
    rollback.add_argument("--local-store", action="store_true")

    sub.add_parser("champions", help="list registered champions")
    sub.add_parser("datasets", help="list available datasets")
    return parser


def _print_study(result) -> None:
    print(f"\nstudy      {result.study_id}")
    print(f"strategy   {result.strategy}  ({STRATEGY_LABELS.get(result.strategy, '')})")
    print(f"store      {result.backend}")
    print(f"duration   {result.duration_s}s over {result.n_trials} trials")
    if result.advisor_note:
        print(f"advisor    {result.advisor_note}")
    if result.best_trial is None:
        print("no trial completed successfully")
        return
    print(f"best cv    {PRIMARY_METRIC} = {result.best_score:.4f} (trial #{result.best_trial['trial_number']})")
    print(f"best params{json.dumps(result.best_params, indent=2, default=str)}")
    print(f"validation {json.dumps(result.val_metrics, indent=2)}")
    print(f"test       {json.dumps(result.test_metrics, indent=2)}")
    if result.advisor_stats:
        print(f"advisor    {json.dumps(result.advisor_stats, default=str)}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    settings = get_settings()
    store = get_store(settings, force_local=getattr(args, "local_store", False))

    if args.command == "datasets":
        for key, spec in DATASETS.items():
            flag = "offline" if spec["offline"] else "downloads from OpenML"
            print(f"{key:16s} {spec['label']}  [{flag}]")
        return 0

    if args.command == "champions":
        registry = Registry(settings=settings)
        keys = registry.keys()
        if not keys:
            print("no champions registered yet")
            return 0
        for key in keys:
            champ = registry.champion(key)
            if champ is None:
                print(f"{key}: versions on disk but no champion pointer")
                continue
            score = champ.get("val_metrics", {}).get(PRIMARY_METRIC)
            print(f"{key:40s} {champ['version']}  val_{PRIMARY_METRIC}={score:.4f}  study={champ.get('study_id')}")
        return 0

    if args.command == "rollback":
        decision = Registry(settings=settings).rollback(
            args.key, to_version=args.to_version, store=store, reason="CLI rollback."
        )
        print(f"{decision.action}: {decision.reason}")
        print(f"champion is now {decision.version}")
        return 0

    if args.command == "promote":
        best = store.best_trial(args.study_id)
        if best is None:
            print(f"no completed trials found for study {args.study_id!r}", file=sys.stderr)
            return 1
        decision = Registry(settings=settings).submit(
            dataset=best["dataset"],
            model=best["model"],
            params=best["params"],
            study_id=args.study_id,
            store=store,
            force=args.force,
        )
        print(f"{decision.action}: {decision.reason}")
        return 0 if decision.promoted else 2

    if args.command == "compare":
        strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
        results = compare_strategies(
            strategies=strategies,
            dataset=args.dataset,
            model=args.model,
            n_trials=args.trials,
            seed=args.seed,
            store=store,
            max_rows=args.max_rows,
        )
        baseline = results.get("random")
        target = baseline.best_score if baseline and baseline.best_score else None
        print(f"\n{'strategy':10s} {'best cv':>9s} {'val':>9s} {'test':>9s} {'to-baseline':>12s} {'secs':>7s}")
        for name, res in results.items():
            reached = res.trials_to_target(target) if target else None
            print(
                f"{name:10s} "
                f"{(res.best_score or float('nan')):9.4f} "
                f"{res.val_metrics.get(PRIMARY_METRIC, float('nan')):9.4f} "
                f"{res.test_metrics.get(PRIMARY_METRIC, float('nan')):9.4f} "
                f"{(str(reached) if reached else '-'):>12s} "
                f"{res.duration_s:7.1f}"
            )
        print(f"\n'to-baseline' = trials needed to match random search's best cv score ({target})")
        return 0

    result = run_study(
        dataset=args.dataset,
        model=args.model,
        strategy=args.strategy,
        n_trials=args.trials,
        folds=args.folds,
        seed=args.seed,
        store=store,
        tags=args.tags,
        notes=args.notes,
        max_rows=args.max_rows,
    )
    _print_study(result)

    if args.promote and result.best_trial is not None:
        decision = Registry(settings=settings).submit(
            dataset=args.dataset,
            model=args.model,
            params=result.best_params,
            study_id=result.study_id,
            store=store,
        )
        print(f"\nregistry   {decision.action}: {decision.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
