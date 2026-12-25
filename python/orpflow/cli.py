"""Command line entry point: ``python -m orpflow.cli <command>``."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from orpflow.config import ROOT, sample
from orpflow.data.ingest import KINDS, ingest

RESULTS = ROOT / "reports" / "research"


def cmd_ingest(args: argparse.Namespace) -> int:
    s = sample()
    days = s.days[: args.days] if args.days else s.days
    # Largest archives first, so that one big file is never left running alone at the end.
    jobs = [(k, sym, d) for k in KINDS for d in reversed(days) for sym in args.symbols]
    failed = 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(ingest, *job): job for job in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            kind, sym, day = futures[fut]
            try:
                print(f"[{i}/{len(jobs)}] {sym} {day} {kind} {fut.result()}", flush=True)
            except Exception as e:  # one bad archive must not hide the state of the others
                failed += 1
                print(f"[{i}/{len(jobs)}] FAILED {sym} {day} {kind}: {e}", flush=True)
    return 1 if failed else 0


def _fingerprint() -> str:
    """Hash of everything that defines the frozen model and the study parameters."""
    files = [ROOT / "config" / "study.toml", ROOT / "config" / "sample.toml"]
    files += sorted((ROOT / "config" / "alpha").glob("*.json"))
    digest = hashlib.sha256()
    for f in files:
        digest.update(f.name.encode() + f.read_bytes())
    return digest.hexdigest()[:16]


def cmd_freeze(args: argparse.Namespace) -> int:
    from orpflow.studies.suite import freeze

    if (RESULTS / "holdout.json").exists() and not args.again:
        print("The holdout has been opened with the current model. Pass --again to replace it.")
        return 1
    freeze()
    print(f"frozen: {_fingerprint()}")
    return 0


def cmd_study(args: argparse.Namespace) -> int:
    from orpflow.studies.suite import evaluate

    out = RESULTS / f"{args.split}.json"
    if args.split == "holdout" and out.exists() and not args.again:
        print(f"{out} exists. The holdout is meant to be used once; pass --again to repeat it.")
        return 1
    results = evaluate(args.split)
    if args.split == "holdout":
        results["frozen"] = _fingerprint()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {out}")
    return 0


def cmd_panel(args: argparse.Namespace) -> int:
    from orpflow.factors.panel import refresh

    print(refresh(args.last_month, args.workers))
    return 0


def cmd_fundamentals(_: argparse.Namespace) -> int:
    from orpflow.factors.fundamentals import refresh

    print(f"{refresh()} daily values")
    return 0


def cmd_factors(args: argparse.Namespace) -> int:
    from orpflow.factors.suite import evaluate

    out = RESULTS / f"factors_{args.split}.json"
    if args.split == "holdout" and out.exists() and not args.again:
        print(f"{out} exists. The holdout is meant to be used once; pass --again to repeat it.")
        return 1
    out.write_text(json.dumps(evaluate(args.split)) + "\n")
    print(f"wrote {out}")
    return 0


def cmd_trials(_: argparse.Namespace) -> int:
    from orpflow.factors import trials

    trials.write()
    print(f"wrote {trials.TABLE}")
    return 0


def cmd_evidence(_: argparse.Namespace) -> int:
    from orpflow.factors import evidence

    out = RESULTS / "factors_evidence.json"
    out.write_text(json.dumps(evidence.evaluate()) + "\n")
    print(f"wrote {out}")
    return 0


def cmd_bias(_: argparse.Namespace) -> int:
    from orpflow.factors import bias

    out = RESULTS / "factors_bias.json"
    out.write_text(json.dumps(bias.evaluate()) + "\n")
    print(f"wrote {out}")
    return 0


def cmd_books(args: argparse.Namespace) -> int:
    from orpflow.factors import books

    if not books.ORDERS.exists():
        print(f"orders of the last month of the study: {books.write_orders()}")
    print(books.night(args.minutes))
    return 0


def cmd_costs(_: argparse.Namespace) -> int:
    from orpflow.factors import books

    found = books.compare()
    out = RESULTS / "factors_costs.json"
    out.write_text(json.dumps(found) + "\n")
    for label, v in found["versions"].items():
        for capital, x in v["all"].items():
            print(
                f"{label}, ${int(capital):,}: books {x['books']:.2f} bps, model {x['model']:.2f},"
                f" fee included {x['ratio']:.3f} times the model"
            )
    print(f"cost_scale = {found['cost_scale']} from {', '.join(found['nights'])}")
    return 0


def cmd_bybit(_: argparse.Namespace) -> int:
    from datetime import date

    from orpflow.factors import bybit
    from orpflow.factors.study import CONFIG, Study

    out = RESULTS / "factors_bybit.json"
    if out.exists():
        print(f"{out} exists. This test was planned to be run once.")
        return 1
    last = date.fromisoformat(CONFIG["sample"]["holdout_last"])
    print(f"{bybit.refresh(Study(last))} days of trades")
    out.write_text(json.dumps(bybit.run(last)) + "\n")
    print(f"wrote {out}")
    return 0


def cmd_follow(_: argparse.Namespace) -> int:
    from orpflow.factors.suite import follow

    found = follow()
    if not found["strategies"]:
        print(f"The panel ends on {found['last']}. Run `orpflow panel --last-month` first.")
        return 1
    (RESULTS / "factors_forward.json").write_text(json.dumps(found) + "\n")
    print(f"{found['first']} to {found['last']}, yearly return above Treasury bills [95%]")
    for name, s in (found["strategies"] | found["watched"]).items():
        a = s["above_bills"]
        print(
            f"{name}: {a['mean']:+.1%} [{a['lo']:+.1%}, {a['hi']:+.1%}], Sharpe {a['sharpe']:.2f}"
        )
    for name, s in found["strategies"].items():
        d = s["decision"]
        print(f"DECISION {name}: {d['state']}, {d['day']}: {d['why']}")
    for name, moved in found["changed_bps"].items():
        if moved > 0.011:
            print(f"WARNING {name}: a day already published has changed by {moved} basis points")
    for name, moves in found["to_check"].items():
        print(
            f"CHECK {name}: new, and moves {moves} times as much on weekends. If it is not a coin,"
        )
        print("  add it to `exclude` in config/factors.toml and run this again.")
    return 0


def cmd_report(_: argparse.Namespace) -> int:
    from orpflow.studies.report import write

    write()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="orpflow")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("ingest", help="download, verify and convert the research sample")
    q.add_argument("--symbols", nargs="+", default=list(sample().symbols))
    q.add_argument("--days", type=int, default=0, help="only the first N sample days")
    q.add_argument("--workers", type=int, default=3)
    q.set_defaults(run=cmd_ingest)
    q = sub.add_parser("study", help="run the published studies on one split")
    q.add_argument("--split", choices=("dev", "holdout"), default="dev")
    q.add_argument("--again", action="store_true", help="overwrite an existing holdout result")
    q.set_defaults(run=cmd_study)
    q = sub.add_parser("freeze", help="fit the traded model on all development days")
    q.add_argument("--again", action="store_true", help="replace a model already evaluated")
    q.set_defaults(run=cmd_freeze)
    q = sub.add_parser("panel", help="download bars and funding of every perpetual, by day")
    q.add_argument("--last-month", default="2026-11", help="YYYY-MM")
    q.add_argument("--workers", type=int, default=3)
    q.set_defaults(run=cmd_panel)
    q = sub.add_parser("fundamentals", help="download the supply and fees of the coins")
    q.set_defaults(run=cmd_fundamentals)
    q = sub.add_parser("factors", help="run the factor study on one split")
    q.add_argument("--split", choices=("dev", "holdout"), default="dev")
    q.add_argument("--again", action="store_true", help="overwrite an existing holdout result")
    q.set_defaults(run=cmd_factors)
    q = sub.add_parser("trials", help="repeat the whole search of the factor study")
    q.set_defaults(run=cmd_trials)
    q = sub.add_parser("evidence", help="try to break the result of the factor study")
    q.set_defaults(run=cmd_evidence)
    q = sub.add_parser("bias", help="run the factor study with the usual mistakes, on purpose")
    q.set_defaults(run=cmd_bias)
    q = sub.add_parser("follow", help="judge the named strategies on the months since the study")
    q.set_defaults(run=cmd_follow)
    q = sub.add_parser("books", help="record live books in the hour in which the study trades")
    q.add_argument("--minutes", type=int, default=60)
    q.set_defaults(run=cmd_books)
    q = sub.add_parser("costs", help="price the orders of the study with the recorded books")
    q.set_defaults(run=cmd_costs)
    q = sub.add_parser("bybit", help="buying pressure from the trades of another exchange, once")
    q.set_defaults(run=cmd_bybit)
    q = sub.add_parser("report", help="refresh the tables and figures in the documentation")
    q.set_defaults(run=cmd_report)
    args = p.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
