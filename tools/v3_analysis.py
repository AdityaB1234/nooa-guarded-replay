import argparse
import csv
import json
import math
from pathlib import Path
import random
import statistics

SEED = 5832030
RESAMPLES = 10000
SERIES = ["#257de0", "#f47230", "#00b894"]  
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"
CRITICAL = "#dc3c3d"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def bootstrap(groups, statistic, rng):
    estimates = []
    for _ in range(RESAMPLES):
        value = statistic([groups[rng.randrange(len(groups))] for _ in groups])
        if value is not None:
            estimates.append(value)
    return (percentile(estimates, .025), percentile(estimates, .975)) if estimates else (None, None)


def ratio(numerator, denominator):
    def statistic(clusters):
        bottom = sum(denominator(c) for c in clusters)
        return sum(numerator(c) for c in clusters) / bottom if bottom else None
    return statistic


def clopper_pearson_upper(successes, trials, alpha=0.05):
    if trials == 0:
        return None
    if successes >= trials:
        return 1.0
    def cdf(p):
        return sum(math.comb(trials, k) * p**k * (1 - p)**(trials - k) for k in range(successes + 1))
    low, high = successes / trials, 1.0
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if cdf(middle) > alpha else (low, middle)
    return high


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)



def offline_tables(offline, rng):
    policies = list(offline[0]["policies"]) if offline else []
    clusters = {}
    for row in offline:
        clusters.setdefault((row["family"], row["repeat"]), []).append(row)
    tables, families = [], sorted({key[0] for key in clusters})
    for scope in ["all"] + families:
        groups = [rows for key, rows in sorted(clusters.items()) if scope in ("all", key[0])]
        for policy in policies:
            acc = lambda rows: sum(r["policies"][policy]["accepted"] for r in rows)
            wrong = lambda rows: sum(r["policies"][policy]["accepted_wrong"] for r in rows)
            correct = lambda rows: sum(r["policies"][policy]["accepted_correct"] for r in rows)
            flat = [r for g in groups for r in g]
            coverage_ci = bootstrap(groups, ratio(acc, len), rng)
            accepted = acc(flat)
            wrong_ci = bootstrap(groups, ratio(wrong, acc), rng) if wrong(flat) else (None, None)
            accepting = [g for g in groups if acc(g)]
            bad = sum(1 for g in accepting if wrong(g))
            tables.append({
                "scope": scope, "policy": policy, "programs": len(groups), "attempted": len(flat),
                "accepted": accepted, "accepted_correct": correct(flat), "accepted_wrong": wrong(flat),
                "coverage": round(accepted / len(flat), 4) if flat else None,
                "coverage_ci_low": rounded(coverage_ci[0]), "coverage_ci_high": rounded(coverage_ci[1]),
                "wrong_per_accepted": round(wrong(flat) / accepted, 4) if accepted else None,
                "wrong_per_accepted_ci_low": rounded(wrong_ci[0]), "wrong_per_accepted_ci_high": rounded(wrong_ci[1]),
                "programs_accepting": len(accepting), "programs_with_any_wrong": bad,
                "program_wrong_rate_upper95": rounded(clopper_pearson_upper(bad, len(accepting))),
            })
    return policies, tables


def rounded(value, digits=4):
    return None if value is None else round(value, digits)


def category_table(offline):
    rows = {}
    for row in offline:
        for policy, decision in row["policies"].items():
            key = (row["family"], row["category"], policy)
            entry = rows.setdefault(key, {"family": row["family"], "category": row["category"], "policy": policy,
                                          "targeted_regression": row["category"] == "float_boundary",
                                          "attempted": 0, "accepted": 0, "accepted_wrong": 0})
            entry["attempted"] += 1
            entry["accepted"] += bool(decision["accepted"])
            entry["accepted_wrong"] += bool(decision["accepted_wrong"])
    return [rows[key] for key in sorted(rows)]



def guarded_route(arm):
    if arm.get("route") == "replay":
        return "warm_hit"
    reasons = [e.get("reason") for e in arm.get("events", []) if e.get("route") == "fallback"]
    return f"fallback:{reasons[-1]}" if reasons else "fallback:unknown"


def live_tables(live, rng):
    families = sorted({row["family"] for row in live})
    arms_table, paired_table, routes = [], [], {}
    for scope in ["all"] + families:
        rows = [r for r in live if scope in ("all", r["family"])]
        for arm in ("plain", "guarded"):
            values = [r[arm] for r in rows]
            seconds = [v["seconds"] for v in values]
            tokens = [v["total_tokens"] for v in values]
            arms_table.append({
                "scope": scope, "arm": arm, "cases": len(values),
                "correct": sum(v["correct"] for v in values),
                "errors": sum(v["error_type"] is not None for v in values),
                "warm_hits": sum(v.get("route") == "replay" for v in values),
                "model_requests": sum(v["llm_requests"] for v in values),
                "total_tokens": sum(tokens) if all(t is not None for t in tokens) else None,
                "median_seconds": rounded(statistics.median(seconds), 3),
                "p95_seconds": rounded(percentile(seconds, .95), 3),
                "total_seconds": rounded(sum(seconds), 1)})
        strata = {f: [r for r in rows if r["family"] == f] for f in families if scope in ("all", f)}
        for metric, key in (("model_requests", "llm_requests"), ("total_tokens", "total_tokens"), ("seconds", "seconds")):
            diffs = {f: [(r["plain"][key] or 0) - (r["guarded"][key] or 0) for r in rs] for f, rs in strata.items()}
            mean = statistics.mean([d for ds in diffs.values() for d in ds])
            estimates = []
            for _ in range(RESAMPLES):
                sample = [ds[rng.randrange(len(ds))] for ds in diffs.values() for _ in ds]
                estimates.append(statistics.mean(sample))
            paired_table.append({"scope": scope, "metric": metric, "cases": sum(map(len, diffs.values())),
                                 "mean_saving_per_call": rounded(mean, 3),
                                 "ci_low": rounded(percentile(estimates, .025), 3),
                                 "ci_high": rounded(percentile(estimates, .975), 3)})
    for row in live:
        route = guarded_route(row["guarded"])
        routes.setdefault((row["family"], route), {"family": row["family"], "route": route, "cases": 0, "correct": 0})
        routes[(row["family"], route)]["cases"] += 1
        routes[(row["family"], route)]["correct"] += bool(row["guarded"]["correct"])
    return arms_table, paired_table, sorted(routes.values(), key=lambda r: (r["family"], r["route"]))


def latency_table(live):
    groups = {"plain": [r["plain"]["seconds"] for r in live],
              "guarded warm hit": [r["guarded"]["seconds"] for r in live if r["guarded"].get("route") == "replay"],
              "guarded fallback": [r["guarded"]["seconds"] for r in live if r["guarded"].get("route") != "replay"]}
    table = [{"group": name, "calls": len(v), "min": rounded(min(v), 3) if v else None,
              "p25": rounded(percentile(v, .25), 3), "median": rounded(percentile(v, .5), 3),
              "p75": rounded(percentile(v, .75), 3), "p95": rounded(percentile(v, .95), 3),
              "max": rounded(max(v), 3) if v else None} for name, v in groups.items()]
    return groups, table


def break_even(live, captures):
    table = []
    families = sorted({row["family"] for row in live})
    first = {c["family"]: c for c in captures if c.get("repeat") == 1}
    for scope in families + ["all"]:
        rows = [r for r in live if scope in ("all", r["family"])]
        caps = [first[f] for f in (families if scope == "all" else [scope]) if f in first]
        record = {"scope": scope, "calls": len(rows)}
        for metric, key in (("model_requests", "llm_requests"), ("total_tokens", "total_tokens"), ("seconds", "seconds")):
            capture_cost = sum((c[key] or 0) for c in caps)
            plain_mean = statistics.mean([(r["plain"][key] or 0) for r in rows])
            extra = capture_cost - len(caps) * plain_mean
            saving = statistics.mean([(r["plain"][key] or 0) - (r["guarded"][key] or 0) for r in rows])
            record[f"{metric}_capture_cost"] = rounded(capture_cost, 3)
            record[f"{metric}_extra_over_plain"] = rounded(extra, 3)
            record[f"{metric}_mean_saving_per_call"] = rounded(saving, 3)
            record[f"{metric}_break_even_calls"] = (0 if extra <= 0 and saving > 0 else
                                                    rounded(extra / saving, 2) if saving > 0 else None)
        table.append(record)
    return table



def figures(out, policies, offline_rows, latency_groups, live, captures):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except ImportError:
        return ["matplotlib not installed: figures skipped (run with `uv run --with matplotlib`)"]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
                         "ytick.color": TEXT_2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False})
    notes = []

    rows = [r for r in offline_rows if r["scope"] == "all"]
    if rows:
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 0.45 * len(rows) + 1.4), sharey=True)
        names = [r["policy"] for r in rows][::-1]
        cov = [r["coverage"] * 100 for r in rows][::-1]
        err = [[(r["coverage"] - r["coverage_ci_low"]) * 100 for r in rows][::-1],
               [(r["coverage_ci_high"] - r["coverage"]) * 100 for r in rows][::-1]]
        left.barh(names, cov, color=SERIES[0], height=0.55, xerr=err, error_kw={"ecolor": TEXT_2, "lw": 1, "capsize": 2})
        left.set_xlabel("replay coverage, % of offline attempts (95% CI by program)")
        left.set_xlim(0, 100)
        wrong = [r["accepted_wrong"] for r in rows][::-1]
        right.barh(names, wrong, color=[CRITICAL if w else GRID for w in wrong], height=0.55)
        for y, w in enumerate(wrong):
            right.text(w, y, f" {w}", va="center", color=TEXT, fontsize=8)
        right.set_xlabel("accepted wrong answers (count)")
        for axis in (left, right):
            axis.grid(axis="x", color=GRID, lw=0.6)
            axis.set_axisbelow(True)
        fig.suptitle("Offline replay coverage and accepted wrong answers by admission policy", x=0.02, ha="left", fontsize=10)
        fig.text(0.02, 0.005, f"{rows[0]['attempted']} attempts per policy; one shared execution per (case, capture).",
                 color=TEXT_2, fontsize=7)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out/"offline_policies.png", dpi=200)
        plt.close(fig)

    if live:
        labels = [k for k, v in latency_groups.items() if v]
        fig, axis = plt.subplots(figsize=(6.4, 2.6))
        parts = axis.boxplot([latency_groups[k] for k in labels], orientation="horizontal", widths=0.5, patch_artist=True,
                             showfliers=False, medianprops={"color": TEXT, "lw": 1.5})
        for patch, color in zip(parts["boxes"], SERIES):
            patch.set_facecolor(color)
            patch.set_alpha(0.25)
            patch.set_edgecolor(color)
        for i, (k, color) in enumerate(zip(labels, SERIES), start=1):
            values = latency_groups[k]
            jitter = [i + ((j * 37) % 11 - 5) / 40 for j in range(len(values))]
            axis.scatter(values, jitter, s=10, color=color, edgecolors="white", linewidths=0.5, zorder=3)
        axis.set_yticks(range(1, len(labels) + 1), [f"{k} (n={len(latency_groups[k])})" for k in labels])
        axis.set_xscale("log")
        everything = [v for k in labels for v in latency_groups[k]]
        ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if min(everything) / 2 <= t <= max(everything) * 2]
        axis.set_xticks(ticks, [f"{t:g}" for t in ticks])
        axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axis.set_xlabel("method-call latency, seconds (log scale)")
        axis.grid(axis="x", color=GRID, lw=0.6)
        axis.set_title("Live method-call latency by route", loc="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(out/"latency.png", dpi=200)
        plt.close(fig)

        first = {c["family"]: c for c in captures if c.get("repeat") == 1}
        fig, axis = plt.subplots(figsize=(6.4, 3.0))
        plain, guarded = [0], [sum(c["llm_requests"] for c in first.values())]
        for r in live:
            plain.append(plain[-1] + r["plain"]["llm_requests"])
            guarded.append(guarded[-1] + r["guarded"]["llm_requests"])
        calls = list(range(len(plain)))
        axis.plot(calls, plain, color=SERIES[0], lw=2)
        axis.plot(calls, guarded, color=SERIES[1], lw=2)
        axis.text(calls[-1], plain[-1], "  plain NOOA", color=TEXT, va="center", fontsize=8)
        axis.text(calls[-1], guarded[-1], "  guarded (incl. capture)", color=TEXT, va="center", fontsize=8)
        axis.set_xlim(0, calls[-1] * 1.32)
        axis.set_xlabel("live method calls, in run order")
        axis.set_ylabel("cumulative model requests")
        axis.grid(color=GRID, lw=0.6)
        axis.set_title("Cumulative model requests: plain vs guarded with capture cost", loc="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(out/"cumulative_requests.png", dpi=200)
        plt.close(fig)
    return notes



def check_against_summary(summary, policies, offline_tables_rows, live_arms):
    names = {"narrow": "narrow", "lineage": "lineage"}
    for row in (r for r in offline_tables_rows if r["scope"] == "all"):
        reported = summary.get("offline", {}).get(names.get(row["policy"], row["policy"]))
        if reported is None:
            continue
        for field in ("accepted", "accepted_correct", "accepted_wrong", "attempted"):
            if reported.get(field) != row[field]:
                raise SystemExit(f"offline {row['policy']}.{field}: recomputed {row[field]}, summary {reported.get(field)}")
    for row in (r for r in live_arms if r["scope"] == "all"):
        reported = summary.get("live", {}).get(row["arm"], {})
        for field in ("cases", "correct", "errors", "model_requests", "total_tokens"):
            if field in reported and reported[field] != row[field]:
                raise SystemExit(f"live {row['arm']}.{field}: recomputed {row[field]}, summary {reported[field]}")


def main(run, out, offline_only=False):
    rng = random.Random(SEED)
    offline = read_jsonl(run/"offline.jsonl")
    live = [] if offline_only else read_jsonl(run/"live.jsonl")
    captures = read_jsonl(run/"captures.jsonl")
    policies, offline_rows = offline_tables(offline, rng)
    live_arms, paired, routes = live_tables(live, rng) if live else ([], [], [])
    latency_groups, latency = latency_table(live) if live else ({}, [])
    breakeven = break_even(live, captures) if live else []
    if (run/"summary.json").exists():
        check_against_summary(json.loads((run/"summary.json").read_text()), policies, offline_rows, live_arms)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"offline_policies": offline_rows, "offline_categories": category_table(offline), "live_arms": live_arms, "live_paired_savings": paired,
              "live_guarded_routes": routes, "latency": latency, "break_even": breakeven}
    for name, rows in tables.items():
        write_csv(out/f"{name}.csv", rows)
    notes = figures(out, policies, offline_rows, latency_groups, live, captures)
    (out/"analysis.json").write_text(json.dumps({
        "run": run.name, "seed": SEED, "resamples": RESAMPLES, "notes": notes + [
            "Offline CIs resample captured programs (family x capture); per-family offline CIs rest on 3 programs.",
            "When an arm accepted no wrong answer, no bootstrap interval is given; program_wrong_rate_upper95 is the exact"
            " one-sided 95% Clopper-Pearson bound on the share of accepting programs that produce any wrong answer.",
            "Live paired CIs resample cases within family; all guarded calls use the capture-1 program of each family.",
            "Break-even = (capture cost - one plain call) / mean (plain - guarded) saving per later call; capture 1 only."],
        **tables}, indent=1) + "\n")
    for row in (r for r in offline_rows if r["scope"] == "all"):
        print(f"offline {row['policy']:<16} coverage {row['coverage']:.3f} [{row['coverage_ci_low']}, {row['coverage_ci_high']}]"
              f"  wrong {row['accepted_wrong']}")
    for row in (r for r in paired if r["scope"] == "all"):
        print(f"live saving/call {row['metric']:<15} {row['mean_saving_per_call']} [{row['ci_low']}, {row['ci_high']}]")
    for row in (r for r in breakeven if r["scope"] == "all"):
        print(f"break-even calls: requests {row['model_requests_break_even_calls']}, tokens {row['total_tokens_break_even_calls']},"
              f" seconds {row['seconds_break_even_calls']}")
    for note in notes:
        print(note)
    print(f"Wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, help="default: <run>/analysis")
    parser.add_argument("--offline-only", action="store_true",
                        help="ignore live.jsonl (e.g. a run whose live phase was stopped)")
    args = parser.parse_args()
    run = args.run.resolve()
    main(run, (args.out or run/"analysis").resolve(), args.offline_only)
