"""Evidence collector for the lowlight-prior-art skill. No API key required."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import mean

import requests

CACHE = Path(__file__).resolve().parents[1] / "results/search.json"
SEEDS = ("Multinex", "Retinexformer", "low light image enhancement overexposure",
         "gamut image enhancement")
# Treat a hit as a lead, not as a verdict about a method.
LEADS = [
    (r"over.?expos|highlight", "auto-knee curve"),
    (r"gamut|saturation", "saturation rectification low light"),
    (r"luminance|illumination", "lightweight YUV low light"),
]


def abstract(index):
    positions = [(pos, word) for word, indices in (index or {}).items() for pos in indices]
    return " ".join(word for _, word in sorted(positions))


def collect(state, term, reason):
    for mode in ("title", "fulltext"):
        params = {"select": "id,title,publication_year,doi,abstract_inverted_index",
                  "per_page": 6}
        if mode == "title":
            params["filter"] = "title.search:" + term
        else:
            params["search"] = term
        record = {"term": term, "mode": mode, "reason": reason}
        state["queries"].append(record)
        try:
            response = requests.get("https://api.openalex.org/works", params=params, timeout=20)
            response.raise_for_status()
            hits = response.json()["results"]
        except requests.RequestException as exc:
            record["error"] = str(exc)
            print(f"FAILED: {term}: {exc}")
            return
        record["ids"] = []
        readable = 0
        for item in hits:
            doi = (item["doi"] or "").lower()
            key = doi or item["id"]
            summary = abstract(item["abstract_inverted_index"])
            readable += bool(summary)
            record["ids"].append(key)
            if key not in state["papers"] or summary:
                state["papers"][key] = dict(title=item["title"], year=item["publication_year"],
                                            url=item["id"], abstract=summary)
        print(f"{mode:8} | {len(hits)} hits, {readable} abstracts | {term}")
        if readable:
            break


def check(state, path):
    links = set(re.findall(r"https://doi\.org/[^)\s]+", path.read_text(encoding="utf-8").lower()))
    unknown = links.difference(state["papers"])
    print(f"DOIs in review: {len(links)} | found in this run: {len(links) - len(unknown)}")
    if unknown or not links:
        raise SystemExit(f"Check citations: {sorted(unknown) or 'no DOI links'}")


def assess(path):
    """Rank tested branches without trading dark-scene fidelity for highlight gains."""
    with path.open(encoding="utf-8", newline="") as handle:
        scores = {}
        for row in csv.DictReader(handle):
            key = row["profile"], row["scene"]
            scores.setdefault(row["method"], {})[key] = float(row["psnr_db"]), float(row["ssim"])
    baseline = scores["nano"]
    dark = [k for k in baseline if k[0] == "dark"]
    mixed = [k for k in baseline if k[0] != "dark"]
    if not dark or not mixed:
        raise ValueError("Both dark and mixed lighting controls are needed")
    lines = ["| 分支 | 非均匀光 ΔPSNR (dB) | 非均匀光 ΔSSIM | 均匀暗光最差 ΔSSIM | 判断 |",
             "|---|---:|---:|---:|---|"]
    accepted = []
    for name, group in scores.items():
        if name in ("nano", "input"):
            continue
        if group.keys() != baseline.keys():
            raise ValueError(f"Unpaired samples for {name}")
        psnr, ssim = (mean(group[k][i] - baseline[k][i] for k in mixed) for i in (0, 1))
        worst = min(group[k][1] - baseline[k][1] for k in dark)
        if worst < 0:
            decision = "暗光回退"
        elif psnr <= 0 or ssim <= 0:
            decision = "两项未同时提高"
        else:
            decision = "保留"
            accepted.append((psnr, name))
        lines.append(f"| {name} | {psnr:+.3f} | {ssim:+.4f} | {worst:+.4f} | {decision} |")
    winner = max(accepted)[1] if accepted else "nano"
    lines.extend(["", f"按非均匀光平均 PSNR 增益排序，优先检查 **{winner}**。"])
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terms", nargs="*", help="Append focused queries to the local evidence")
    parser.add_argument("--check", type=Path, help="Compare DOI links with this search")
    parser.add_argument("--assess", type=Path, help="Rank paired trials and print a Markdown table")
    args = parser.parse_args()
    if args.assess:
        assess(args.assess)
        return
    if args.check:
        if not CACHE.exists():
            parser.error("Run the search before checking citations.")
        check(json.loads(CACHE.read_text(encoding="utf-8")), args.check)
        return
    state = {"queries": [], "papers": {}}
    if args.terms and CACHE.exists():
        state = json.loads(CACHE.read_text(encoding="utf-8"))
    for term in args.terms or SEEDS:
        collect(state, term, "follow-up" if args.terms else "seed")
    if not args.terms:
        for pattern, term in LEADS:
            match = next((url for url, paper in state["papers"].items()
                          if re.search(pattern, paper["abstract"], re.I)), None)
            if match:
                collect(state, term, f"{pattern} in {match}")
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(state['papers'])} unique records -> results/search.json")
    if any("error" in q for q in state["queries"]):
        raise SystemExit("Partial evidence: check failed queries before drawing conclusions.")


if __name__ == "__main__":
    main()
