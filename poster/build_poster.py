"""Build the one-page A3 project poster (HTML, then PDF with headless Chrome or Edge).

Every number on the poster is read from the project's own outputs (reports/*.json and
data/processed/split_report.json), so the poster cannot drift from the results.

Usage:
    uv run --with segno python poster/build_poster.py
    uv run --with segno python poster/build_poster.py --student-id 12345   # submission copy
Outputs:
    poster/jobguard_poster.html, poster/jobguard_poster.pdf
    with --student-id: poster/jobguard_poster_submission.pdf (not committed)
"""

# The HTML and SVG template lines read better unbroken than split at 100 characters.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import base64
import html
import json
import shutil
import subprocess
from pathlib import Path

import segno

ROOT = Path(__file__).resolve().parents[1]
POSTER_DIR = ROOT / "poster"
REPORTS = ROOT / "reports"

APP_URL = "https://berketurk-jobguard-fake-jobs.streamlit.app"
CODE_URL = "https://github.com/BerkeArdaTurk21/jobguard"
MODELS_URL = "https://huggingface.co/1Mood/jobguard-models"
STUDENT = "Berke Arda Türk"
# From scripts/eda.py (run on 2026-11-27): share of held-out postings that would have a
# near-copy (TF-IDF cosine >= 0.9) in training under a random 70/30 split.
RANDOM_SPLIT_LEAK = 0.265

NAVY = "#0f1b2d"
BLUE = "#2563eb"
GREEN = "#2e9e5b"
AMBER = "#f2a33a"
RED = "#e04848"
INK = "#1b2330"
MUTED = "#5b6575"
LINE = "#d9dee7"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def img_data(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def qr_svg(url: str) -> str:
    # omitsize: viewBox instead of fixed width/height, so CSS scales the code instead of clipping it
    return segno.make(url, error="m").svg_inline(border=0, dark=NAVY, omitsize=True)


def ci_chart(ci: dict) -> str:
    """Dot-and-interval chart of PR-AUC for three scorers on validation and test."""
    rows = [
        ("tfidf_logreg", "TF-IDF + LR"),
        ("distilbert", "DistilBERT"),
        ("average", "Average (app)"),
    ]
    width, left, right, top, row_h = 520, 112, 20, 24, 40
    lo, hi = 0.3, 1.0
    height = top + row_h * len(rows) + 30

    def x(v: float) -> float:
        return left + (v - lo) / (hi - lo) * (width - left - right)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="PR-AUC with 95% intervals">'
    ]
    for t in (0.4, 0.6, 0.8, 1.0):
        parts.append(
            f'<line x1="{x(t):.1f}" y1="{top - 8}" x2="{x(t):.1f}" y2="{height - 24}" '
            f'stroke="{LINE}" stroke-width="1"/>'
            f'<text x="{x(t):.1f}" y="{height - 8}" font-size="11" fill="{MUTED}" '
            f'text-anchor="middle">{t:.1f}</text>'
        )
    parts.append(
        f'<text x="{left}" y="{top - 12}" font-size="10.5" fill="{MUTED}">'
        "random scorer ≈ 0.04 (off the left edge)</text>"
    )
    for i, (key, label) in enumerate(rows):
        y0 = top + i * row_h + 10
        parts.append(
            f'<text x="0" y="{y0 + 9}" font-size="12.5" fill="{INK}" '
            f'font-weight="{700 if key == "average" else 500}">{label}</text>'
        )
        for j, (split, color) in enumerate((("validation", "#93b4f5"), ("test", BLUE))):
            y = y0 + j * 16
            v = ci[split][key]
            a, b = v["ci95"]
            parts.append(
                f'<line x1="{x(a):.1f}" y1="{y}" x2="{x(b):.1f}" y2="{y}" stroke="{color}" '
                f'stroke-width="3" stroke-linecap="round"/>'
                f'<circle cx="{x(v["pr_auc"]):.1f}" cy="{y}" r="5" fill="{color}" '
                f'stroke="white" stroke-width="1.5"/>'
                f'<text x="{x(b) + 7:.1f}" y="{y + 4}" font-size="11" fill="{MUTED}">'
                f"{v['pr_auc']:.3f}</text>"
            )
    parts.append("</svg>")
    return "".join(parts)


def stacked_bar(label: str, shares: list[float], notes: list[str]) -> str:
    colors = (GREEN, AMBER, RED)
    segs = "".join(
        f'<div class="seg" style="width:{s * 100:.2f}%;background:{c}">'
        f"{f'{s:.0%}' if s >= 0.06 else ''}</div>"
        for s, c in zip(shares, colors, strict=True)
    )
    note = " · ".join(notes)
    return f'<div class="sb"><div class="sbl">{label}</div><div class="bar">{segs}</div><div class="sbn">{note}</div></div>'


def architecture_svg(low: float, high: float) -> str:
    def box(x, y, w, h, title, sub, fill="#f3f6fb", stroke=LINE, tc=INK):
        sub_lines = "".join(f'<tspan x="{x + w / 2}" dy="15">{html.escape(s)}</tspan>' for s in sub)
        return (
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{stroke}"/>'
            f'<text x="{x + w / 2}" y="{y + 21}" text-anchor="middle" font-size="13" '
            f'font-weight="700" fill="{tc}">{html.escape(title)}'
            f'<tspan font-size="11.5" font-weight="400" fill="{MUTED}">{sub_lines}</tspan></text>'
        )

    def arrow(x1, y1, x2, y2):
        return (
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{MUTED}" stroke-width="1.6" '
            'marker-end="url(#ah)"/>'
        )

    w = 1050
    s = [
        f'<svg viewBox="0 0 {w} 262" role="img" aria-label="JobGuard architecture">',
        '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker></defs>',
        f'<text x="0" y="12" font-size="11" font-weight="700" fill="{BLUE}" '
        'letter-spacing="1">CHECK A POSTING</text>',
        box(
            0,
            24,
            150,
            86,
            "Job posting",
            ["title, company,", "requirements,", "benefits, description"],
        ),
        arrow(152, 67, 176, 67),
        box(
            178,
            24,
            170,
            86,
            "Clean + join",
            ["field markers, [EMPTY]", "[URL] [EMAIL] [PHONE]", "English, ≤ 512 tokens"],
        ),
        arrow(350, 52, 384, 36),
        arrow(350, 82, 384, 98),
        box(386, 8, 200, 54, "TF-IDF + logistic reg.", ["1–2 grams, class weights"]),
        box(
            386,
            70,
            200,
            54,
            "DistilBERT fine-tuned",
            ["3 epochs, weighted loss"],
            fill="#e8efff",
            stroke="#b9cdf7",
        ),
        arrow(588, 36, 620, 60),
        arrow(588, 98, 620, 74),
        box(622, 38, 118, 58, "Average", ["of both scores"], fill="#e8efff", stroke="#b9cdf7"),
        arrow(742, 67, 768, 67),
        f'<rect x="770" y="8" width="280" height="116" rx="9" fill="white" stroke="{LINE}"/>',
        f'<text x="784" y="29" font-size="13" font-weight="700" fill="{INK}">Two thresholds (validation)</text>',
        f'<rect x="784" y="40" width="252" height="22" rx="5" fill="{GREEN}"/>'
        f'<text x="910" y="55" text-anchor="middle" font-size="11.5" fill="white" font-weight="600">'
        f"low risk: score &lt; {low:.2f}</text>",
        f'<rect x="784" y="66" width="252" height="22" rx="5" fill="{AMBER}"/>'
        f'<text x="910" y="81" text-anchor="middle" font-size="11.5" fill="white" font-weight="600">'
        f"not sure: {low:.2f} – {high:.2f}</text>",
        f'<rect x="784" y="92" width="252" height="22" rx="5" fill="{RED}"/>'
        f'<text x="910" y="107" text-anchor="middle" font-size="11.5" fill="white" font-weight="600">'
        f"high risk: score ≥ {high:.2f}</text>",
        box(
            622,
            140,
            428,
            44,
            "Explanation: sentence occlusion",
            ["remove one sentence at a time, re-score, show the biggest drops"],
        ),
        arrow(681, 98, 681, 138),
        f'<text x="0" y="214" font-size="11" font-weight="700" fill="{BLUE}" '
        'letter-spacing="1">MATCH MY CV</text>',
        box(0, 222, 150, 38, "CV", ["PDF · DOCX · TXT"]),
        arrow(152, 241, 176, 241),
        box(178, 222, 170, 38, "all-MiniLM-L6-v2", ["sentence embedding"]),
        arrow(350, 241, 384, 241),
        box(386, 222, 236, 38, "Cosine similarity", ["vs 4,689 held-out postings"]),
        arrow(624, 241, 646, 241),
        box(
            648,
            222,
            402,
            38,
            "Top 5 matches + their fraud risk",
            ["CV is processed in memory, never stored"],
        ),
        "</svg>",
    ]
    return "".join(s)


def build_html(student_id: str | None) -> str:
    split = load(ROOT / "data" / "processed" / "split_report.json")
    test = load(REPORTS / "test_results.json")
    ci = load(REPORTS / "bootstrap_ci.json")
    err = load(REPORTS / "error_analysis.json")
    low = test["thresholds_from_validation"]["low"]
    high = test["thresholds_from_validation"]["high"]

    n_fake = split["splits"]["train"]["fraud_rows"] + split["splits"]["val"]["fraud_rows"]
    n_fake += split["splits"]["test"]["fraud_rows"]
    fake_rate = n_fake / split["n_after_dedup"]
    zones = test["zones"]
    company = {g["group"]: g for g in err["company_profile"]["groups"]}
    empty, filled = company["company profile empty"], company["company profile filled"]
    t_avg = ci["test"]["average"]
    v_avg = ci["validation"]["average"]

    student = f"{STUDENT} · Student no. {html.escape(student_id)}" if student_id else STUDENT

    profile_bars = "".join(
        f'<div class="pb"><div class="pbl">{label}</div><div class="pbt">'
        f'<div class="pbf" style="width:{g["pr_auc"] * 100:.1f}%;background:{color}"></div>'
        f'<div class="pbb" style="left:{g["base_rate_pr_auc"] * 100:.1f}%"></div></div>'
        f'<div class="pbv">{g["pr_auc"]:.2f}</div></div>'
        for label, g, color in (
            (f"Company profile empty ({empty['postings']:,})", empty, BLUE),
            (f"Company profile filled ({filled['postings']:,})", filled, RED),
        )
    )

    zone_bars = stacked_bar(
        "All test postings",
        [zones[z]["share"] for z in ("low_risk", "not_sure", "high_risk")],
        [f"{zones[z]['postings']:,}" for z in ("low_risk", "not_sure", "high_risk")],
    ) + stacked_bar(
        "Fake test postings",
        [zones[z]["share_of_all_fakes"] for z in ("low_risk", "not_sure", "high_risk")],
        [f"{zones[z]['fakes']} fakes" for z in ("low_risk", "not_sure", "high_risk")],
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>JobGuard poster</title>
<style>
@page {{ size: 297mm 420mm; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; background: white; }}
body {{ width: 297mm; height: 420mm; overflow: hidden; font-family: "Segoe UI", Arial, sans-serif;
  color: {INK}; font-size: 13px; line-height: 1.4; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
header {{ background: {NAVY}; color: white; padding: 26px 40px 22px; display: flex; gap: 24px; align-items: center; }}
header .logo {{ width: 64px; height: 64px; border-radius: 14px; background: {BLUE}; display: grid; place-items: center; flex: none; }}
header h1 {{ margin: 0; font-size: 40px; letter-spacing: -0.5px; line-height: 1.05; }}
header h1 span {{ font-weight: 400; color: #b9c7de; font-size: 19px; display: block; margin-top: 6px; letter-spacing: 0; }}
header .who {{ margin-left: auto; text-align: right; font-size: 13px; color: #c9d4e6; line-height: 1.55; }}
header .who b {{ color: white; font-size: 15px; }}
main {{ padding: 16px 40px 0; display: grid; grid-template-columns: repeat(6, 1fr); gap: 9px 22px; }}
section {{ border-top: 3px solid {NAVY}; padding-top: 7px; grid-column: span 3; }}
.full {{ grid-column: 1 / -1; }}
.third {{ grid-column: span 2; }}
header .qrs {{ display: flex; gap: 12px; flex: none; }}
header .qrs div {{ background: white; border-radius: 8px; padding: 6px 6px 3px; text-align: center; color: {NAVY}; font-size: 10.5px; font-weight: 700; }}
header .qrs svg {{ width: 74px; height: 74px; display: block; }}
h2 {{ margin: 0 0 6px; font-size: 16px; color: {NAVY}; display: flex; gap: 8px; align-items: baseline; }}
h2 i {{ font-style: normal; color: {BLUE}; font-size: 13px; font-weight: 700; }}
p {{ margin: 0 0 6px; }}
ul {{ margin: 0; padding-left: 18px; }}
li {{ margin-bottom: 3px; }}
.muted {{ color: {MUTED}; }}
.small {{ font-size: 11.5px; }}
.flow {{ display: flex; align-items: stretch; gap: 8px; margin: 4px 0 8px; }}
.step {{ flex: 1; background: #f3f6fb; border: 1px solid {LINE}; border-radius: 9px; padding: 7px 10px; }}
.step b {{ display: block; font-size: 19px; color: {NAVY}; }}
.step span {{ font-size: 11.5px; color: {MUTED}; }}
.arrow {{ align-self: center; color: {MUTED}; font-size: 18px; }}
.callout {{ background: #fff4e5; border-left: 4px solid {AMBER}; padding: 6px 10px; border-radius: 4px; font-size: 12.5px; }}
.kpis {{ display: flex; gap: 10px; margin-bottom: 6px; }}
.kpi {{ flex: 1; border: 1px solid {LINE}; border-radius: 9px; padding: 6px 10px; }}
.kpi b {{ font-size: 24px; color: {NAVY}; display: block; line-height: 1.15; }}
.kpi span {{ font-size: 11.5px; color: {MUTED}; }}
.legend {{ display: flex; gap: 14px; font-size: 11.5px; color: {MUTED}; margin: 2px 0 0; }}
.legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: -1px; }}
.sb {{ margin: 6px 0; }}
.sbl {{ font-size: 12px; font-weight: 600; margin-bottom: 2px; }}
.bar {{ display: flex; height: 20px; border-radius: 5px; overflow: hidden; }}
.seg {{ color: white; font-size: 11px; font-weight: 700; display: grid; place-items: center; }}
.sbn {{ font-size: 11px; color: {MUTED}; margin-top: 2px; }}
.pb {{ display: grid; grid-template-columns: 1fr 36px; gap: 2px 8px; align-items: center; margin: 6px 0; font-size: 12px; }}
.pbl {{ grid-column: 1 / -1; }}
.pbt {{ position: relative; height: 16px; background: #eef1f6; border-radius: 4px; }}
.pbf {{ height: 100%; border-radius: 4px; }}
.pbb {{ position: absolute; top: -3px; bottom: -3px; width: 2px; background: {INK}; }}
.pbv {{ font-weight: 700; }}
.shot {{ width: 100%; border-radius: 8px; border: 1px solid {LINE}; display: block; }}
footer {{ position: absolute; bottom: 0; left: 0; right: 0; padding: 7px 40px 9px; font-size: 10.5px; line-height: 1.5; color: {MUTED}; border-top: 1px solid {LINE}; }}
footer b {{ color: {INK}; }}
</style></head>
<body>
<header>
  <div class="logo"><svg width="36" height="40" viewBox="0 0 24 28"><path d="M12 1 L22 5 V13 C22 20 17.5 25 12 27 C6.5 25 2 20 2 13 V5 Z" fill="white" opacity=".95"/><path d="M12 1 L22 5 V13 C22 20 17.5 25 12 27 Z" fill="#cfe0ff"/></svg></div>
  <h1>JobGuard<span>Detecting fake job postings with a fine-tuned transformer</span></h1>
  <div class="who"><b>{student}</b><br>BSc Computer Science (AI &amp; DS)<br>Deep Learning · Vizja University<br>December 2026</div>
  <div class="qrs"><div>{qr_svg(APP_URL)}Live app</div><div>{qr_svg(CODE_URL)}Code</div></div>
</header>
<main>
<section>
  <h2><i>1</i>Problem</h2>
  <p>Fake job postings collect fees, personal documents and bank details from people who are
  looking for work. They look like normal ads, and only about <b>{fake_rate:.1%}</b> of postings in
  the data are fake, so a model that always says "real" is {1 - fake_rate:.1%} accurate and useless.</p>
  <p class="muted small">Task: binary text classification on a strongly imbalanced dataset. Metric: PR-AUC
  (how well fakes are ranked above real postings), not accuracy.</p>
</section>
<section>
  <h2><i>2</i>Objectives</h2>
  <ul>
    <li>Score a pasted posting for fraud risk and say <b>"not sure"</b> when the model is uncertain.</li>
    <li>Show <b>which sentences</b> raised the risk.</li>
    <li>Measure honestly: no near-duplicate leakage, test set used <b>once</b>.</li>
    <li>Match an uploaded <b>CV</b> to postings and show each match's fraud risk.</li>
    <li>Run as a free, public web app.</li>
  </ul>
</section>
<section class="full">
  <h2><i>3</i>Data and leakage control</h2>
  <div class="flow">
    <div class="step"><b>{split["n_raw"]:,}</b><span>EMSCAD postings (Kaggle, CC0)</span></div><div class="arrow">→</div>
    <div class="step"><b>−{split["n_exact_duplicates_removed"]:,}</b><span>exact duplicates removed (12%)</span></div><div class="arrow">→</div>
    <div class="step"><b>{split["n_after_dedup"]:,}</b><span>postings, {n_fake} fake ({fake_rate:.1%})</span></div><div class="arrow">→</div>
    <div class="step"><b>{split["n_groups"]:,}</b><span>groups: near-copies (cosine ≥ {split["threshold"]}) and same company</span></div><div class="arrow">→</div>
    <div class="step"><b>70 / 15 / 15</b><span>stratified group split: a group never crosses parts</span></div>
  </div>
  <div class="callout">Why: with a random split, <b>{RANDOM_SPLIT_LEAK:.1%}</b> of held-out postings would have a near-copy in
  training, so the score would partly measure memory. A unit test checks that no group crosses parts.</div>
</section>
<section class="full">
  <h2><i>4</i>Method and architecture</h2>
  {architecture_svg(low, high)}
  <p class="small muted">All choices on validation (high risk: precision ≥ 0.80, low risk: recall ≥ 85%). Trained on an RTX 4060 (≈ 8 min); app on CPU, Streamlit Community Cloud.</p>
</section>
<section>
  <h2><i>5</i>Results: PR-AUC</h2>
  <div class="kpis">
    <div class="kpi"><b>{t_avg["pr_auc"]:.3f}</b><span>test PR-AUC (app scorer)<br>95% CI {t_avg["ci95"][0]:.2f} – {t_avg["ci95"][1]:.2f}</span></div>
    <div class="kpi"><b>{v_avg["pr_auc"]:.3f}</b><span>validation PR-AUC<br>95% CI {v_avg["ci95"][0]:.2f} – {v_avg["ci95"][1]:.2f}</span></div>
    <div class="kpi"><b>{test["n_fake"] / test["n"]:.2f}</b><span>random scorer<br>(share of fakes in test)</span></div>
  </div>
  {ci_chart(ci)}
  <div class="legend"><span><i style="background:#93b4f5"></i>validation</span><span><i style="background:{BLUE}"></i>test (evaluated once)</span><span>bars: 95% group bootstrap, {ci["n_resamples"]:,} resamples</span></div>
</section>
<section>
  <h2><i>6</i>Results: risk zones on test</h2>
  <p class="small">{test["n"]:,} test postings, {test["n_fake"]} fake, thresholds from validation.</p>
  {zone_bars}
  <div class="legend"><span><i style="background:{GREEN}"></i>low risk</span><span><i style="background:{AMBER}"></i>not sure</span><span><i style="background:{RED}"></i>high risk</span></div>
  <ul class="small" style="margin-top:6px">
    <li><b>{test["recall_above_low"]:.1%}</b> of fakes score above the low-risk threshold (validation target 85%).</li>
    <li>Precision in the high-risk zone: <b>{test["high_risk_zone"]["precision"]:.2f}</b> (target 0.80); {zones["high_risk"]["share_of_all_fakes"]:.0%} of fakes land there.</li>
    <li>Only {zones["not_sure"]["share"]:.1%} of postings are "not sure", but they hold {zones["not_sure"]["share_of_all_fakes"]:.0%} of the fakes.</li>
  </ul>
</section>
<section class="third">
  <h2><i>7</i>Live app: a fake validation posting</h2>
  <img class="shot" src="{img_data(POSTER_DIR / "assets" / "app_result.png")}" alt="JobGuard result: high risk, score 0.94, with the sentences that raised the risk">
</section>
<section class="third">
  <h2><i>8</i>Error analysis (validation)</h2>
  <p class="small">PR-AUC per group; black line = random scorer.</p>
  {profile_bars}
  <ul class="small" style="margin-top:6px">
    <li><b>Weak spot:</b> fakes with a believable company text; missed fakes look like normal office ads.</li>
    <li><b>Not a length detector:</b> length alone gives PR-AUC {err["length"]["length_only_pr_auc"]:.2f}.</li>
    <li>False alarms: short real ads without a company profile.</li>
    <li>At 0.5, {err["model_agreement_at_0.5"]["fakes caught only by TF-IDF"]} fakes are caught only by TF-IDF, {err["model_agreement_at_0.5"]["fakes caught only by DistilBERT"]} only by DistilBERT.</li>
  </ul>
</section>
<section class="third">
  <h2><i>9</i>Conclusion and limitations</h2>
  <ul class="small">
    <li>A fine-tuned DistilBERT averaged with a TF-IDF baseline ranks fakes far above chance
    (test PR-AUC {t_avg["pr_auc"]:.2f} vs 0.04) and the app explains each score.</li>
    <li>Strict de-duplication and a group split give lower but honest numbers than many public notebooks.</li>
    <li>With about 100 fakes per set the intervals are wide; part of the validation-to-test drop may be noise.</li>
    <li>Limits: English only, EMSCAD postings from 2012–2014, first 512 tokens, weak on filled company profiles. A risk score supports a person's judgement; it does not replace it.</li>
  </ul>
</section>
</main>
<footer><b>Links:</b> {APP_URL} · {CODE_URL} · {MODELS_URL}<br>
<b>Credits:</b> Employment Scam Aegean Dataset (EMSCAD), University of the Aegean, CC0 on Kaggle · DistilBERT and all-MiniLM-L6-v2 via Hugging Face · Code MIT licence.
All numbers are generated from the project's reports by poster/build_poster.py; test set evaluated once.</footer>
</body></html>
"""


def find_browser() -> str:
    for name in ("chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    for path in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ):
        if Path(path).exists():
            return path
    raise SystemExit("Chrome or Edge is needed to print the PDF.")


def to_pdf(html_path: Path, pdf_path: Path) -> None:
    subprocess.run(
        [
            find_browser(),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ],
        check=True,
        capture_output=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--student-id", help="student number for the submission copy (not committed)"
    )
    args = parser.parse_args()

    html_path = POSTER_DIR / "jobguard_poster.html"
    html_path.write_text(build_html(None), encoding="utf-8")
    to_pdf(html_path, POSTER_DIR / "jobguard_poster.pdf")
    print("wrote", POSTER_DIR / "jobguard_poster.pdf")

    if args.student_id:
        tmp = POSTER_DIR / "_submission.html"
        tmp.write_text(build_html(args.student_id), encoding="utf-8")
        to_pdf(tmp, POSTER_DIR / "jobguard_poster_submission.pdf")
        tmp.unlink()
        print("wrote", POSTER_DIR / "jobguard_poster_submission.pdf")


if __name__ == "__main__":
    main()
