"""One HTML file with everything in it: no server, no network. The drawing code is assets/report.js, the same as on the web page."""
import json
from .findings import ASSETS

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>WhyFlagged report</title><style>{css}</style></head>
<body><div class="bar"><strong>WhyFlagged report</strong><button type="button" id="theme">Dark mode</button></div><main><section class="intro"><p>{headline}</p></section><div id="results"></div>
<section class="about"><h2>What this can and cannot tell you</h2>{about}</section></main>
<script type="application/json" id="data">{data}</script><script>{js}</script>
<script>(function(){const r=document.documentElement,b=document.getElementById("theme"),d=()=>r.dataset.theme?r.dataset.theme==="dark":matchMedia("(prefers-color-scheme: dark)").matches,u=()=>{b.textContent=d()?"Light mode":"Dark mode";};b.addEventListener("click",()=>{r.dataset.theme=d()?"light":"dark";u();});matchMedia("(prefers-color-scheme: dark)").addEventListener("change",u);u();})();const DATA = JSON.parse(document.getElementById("data").textContent), HOST = document.getElementById("results"); DATA.appeal ? (WhyFlagged.renderAppeal(HOST, DATA.appeal, DATA.texts, true), HOST.append(Object.assign(document.createElement("details"), {className: "fold", innerHTML: "<summary>All measurements and charts (not printed)</summary>"})), WhyFlagged.render(HOST.lastChild, DATA.appeal.result), DATA.appeal.explained && WhyFlagged.renderExplain(HOST.lastChild, DATA.appeal.explained)) : DATA.after ? WhyFlagged.renderCompare(HOST, DATA) : DATA.detectors ? WhyFlagged.renderExplain(HOST, DATA) : WhyFlagged.renderAll(HOST, DATA.results);</script></body></html>
"""


ABOUT = """<ul><li><b>A decoder comb is not proof of AI.</b> Human playing that went through a neural codec or a stem separator can carry the same marks.</li>
<li><b>No comb is not proof of a human.</b> Many AI songs leave nothing this test can see, and an ordinary speed change hides the marks.</li>
<li><b>It does not predict any company's detector.</b> The advice comes from a study of open detectors.</li></ul>"""
APPEAL = "Fill in what you know, tick the evidence you have, then print it or save it as a PDF. What you type stays on this page and is gone when you close it."
EXPLAIN = """<ul><li><b>It is about open detectors only.</b> It does not say why a distributor's detector reacted.</li><li><b>It is no proof of who made the song.</b> It shows what a detector listened to.</li>
<li><b>Other replacement music can give another answer.</b> In the study, the strongest part stayed the same in about two of three songs.</li>
<li><b>Part of every answer is the detector's habit.</b> The same models tend to react to the same frequencies in many songs.</li></ul>"""


def html(data):
    from .findings import texts
    if "appeal" in data: data = dict(data, texts=texts()["appeal"])
    safe = json.dumps(data, allow_nan=False).replace("<", "\\u003c")               # a file name must not be able to end the script block
    parts = dict(css=(ASSETS / "styles.css").read_text("utf-8"), js=(ASSETS / "report.js").read_text("utf-8"), headline=APPEAL if "appeal" in data else texts()["headline"], about=EXPLAIN if "detectors" in data else ABOUT, data=safe); out = PAGE
    for k in ("css", "js", "headline", "about", "data"): out = out.replace("{" + k + "}", parts[k], 1)
    return out
