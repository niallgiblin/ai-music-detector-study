"""One HTML file with everything in it: no server, no network. The drawing code is assets/report.js, the same as on the web page."""
import json
from .findings import ASSETS

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>WhyFlagged report</title><style>{css}</style></head>
<body><div class="bar"><strong>WhyFlagged report</strong></div><main><section class="intro"><p>{headline}</p></section><div id="results"></div>
<section class="about"><h2>What this can and cannot tell you</h2><ul><li><b>A decoder comb is not proof of AI.</b> Human playing that went through a neural codec or a stem separator can carry the same marks.</li>
<li><b>No comb is not proof of a human.</b> Many AI songs leave nothing this test can see, and an ordinary speed change hides the marks.</li>
<li><b>It does not predict any company's detector.</b> The advice comes from a study of open detectors.</li></ul></section></main>
<script type="application/json" id="data">{data}</script><script>{js}</script>
<script>const DATA = JSON.parse(document.getElementById("data").textContent), HOST = document.getElementById("results"); DATA.after ? WhyFlagged.renderCompare(HOST, DATA) : WhyFlagged.renderAll(HOST, DATA.results);</script></body></html>
"""


def html(data):
    from .findings import texts
    safe = json.dumps(data, allow_nan=False).replace("<", "\\u003c")               # a file name must not be able to end the script block
    parts = dict(css=(ASSETS / "styles.css").read_text("utf-8"), js=(ASSETS / "report.js").read_text("utf-8"), headline=texts()["headline"], data=safe); out = PAGE
    for k in ("css", "js", "headline", "data"): out = out.replace("{" + k + "}", parts[k], 1)
    return out
