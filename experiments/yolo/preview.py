"""Show the first six held-out frames with SVG overlays in a standalone local HTML."""

import argparse
import base64
from html import escape
import json
from pathlib import Path
import re

import numpy as np

from data import Dataset, ROOT, SOURCE, checksum
from evaluate import decode, evaluate


HEADER = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>OI-20 · Detection review</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:24px;max-width:1450px;background:#10171e;color:#eef3f8;font:16px/1.5 system-ui,sans-serif}
header{margin-bottom:18px}h1{font-size:clamp(28px,4vw,48px);letter-spacing:-.04em;margin:4px 0}p{margin:6px 0;color:#bdcbd7}
nav{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center;position:sticky;top:0;background:#10171eeb;padding:12px 0;z-index:3}
select,button{color:white;background:#202f3f;padding:8px 14px;border:1px solid #53697c;border-radius:6px;font:inherit;cursor:pointer}
button:hover{border-color:#ffc969}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #ffc969;outline-offset:3px}
.comparison{overflow-x:auto;border:1px solid #344355;border-radius:10px;margin-top:12px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:10px 16px}th:first-child{text-align:left}
thead{font-size:13px;color:#bdcbd7;background:#1a2531}tbody tr+tr{border-top:1px solid #344355}
tbody tr:last-child{color:#71efdc}tr:hover{background:#202f3f}
input{accent-color:#ffc969;vertical-align:middle}output{color:#ffc969;font-variant-numeric:tabular-nums}
article{border-top:1px solid #3c5264;margin:16px 0 32px;padding-top:12px}
h2{font-size:15px;font-weight:600;letter-spacing:.04em;color:#a6bbc9}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}
figure{margin:0;min-width:0}figcaption{color:#71efdc;font-weight:600;margin-bottom:8px}figure+figure figcaption{color:#ffc969}
.frame{position:relative;background:#283645;border-radius:6px;overflow:hidden}img{width:100%;display:block;image-orientation:none}
.legend{font-size:14px;color:#ffcb64;margin-top:8px}figure:first-child .legend{color:#71efdc}
svg{position:absolute;inset:0;width:100%;height:100%}svg text{font:bold 20px system-ui;paint-order:stroke;stroke:#0c1421;stroke-width:4px;stroke-linejoin:round}
small{font-size:13px;color:#b9c9d6;display:block;margin:8px 0}
@media(max-width:680px){section{grid-template-columns:1fr}body{padding:14px}}
</style>
<header><small>EMBER / OI-20 &nbsp; · &nbsp; 128 × 128 INPUT &nbsp; · &nbsp; TEST SPLIT</small>
<h1>Detection review · OPTIMIZER</h1>
<p>First six test images in manifest order. The model sees resized frames. These overlays use the original photos.</p>
<p>The score is objectness × top class probability. Boxes can be wrong or missing. Annotations cover only the retained classes and boxes.</p></header>
<nav><label>Run &nbsp;<select id="model"></select></label>
<label>Score ≥ <output id="value">DISPLAY_SCORE</output> <input type="range" min="0" max="1" value="DEFAULT_SCORE" step=".01" id="threshold"></label>
<small id="score"></small><small>Up to five predictions per image after class-aware NMS</small></nav>
"""
SCRIPT = """
const model = document.querySelector('#model'), threshold = document.querySelector('#threshold');
Object.keys(runs).forEach(name => model.add(new Option(name,name)));
function box(row,colour,index) {
 const [cls,score,x,y,r,b] = row;
 const label = String(index+1);
 return '<rect fill="none" stroke="'+colour+'" stroke-width="4" x="'+x*800+'" y="'+y*600+'" width="'+(r-x)*800+'" height="'+(b-y)*600+'"/>'+
 '<text fill="'+colour+'" x="'+Math.min(588,x*800+3)+'" y="'+Math.max(24,y*600-5)+'">'+label+'</text>';
}
function update() {
 const cutoff=Number(threshold.value);
 document.querySelector('#value').textContent=cutoff.toFixed(2);
 document.querySelector('#score').textContent='Test mAP50 · '+(100*scores[model.value]).toFixed(2)+'%';
 document.querySelectorAll('article').forEach((el,i) => {
  const predictions = runs[model.value][i], eligible=predictions.filter(r=>r[1]>=cutoff);
  const [left,right]=el.querySelectorAll('svg');
  left.innerHTML=truth[i].map((r,k)=>box(r,'#71efdc',k)).join('');
  right.innerHTML=eligible.slice(0,5).map((r,k)=>box(r,'#ffcb64',k)).join('');
  el.querySelector('.shown').textContent=eligible.slice(0,5).map((r,k)=>(k+1)+'. '+names[r[0]]+' '+r[1].toFixed(3)).join('  /  ') || 'No detections at this cutoff';
  el.querySelector('.status').textContent='Predictions · '+eligible.length+' above cutoff';
  el.querySelector('.best').textContent='Strongest scores regardless of cutoff · '+predictions.slice(0,3).map(r=>names[r[0]]+' '+r[1].toFixed(3)).join('  /  ');
 });
}
function resetScore(){
 if(cutoffs) threshold.value=cutoffs[model.value];
 update();
}
threshold.oninput=update;
model.onchange=resetScore;
if(cutoffs)document.querySelector('#reset').onclick=resetScore;
resetScore();
</script></html>
"""


def build(dataset, runs, source):
    if dataset.split != "test":
        raise ValueError("Expected held-out split")
    models = {}
    scores = {}
    optimizers = set()
    for folder in runs:
        events = [
            json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()
        ]
        config = events[0]["config"]
        (test,) = [e for e in events if e.get("split") == "test"]
        if (
            config["classes"] != dataset.classes
            or test["test_sha256"] != dataset.manifest_sha256
        ):
            raise ValueError("Wrong test manifest or class order")
        name = config["mode"]
        optimizers.add(config["optimizer"])
        logits = np.load(folder / "logits.npy", mmap_mode="r")
        if logits.shape != (len(dataset), 25, 8, 8) or name in models:
            raise ValueError("Expected distinct run names and ordered test logits")
        scores[name] = evaluate(dataset, logits)["map50"]
        if scores[name] != test["map50"]:
            raise ValueError("Saved logits disagree with test metrics")
        models[name] = [rows.tolist() for rows in decode(logits[:6])]
    if len(optimizers) != 1:
        raise ValueError("Use one optimizer per page")
    return render(dataset, source, models, scores, optimizers.pop())


def render(
    dataset,
    source,
    models,
    scores,
    title,
    inputs="128 × 128 INPUT",
    cutoff=0.1,
    cutoffs=None,
):
    if not 0 <= cutoff <= 1:
        raise ValueError("Expected display score between zero and one")
    if cutoffs is not None and (
        cutoffs.keys() != models.keys()
        or not all(0 <= v <= 1 for v in cutoffs.values())
    ):
        raise ValueError("Expected one valid display score per model")
    pages = [
        HEADER.replace("OPTIMIZER", escape(title))
        .replace("128 × 128 INPUT", escape(inputs))
        .replace("DISPLAY_SCORE", f"{cutoff:.2f}")
        .replace("DEFAULT_SCORE", f"{cutoff:.2f}")
    ]
    if cutoffs is not None:
        pages[0] = pages[0].replace(
            '<small id="score">',
            '<button type="button" id="reset">Reset score</button><small id="score">',
        )
    truth = []
    for i, ident in enumerate(dataset.ids[:6]):
        if not re.fullmatch("[0-9a-f]{16}", ident):
            raise ValueError("Invalid image ID")
        path = source / "cache/test" / (ident + ".jpg")
        if checksum(path) != path.with_suffix(".sha256").read_text().strip():
            raise ValueError("Invalid source image checksum")
        uri = base64.b64encode(path.read_bytes()).decode()
        image = f'<div class="frame"><img src="data:image/jpeg;base64,{uri}" alt="{ident}"><svg viewBox="0 0 800 600" preserveAspectRatio="none"></svg></div>'
        boxes = dataset.boxes[i].tolist()
        truth.append([[int(k), None, *b] for k, *b in boxes])
        labels = " / ".join(
            f"{j}. {escape(dataset.classes[int(k)])}"
            for j, (k, *_) in enumerate(boxes, 1)
        )
        pages.append(
            f'<article><h2>0{i + 1} &nbsp; / &nbsp; {ident}</h2><section><figure><figcaption>Annotations · {len(boxes)}</figcaption>{image}<div class="legend">{labels}</div></figure><figure><figcaption class="status"></figcaption>{image}<div class="shown legend"></div><small class="best"></small></figure></section></article>'
        )
    payload = json.dumps(
        [list(map(escape, dataset.classes)), truth, models, scores, cutoffs],
        allow_nan=False,
    ).replace("<", "\\u003c")
    pages.append(
        "<script>const [names,truth,runs,scores,cutoffs]=" + payload + ";" + SCRIPT
    )
    return "".join(pages)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    page = build(Dataset("test", args.root), args.runs, args.source)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(page)
    print(args.out)
