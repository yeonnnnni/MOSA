"""합성 장면 검토 예시를 인터넷 연결 없이 회전해 볼 수 있는 HTML 생성."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import plotly
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path,
        default=ROOT / "runs/scene_rule_preview_20261208/manifest.json")
    parser.add_argument("--out", type=Path,
        default=ROOT / "doc/scene_rule_preview_20261208/interactive.html")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records, families = {}, {}
    for item in manifest["scenes"]:
        with np.load(item["npz_file"]) as archive:
            xyz = archive["xyz"]
            gt = archive["gt"]
            object_index = archive["object_index"]
            original_point_index = archive["original_point_index"]
            assert xyz.shape == (item["n_points"], 3)
            traces = []
            for obj in item["objects"]:
                selected = object_index == obj["object_index"]
                points = xyz[selected]
                assert len(points) == 2048
                np.testing.assert_array_equal(original_point_index[selected], np.arange(2048))
                traces.append({"label": obj["label"], "class": obj["class"],
                    "source_id": obj["source_id"], "index": obj["object_index"],
                    "x": points[:, 0].tolist(), "y": points[:, 1].tolist(),
                    "z": points[:, 2].tolist(), "gt": gt[selected].tolist()})
        record = {key: item[key] for key in ("family", "layout", "query_en", "query_ko",
                  "target_class", "affordance", "n_targets", "n_points", "n_objects", "gap")}
        record["objects"] = traces
        records[item["scene_id"]] = record
        family = families.setdefault(item["family"], {"queries": {}, "ranges": None})
        family["queries"][f"{item['target_class']}_{item['affordance']}"] = item["query_ko"]
        if item["affordance"] == "grasp":
            bounds = np.stack((xyz.min(axis=0), xyz.max(axis=0)))
            if family["ranges"] is None:
                family["ranges"] = bounds
            else:
                family["ranges"][0] = np.minimum(family["ranges"][0], bounds[0])
                family["ranges"][1] = np.maximum(family["ranges"][1], bounds[1])
    for family in families.values():
        bounds = family["ranges"]
        pad = np.maximum(bounds[1] - bounds[0], .2) * .075
        family["ranges"] = np.stack((bounds[0] - pad, bounds[1] + pad)).tolist()
    payload = json.dumps({"records": records, "families": families}, ensure_ascii=False,
                         separators=(",", ":")).replace("</", "<\\/")
    html = r'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LASO 합성 장면 규칙 미리보기</title>
<style>
:root{font-family:"Noto Sans CJK KR","Noto Sans KR","Malgun Gothic",Arial,sans-serif;color:#182333;background:#f4f6f8}
*{box-sizing:border-box}body{margin:0;padding:22px}main{max-width:1700px;margin:auto}h1{font-size:25px;margin:0 0 8px}
p{line-height:1.6;margin:8px 0}.subtle{color:#596675;font-size:14px}.controls{display:flex;gap:16px;align-items:end;flex-wrap:wrap;margin:20px 0}
label{display:flex;flex-direction:column;gap:6px;font-size:14px;font-weight:600}select,button{font:inherit;border:1px solid #c8d0db;border-radius:7px;background:white;padding:9px 12px;color:#182333}
button{cursor:pointer}.check{flex-direction:row;align-items:center;padding:10px 0}.query{background:white;border:1px solid #dce2e8;border-radius:10px;padding:15px 18px;margin-bottom:12px}
#query-en{font-size:17px;font-weight:600}#query-ko{font-size:16px;margin:5px 0}#detail{color:#596675;font-size:14px}
.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.panel{background:white;border:1px solid #dce2e8;border-radius:10px;overflow:hidden}
.panel h2{font-size:17px;padding:13px 16px 0;margin:0}.plot{height:490px}.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:13px;padding:12px 2px}
.swatch{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:5px}.gradient{width:180px;height:10px;border-radius:3px;background:linear-gradient(90deg,#bfc4ca,#d18f91,#d8393d,#b20e26)}
@media(max-width:1000px){.panels{grid-template-columns:1fr}.plot{height:400px}body{padding:14px}}
</style>
<script>__PLOTLY__</script></head><body><main>
<h1>LASO 합성 장면 규칙 미리보기</h1>
<p class="subtle">물체별 2,048점을 그대로 유지한 실제 LASO validation 점군임. 아래 빨간색은 원본 GT이며 모델 예측이 아님.</p>
<div class="controls">
<label>장면 구성<select id="family"><option value="A">A · 물체 2개 / 정답 1개</option><option value="B">B · 물체 4개 / 정답 1개</option><option value="C">C · 물체 4개 / 정답 2개</option></select></label>
<label>질문<select id="query"></select></label>
<label>보기<select id="mode"><option value="gt">GT · 회색 → 빨간색</option><option value="objects">물체별 색</option></select></label>
<label class="check"><input type="checkbox" id="sync" checked> 세 배치의 시점 연동</label>
<button id="reset">시점 초기화</button>
</div>
<div class="query"><div id="query-en"></div><div id="query-ko"></div><div id="detail"></div></div>
<div id="legend" class="legend"></div>
<div class="panels">
<section class="panel"><h2>떨어짐 · 간격 0.75</h2><div class="plot" id="plot-far"></div></section>
<section class="panel"><h2>가까움 · 간격 0.10</h2><div class="plot" id="plot-near"></div></section>
<section class="panel"><h2>점 접촉 · 간격 0</h2><div class="plot" id="plot-touch"></div></section>
</div>
<p class="subtle">마우스로 회전하고 휠로 확대할 수 있음. 같은 묶음의 세 배치는 좌표축 범위와 물체 크기 비율을 동일하게 표시함. 시점 연동을 켜면 회전·확대가 함께 적용됨.</p>
<p class="subtle">거리 0.75 / 0.10 / 0은 이번 시각 검토용 임시 값이며 최종 데이터 규칙이 아님. 물체별 최대 반경을 1로 맞춘 상대 좌표로, 실제 생활 크기 비율이나 가림·물리 접촉을 재현한 장면은 아님.</p>
</main><script id="scene-data" type="application/json">__DATA__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('scene-data').textContent);
const layouts=['far','near','touch'];
const palette=['#167FAD','#D77B20','#8755B0','#209A70'];
const gtScale=[[0,'#bfc4ca'],[1/3,'#d18f91'],[2/3,'#d8393d'],[1,'#b20e26']];
const initialCamera={up:{x:0,y:1,z:0},eye:{x:0.50,y:0.85,z:1.65},center:{x:0,y:0,z:0}};
let camera=structuredClone(initialCamera), syncing=false, initialized=false;
const $=id=>document.getElementById(id);
function updateQueries(){
  const current=$('query').value;
  $('query').replaceChildren();
  Object.entries(DATA.families[$('family').value].queries).forEach(([key,text])=>{
    const option=document.createElement('option'); option.value=key;
    option.textContent=text.replace('이 장면의 모든 ',''); $('query').appendChild(option);
  });
  if([...$('query').options].some(option=>option.value===current)) $('query').value=current;
}
function axis(range){return {range,autorange:false,showbackground:false,showgrid:false,
  showline:false,zeroline:false,showticklabels:false,title:{text:''}};}
function makeTraces(record){
  const gtMode=$('mode').value==='gt';
  return record.objects.map(obj=>({type:'scatter3d',mode:'markers',name:obj.label,
    x:obj.x,y:obj.y,z:obj.z,customdata:obj.gt,
    marker:{size:2.2,opacity:1,color:gtMode?obj.gt:palette[obj.index],
      colorscale:gtScale,cmin:0,cmax:1,showscale:false,line:{width:0}},
    hovertemplate:obj.label+'<br>원본 점 번호: %{pointNumber}<br>GT: %{customdata:.4f}<extra></extra>'}));
}
async function render(){
  const family=$('family').value,query=$('query').value,definition=DATA.families[family];
  const record=DATA.records[`${family}_far_${query}`];
  $('query-en').textContent=record.query_en; $('query-ko').textContent=record.query_ko;
  $('detail').textContent=`물체 ${record.n_objects}개 · 정답 물체 ${record.n_targets}개 · 물체마다 2,048점 · 전체 ${record.n_points.toLocaleString()}점`;
  $('legend').replaceChildren();
  if($('mode').value==='gt'){
    const a=document.createElement('span'); a.textContent='GT 0';
    const bar=document.createElement('span'); bar.className='gradient';
    const b=document.createElement('span'); b.textContent='GT 1';
    $('legend').append(a,bar,b);
  } else record.objects.forEach(obj=>{
    const span=document.createElement('span'),dot=document.createElement('span');
    dot.className='swatch';dot.style.background=palette[obj.index];span.append(dot,document.createTextNode(obj.label));$('legend').appendChild(span);
  });
  await Promise.all(layouts.map(async name=>{
    const item=DATA.records[`${family}_${name}_${query}`];
    const r=definition.ranges;
    await Plotly.react($('plot-'+name),makeTraces(item),{
      margin:{l:0,r:0,t:0,b:0},paper_bgcolor:'#fff',showlegend:false,
      scene:{xaxis:axis([r[0][0],r[1][0]]),yaxis:axis([r[0][1],r[1][1]]),
        zaxis:axis([r[0][2],r[1][2]]),aspectmode:'data',camera:structuredClone(camera),dragmode:'orbit'},
      uirevision:'scene-rule-preview'
    },{responsive:true,displaylogo:false,scrollZoom:true,modeBarButtonsToRemove:['toImage'],displayModeBar:true});
  }));
  if(!initialized){
    layouts.forEach(name=>$('plot-'+name).on('plotly_relayout',async event=>{
      if(syncing||!event['scene.camera']) return;
      camera=event['scene.camera'];
      if(!$('sync').checked) return;
      syncing=true;
      try {await Promise.all(layouts.filter(other=>other!==name).map(other=>
        Plotly.relayout($('plot-'+other),{'scene.camera':structuredClone(camera)})));}
      finally {syncing=false;}
    }));initialized=true;
  }
}
$('family').addEventListener('change',()=>{updateQueries();render();});
$('query').addEventListener('change',render);$('mode').addEventListener('change',render);
$('reset').addEventListener('click',async()=>{
  camera=structuredClone(initialCamera);syncing=true;
  try {await Promise.all(layouts.map(name=>Plotly.relayout($('plot-'+name),{'scene.camera':structuredClone(camera)})));}
  finally {syncing=false;}
});
updateQueries();render();
</script></body></html>'''
    html = html.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", payload)
    assert "<script src=" not in html and "__DATA__" not in html and "__PLOTLY__" not in html
    assert '"n_points":8192' in html and '"n_points":4096' in html
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(json.dumps({"html": str(args.out.resolve()), "plotly_version": plotly.__version__,
        "bytes": args.out.stat().st_size, "embedded_plotly": True, "embedded_scene_cases": len(records)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
