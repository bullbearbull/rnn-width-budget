"""Generate a standalone local results explorer (Python standard library)."""

import json
from pathlib import Path

from summarize import collect

raw = collect(Path("runs")) | collect(Path("controls")) | collect(Path("final-stage"))
html = """<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RNN · 256 → 16 → 4 → 1</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:32px 5vw 60px;max-width:1140px;color:#172739;background:#f5f6f2;font:16px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums;word-break:keep-all}
h1{font-size:clamp(25px,4.5vw,42px);margin:.3em 0;letter-spacing:-.045em;line-height:1.24}h2{font-size:20px;margin:30px 0 5px;letter-spacing:-.025em}
header{display:flex;justify-content:space-between;align-items:center;color:#146257;font-weight:700;font-size:13px;letter-spacing:.08em}p{margin:8px 0 16px;color:#465768}
button,select{font:inherit;cursor:pointer;color:#172739;background:white;border:1px solid #bac8c7;border-radius:7px;padding:6px 10px}button[aria-pressed=true]{background:#134f48;color:white;border-color:#134f48}
nav{display:flex;gap:6px;flex-wrap:wrap;margin:16px 0}select{margin-left:auto}
article{overflow:auto;background:white;border:1px solid #dce2e1;border-radius:12px}table{border-collapse:collapse;min-width:665px;width:100%;font-size:14px}th,td{text-align:right;padding:11px 12px;white-space:nowrap;border-bottom:1px solid #e9efee}th{font-size:13px;background:#edf1ed}th:first-child,td:first-child{text-align:left}td:first-child{font-weight:600}td.bar{background:linear-gradient(90deg,#d8eee6 var(--f),transparent var(--f)) no-repeat center bottom / 100% 6px}td:last-child{font-weight:700;color:#095345}
aside{padding:18px;background:#e6efec;border-radius:12px;margin-top:24px}aside h2{margin:0 0 12px}
.line{display:grid;grid-template-columns:150px 1fr 90px;align-items:center;gap:12px;margin-top:10px;font-size:14px}.line div{background:white;border-radius:4px}.line i{display:block;height:14px;background:#238574;border-radius:4px}.line b{text-align:right}.line:first-child i{background:#69788d}
small{display:block;color:#526172;margin:10px 0 0;font-size:13px}
@media(max-width:600px){body{padding:20px 14px}select{margin-left:0}.line{grid-template-columns:112px 1fr 74px;font-size:12px;gap:7px}article{border-radius:6px}nav{font-size:14px}}
</style>
<header>RNN &nbsp; / &nbsp; 256 → 16 → 4 → 1 <button id="lang">English</button></header>
<h1 id="title"></h1><p id="intro"></p>
<nav><button id="data"></button><button id="budget"></button><button id="matched"></button><select id="seed" aria-label="seed"></select></nav>
<article><table id="table"></table></article>
<small id="help"></small>
<aside><h2 id="peak"></h2><nav id="stages"></nav><div id="bars"></div><small id="memory"></small></aside>
<h2 id="note"></h2><p id="design"></p>
<script>
const raw=RAW_DATA;
const $=id=>document.getElementById(id);
let en=false, budget=0, stage=3, seed=-1;
const t=(ko,eng)=>en?eng:ko;
const labels={
full720:["압축 · 전체 갱신","Packed · all"],wide:["고정 512","Fixed 512"],dense_ties:["묶음 펼치기","Expanded ties"],packed:["압축 · 전체 갱신","Packed · all"],last10:["압축 · 마지막 10%","Packed · final 10%"],half10:["압축 · 50% → 10%","Packed · 50% → 10%"],fixed256:["고정 256","Fixed 256"],hold256:["256에서 유지","Stop at 256"]};
const nameOf=m=>labels[m.replace('_long','')][Number(en)];
function value(mode,key,s=3){
 const runs=seed<0?raw[mode]:[raw[mode][seed]];
 return runs.reduce((a,r)=>a+Number(r[s][key]),0)/runs.length
}
function render(){
 document.documentElement.lang=t("ko","en");
 $("lang").textContent=t("English","한국어");
 $("title").textContent=t("묶음을 풀수록 메모리는 얼마나 늘까?","How much memory does untying cost?");
 $("intro").textContent=t("같은 글자 수와 비슷한 행렬곱 예산을 번갈아 비교해 보세요. 각 행의 마지막 숫자가 작을수록 네 칸 뒤 글자를 더 잘 맞혔습니다.","Switch between equal data and similar matrix budgets. Lower BPC means better predictions four characters ahead.");
 $("data").textContent=t("200회 학습","200 updates");
 $("budget").textContent=t("비슷한 행렬곱 예산","Similar matmul budget");
 $("data").setAttribute("aria-pressed",budget===0);
 $("budget").setAttribute("aria-pressed",budget===1);
 $("matched").textContent=t("720회 학습","720 updates");
 $("matched").setAttribute("aria-pressed",budget===2);
 $("seed").innerHTML=[-1,0,1,2].map(i=>'<option value="'+i+'">'+(i<0?t("3회 평균","Three-seed mean"):t("시드 ","Seed ")+i)+'</option>').join("");
 $("seed").value=seed;
 const modes=budget===2?["fixed256","hold256","last10_long","full720"]:budget?["wide","packed_long","last10_long","half10_long","fixed256"]:["wide","dense_ties","packed","last10","half10"];
 const head=[t("모델","Model"),t("글자 수","Targets"),"GFLOP",t("학습 초","Train s"),t("최대 MiB","Peak MiB"),"BPC ↓"];
 let html="<thead><tr>"+head.map(s=>"<th>"+s+"</th>").join("")+"</tr></thead><tbody>";
 for(const m of modes){
 const g=value(m,"gflop");
 html+="<tr><td>"+nameOf(m)+"</td><td>"+(512*value(m,"steps")).toLocaleString("en")+"</td><td class=bar style='--f:"+g/1.8+"%'>"+g.toFixed(2)+"</td><td>"+value(m,"seconds").toFixed(2)+"</td><td>"+(value(m,"peak_kib")/1024).toFixed(2)+"</td><td>"+value(m,"test_bpc").toFixed(4)+"</td></tr>";
 }
 $("table").innerHTML=html+"</tbody>";
 $("help").textContent=t("GFLOP는 학습 행렬곱만 집계했습니다. 표를 옆으로 밀면 모든 열을 볼 수 있습니다.","GFLOP counts training matrix multiplications only. Scroll the table horizontally on narrow screens.");
 $("peak").textContent=t("학습 진행률별 누적 최대 RSS","Peak process RSS so far");
 $("stages").innerHTML="";
 for(let i=0;i<4;i++){
 const btn=document.createElement("button");
 btn.textContent=(i+1)*25+"%";
 btn.setAttribute("aria-pressed",stage===i);
 btn.onclick=()=>{stage=i;render()};
 $("stages").append(btn);
 }
 $("bars").innerHTML=modes.map(m=>{
 const v=value(m,"peak_kib",stage)/1024;
 return '<div class=line><span>'+nameOf(m)+'</span><div><i style="width:'+v/0.4+'%"></i></div><b>'+v.toFixed(2)+' MiB</b></div>'
 }).join("");
 $("memory").textContent=t("막대는 0~40 MiB입니다. 진행률은 각 실험의 갱신 횟수 기준이며 학습 시간이나 연산량의 비율과 다릅니다.","Bars span 0–40 MiB. Progress is the fraction of each run’s updates, independent of time and work per update.");
 $("note").textContent=t("모델을 읽는 법","Reading the rows");
 $("design").textContent=t("묶음을 펼치면 매번 512폭을 계산합니다. 압축하면 32, 128, 256, 512 순서로 대표값만 계산합니다. 마지막 10%는 폭 512에서 갱신 대상을 열 구간으로 나눕니다. 50% → 10%는 폭 256에서도 두 구간을 씁니다. 256에서 유지는 압축 모델과 같은 첫 세 단계를 거친 뒤 폭 256을 유지합니다.","Expanded ties compute all 512 channels. Packed runs compute 32, 128, 256 and 512 representatives. Final 10% updates one of ten windows at width 512. The 50% → 10% run also uses two windows at 256. Stop at 256 keeps training at that width through the last quarter.");
}
$("lang").onclick=()=>{en=!en;render()};
$("data").onclick=()=>{budget=0;render()};
$("budget").onclick=()=>{budget=1;render()};
$("matched").onclick=()=>{budget=2;render()};
$("seed").onchange=e=>{seed=Number(e.target.value);render()};
render();
</script>
</html>"""
Path("results.html").write_text(
    html.replace("RAW_DATA", json.dumps(raw, separators=(",", ":")))
)
