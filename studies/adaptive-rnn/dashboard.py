"""Rebuild the offline explorer from the measured CSV and JSON files."""

import json
from pathlib import Path

from summarize import collect, means, rows, selections

folder = Path("runs")
data = collect(folder)
raw = {
    "results": data,
    "avg": means(data),
    "audit": rows(folder / "stability.csv"),
    "chosen": {
        m: [
            [e["chosen"] for e in selections(folder, m, i)] for i in range(len(data[m]))
        ]
        for m in ("high", "random", "low")
    },
}
html = """<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RNN · Gradient selection</title>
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
#plots{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
.grid{display:grid;grid-template-columns:repeat(16,1fr);gap:2px;margin-top:7px}
.grid span{aspect-ratio:1;background:#d2ddd9;border-radius:2px}
.grid span.first,#key i.first{background:#065f55}
.grid span.second,#key i.second{background:#ca6227}
#key i{display:inline-block;width:12px;height:12px;margin:0 6px 0 15px}
#key i:first-child{margin-left:0}
#key{margin:14px 0;font-size:14px}
#chart{padding:14px;background:white;border-radius:10px}
#chart .line{grid-template-columns:64px 1fr 88px}
#chart .rail{background:linear-gradient(to right,transparent 49.8%,#667 49.8%,#667 50.2%,transparent 50.2%);position:relative;height:21px}
#chart i{position:absolute;top:3px}
@media(max-width:650px){#plots{gap:6px;font-size:12px}.grid{gap:1px}.grid span{border-radius:0}aside{padding:10px}#chart .line{grid-template-columns:44px 1fr 65px}}
</style>
<header>RNN &nbsp; / &nbsp; 256 → 288 → 320 <button id="lang">English</button></header>
<h1 id="title"></h1>
<p id="intro"></p>
<article><table id="t"></table></article>
<small id="hint"></small>
<h2 id="diff"></h2>
<p id="note"></p>
<section id="chart"></section>
<aside>
<nav><h2 id="pick"></h2><select aria-label="Seed" id="seed"></select></nav>
<div id="plots"></div>
<div id="key"></div>
<small id="foot"></small>
</aside>
<h2 id="stable"></h2>
<p id="test"></p>
<article><table id="audit"></table></article>
<script>
const {results,avg,audit,chosen}=RAW;
const $=id=>document.getElementById(id);
const tr=(ko,en)=>english?en:ko;
let english=false, seed=0;
const nums=results.high.map((_,i)=>i);
const table=(id,h,rows)=>$(id).innerHTML='<thead><tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody>';
function render(){
 document.documentElement.lang=tr('ko','en');
 $('lang').textContent=tr('English','한국어');
 const labels={hold:tr('256 유지','Hold 256'),reset:tr('256 · Adam 초기화','Reset Adam'),random:tr('무작위','Random'),high:tr('기울기 차이 큰 순','Largest gaps'),low:tr('기울기 차이 작은 순','Smallest gaps')};
 $('title').textContent=tr('어떤 가중치 묶음을 풀어야 할까?','Which groups should we untie?');
 $('intro').textContent=tr('같은 지점에서 시작해 180회 더 학습했습니다. 묶음을 푸는 세 방식은 두 차례에 걸쳐 각각 32개씩, 총 64개를 골랐습니다.','From a common checkpoint, each model trained for 180 more updates. Three policies each split 32 pairs twice, for 64 splits in total.');
 table('t',[tr('방식','Policy'),'GFLOP',tr('학습 초','Train s'),tr('그중 선택 초','Of which selection s'),tr('최대 MiB','Peak MiB'),'BPC ↓'],Object.keys(avg).map(m=>{
 const a=avg[m];
 return [labels[m],a.gflop.toFixed(2),a.step_seconds.toFixed(2),a.selection_seconds.toFixed(3),a.peak_mib.toFixed(2),a.test_bpc.toFixed(5)]}));
 $('hint').textContent=tr('8개 시드 평균입니다. 공통 학습 540회를 포함합니다. BPC가 낮을수록 네 칸 뒤의 글자를 더 잘 예측합니다.','Means across eight seeds include the shared first 540 updates. Lower BPC indicates better four-step character predictions.');
 const delta=nums.map(i=>results.high[i].test_bpc-results.random[i].test_bpc);
 const wins=delta.filter(d=>d<0).length;
 $('diff').textContent=tr('기울기 차이가 큰 순으로 고르면 무작위보다 나을까?','Does picking the largest gaps beat random selection?');
 $('note').textContent=tr('기울기 기준이 이긴 시드는 '+wins+'개입니다. 왼쪽은 기울기 기준, 오른쪽은 무작위가 더 정확합니다. 숫자는 두 방식의 BPC 차이입니다.', 'The gradient rule won on '+wins+' seeds. Left favors the gradient rule and right favors random selection. Numbers are paired BPC differences.');
 const scale=Math.max(...delta.map(Math.abs),1e-9);
 $('chart').innerHTML=delta.map((d,i)=>{
 const w=Math.abs(d)*48/scale;
 return '<div class="line"><span>'+tr('시드 ','Seed ')+i+'</span><div class="rail"><i style="left:'+(d<0?50-w:50)+'%;width:'+w+'%;background:'+(d<0?'#09665a':'#b44c22')+'"></i></div><b>'+(d>0?'+':'')+d.toFixed(5)+'</b></div>'}).join('');
 $('pick').textContent=tr('선택된 묶음','Selected pairs');
 $('seed').innerHTML=nums.map(i=>'<option value="'+i+'">'+tr('시드 ','Seed ')+i+'</option>').join('');
 $('seed').value=seed;
 $('plots').innerHTML=Object.keys(chosen).map(m=>{
 const [a,b]=chosen[m][seed];
 return '<div><b>'+labels[m]+'</b><div class="grid">'+Array.from({length:256},(_,i)=>'<span title="#'+i+'" class="'+(a.includes(i)?'first':b.includes(i)?'second':'')+'"></span>').join('')+'</div>'+results[m][seed].test_bpc.toFixed(5)+' BPC</div>'}).join('');
 $('key').innerHTML='<i class="first"></i>'+tr('540회 직후','After 540')+'<i class="second"></i>'+tr('630회 직후','After 630');
 $('foot').textContent=tr('한 칸은 뉴런 한 쌍입니다. 묶음 번호 0~255를 행 순서대로 표시했습니다. 회색은 끝까지 묶어 둔 쌍입니다.','Each cell is one neuron pair. IDs 0–255 run left to right, then down. Grey pairs stay tied.');
 $('stable').textContent=tr('다시 점수를 매기면 같은 묶음을 고를까?','Would another probe choose the same pairs?');
 $('test').textContent=tr('540회 시점에 한 가지 조건만 바꿔 상위 32개의 겹침을 측정했습니다. 독립적으로 무작위 선택하면 평균 4개가 겹칩니다.','At step 540 we changed one input to the score and counted repeated picks in the top 32. Independent random selections would share four on average.');
 table('audit',[tr('바꾼 조건','Change'),tr('평균 공통 개수','Mean overlap'),tr('평균 순위 상관','Mean rank correlation')],['new_noise','other_batches'].map((s,i)=>{
 const a=audit.filter(r=>r.change===s);
 const mean=k=>a.reduce((v,r)=>v+Number(r[k]),0)/a.length;
 return [i?tr('학습 샘플','Training examples'):tr('분할 시 작은 변화','Split perturbations'),mean('overlap_of_32').toFixed(2)+' / 32',mean('spearman').toFixed(3)]}));
}
$('lang').onclick=()=>{english=!english;render()};
$('seed').onchange=e=>{seed=Number(e.target.value);render()};
render();
</script>
</html>"""
Path("results.html").write_text(
    html.replace("RAW", json.dumps(raw, separators=(",", ":")))
)
