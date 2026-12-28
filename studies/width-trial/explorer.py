"""Rebuild a local bilingual HTML from the benchmark CSVs."""

import json
import sys
from pathlib import Path

from summarize import avg, metrics, suites


def pack(data):
    return {
        "summary": {m: avg(runs) for m, runs in data.items()},
        "detail": [
            {m: metrics(runs[i]) for m, runs in data.items()}
            for i in range(len(data["trial"]))
        ],
        "plans": [
            [
                [
                    int(r["width"]),
                    float(r["val_bpc"]),
                    int(r["other_width"] or 0),
                    float(r["other_val_bpc"] or 0),
                ]
                for r in rows
            ]
            for rows in data["trial"]
        ],
    }


raw = [pack(group) for group in suites(*sys.argv[1:])]
html = """<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RNN · Width trials</title>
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
#block{display:grid;grid-template-columns:repeat(var(--steps),minmax(0,1fr));gap:3px}
#block button{padding:5px 0;font-weight:600;font-size:14px;border:0;border-radius:4px}
#block .picked{outline:2px solid #30344d;outline-offset:1px}
#block .cell32{background:#d2e6db}
#block .cell128{background:#298475;color:white}
#block .cell256{background:#1f555c;color:white}
#block .cell512{background:#192944;color:white}
#block .split{box-shadow:inset 0 -6px #eab05f}
#block .stay{box-shadow:inset 0 -6px #916349}
#block .rowname{grid-column:1/-1;text-align:left;display:flex;justify-content:space-between;padding:4px 1px;font-size:13px;color:#4f625e}
#block .axis{font-size:11px;text-align:center;color:#4f625e}
#out{padding:13px;background:#fff;border-radius:6px;font-size:15px;margin:17px 0 0}
#block button:hover{outline:2px solid #293044}
aside{overflow:auto}
#band{min-width:var(--min)}
#out b{color:#0e5a50}
#legend strong{padding:0 8px;display:inline-block;margin-right:6px;border-bottom:5px solid #eab05f}
#legend strong+strong{border-color:#916349}
@media(max-width:700px){aside{padding:14px}#block button{font-size:12px}}
</style>
<header>RNN &nbsp; / &nbsp; 32 → 128 → 256 → 512 <button id="language">English</button></header>
<h1 id="title"></h1><p id="intro"></p>
<nav><button id="short">720</button><button id="long">1440</button><select id="which" aria-label="seed"></select></nav>
<article><table id="metrics"></table></article>
<small id="help"></small>
<aside>
<h2 id="hd"></h2>
<p id="legend"></p>
<article id="scroll" style="padding:10px">
<div id="band"><div id="block"></div></div>
</article>
<div id="out" aria-live="polite"></div>
</aside>
<h2 id="cost"></h2>
<p id="fees"></p>
<small id="tail"></small>
<script>
const raw=DATA_HERE;
let en=false,suite=0,seed=-1,j=0,k=0;
const t=(a,b)=>en?b:a;
const $=id=>document.getElementById(id);
function show(){
 const plan=raw[suite].plans[j], [width,bpc,other,alt]=plan[k];
 document.querySelectorAll('#block button').forEach(x=>x.classList.toggle('picked',x.id===('b'+j+'_'+k)));
 const before=k?plan[k-1][0]:32;
 const accepted=width>before;
 const action=other?(accepted?t('확장 채택','Split accepted'):t('기존 폭 유지','Split rejected')):t('비교 없이 학습','No trial');
 let msg='<b>'+t('시드 ','Seed ')+j+' · '+(k*60+1)+'–'+((k+1)*60)+' · '+action+'</b><br>';
 msg+=t('선택한 폭 ','Selected width ')+width+' · '+bpc.toFixed(5)+' '+t('검증 BPC','validation BPC');
 if(other){
    const gain=accepted?alt-bpc:bpc-alt;
    msg+='<br>'+t('탈락한 폭 ','Discarded width ')+other+' · '+alt.toFixed(5)+' '+t('검증 BPC','validation BPC');
    msg+='<br>'+t('확장으로 줄어든 BPC ','BPC reduction from growing ')+(gain>0?'+':'')+gain.toFixed(5)+t(' (채택 기준 ≥ 0.005)',' (accept at ≥ 0.005)');
 }
 $('out').innerHTML=msg;
}
function selectExample(){
 const plans=raw[suite].plans;
 j=seed<0?Math.max(0,plans.findIndex(p=>p.some(r=>r[0]>r[2]&&r[2]))):seed;
 const first=plans[j].findIndex(r=>r[2]&&r[0]>r[2]);
 k=first>=0?first:Math.max(0,plans[j].findIndex(r=>r[2]));
}
function render(){
 const a=raw[suite], b=seed<0?a.summary:a.detail[seed], count=a.plans.length;
 document.documentElement.lang=t('ko','en');
 $('language').textContent=t('English','한국어');
 $('title').textContent=t('언제 가중치 묶음을 풀어야 할까?','When should a model untie its weights?');
 $('intro').textContent=t('검증 성능이 정체되면 다음 60회를 두 폭으로 학습합니다. 폭을 늘려 검증 BPC가 0.005 이상 줄어들 때만 확장을 채택합니다.','When validation progress stalls, train both widths for the same next 60 updates. Accept the wider model if validation BPC falls by at least 0.005 relative to staying.');
 $('short').textContent=t('720회','720 updates');
 $('long').textContent=t('1,440회','1,440 updates');
 $('short').setAttribute('aria-pressed',suite===0);
 $('long').setAttribute('aria-pressed',suite===1);
 $('which').innerHTML=Array.from({length:count+1},(_,i)=>'<option value="'+(i-1)+'">'+(i?t('시드 ','Seed ')+(i-1):t('평균','Mean'))+'</option>').join('');
 $('which').value=seed;
 const names={trial:t('두 폭 비교','Paired trials'),schedule:t('예약 확장','Schedule'),plateau:t('정체 시 바로 확장','Grow on plateau'),fixed128:t('고정 128','Fixed 128'),fixed32:t('고정 32','Fixed 32')};
 const labels=[t('방식','Policy'),'GFLOP',t('전체 초','Total s'),t('최대 MiB','Peak MiB'),t('테스트 BPC ↓','Test BPC ↓')];
 let table='<thead><tr>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>';
 for(const [key,x] of Object.entries(b)) table+='<tr><td>'+names[key]+'</td><td>'+x.gflop.toFixed(2)+'</td><td>'+x.seconds.toFixed(2)+'</td><td>'+x.peak.toFixed(2)+'</td><td>'+x.bpc.toFixed(5)+'</td></tr>';
 $('metrics').innerHTML=table+'</tbody>';
 $('help').textContent=t('학습과 검증, 탈락 후보 비용을 포함합니다. BPC가 낮을수록 네 칸 뒤의 글자를 더 잘 예측합니다.','Includes training, validation and discarded candidates. Lower BPC means better four-step character predictions.');
 $('hd').textContent=t('두 폭 비교 방식의 실제 학습 경로','Widths chosen by the trial policy');
 $('legend').innerHTML='<strong>'+t('확장 채택','Accepted')+'</strong><strong>'+t('확장 기각','Rejected')+'</strong>'+t('한 칸은 60회입니다. 숫자를 눌러 두 후보의 점수를 비교하세요.','Each cell covers 60 updates. Select it to compare scores.');
 const grid=$('block'), len=a.plans[0].length;
 grid.style.setProperty('--steps',len);
 $('band').style.setProperty('--min',len*36+'px');
 grid.innerHTML='';
 for(let i=0;i<len;i++){let z=document.createElement('div');z.className='axis';z.textContent=(i+1)*60;grid.append(z)}
 a.plans.forEach((plan,i)=>{
   if(seed>=0&&seed!==i)return;
   let lab=document.createElement('div');
   lab.className='rowname';
   lab.textContent=t('시드 ','Seed ')+i;
   grid.append(lab);
   plan.forEach(([w,_,other],l)=>{
     const btn=document.createElement('button');
     btn.className='cell'+w+(other?(w>other?' split':' stay'):'');
     btn.id='b'+i+'_'+l;
     btn.textContent=w;
     btn.setAttribute('aria-label',lab.textContent+', '+((l+1)*60)+', '+w);
     btn.onclick=()=>{j=i;k=l;show()};
     grid.append(btn);
   });
 });
 show();
 $('scroll').scrollLeft=Math.max(0,$('b'+j+'_'+k).offsetLeft-$('block').offsetLeft-$('scroll').clientWidth*0.65);
 $('cost').textContent=t('비교에 든 비용','What did the trials cost?');
 const x=b.trial,scale=seed<0?count:1;
 $('fees').textContent=t('총 '+Math.round(x.trials*scale)+'번 비교해 '+Math.round(x.accepts*scale)+'번 확장했습니다. 한 실행에서 탈락 후보의 학습·검증과 결정 처리에 든 시간은 '+x.extra_time.toFixed(2)+'초, 추가 행렬곱은 '+x.extra_gflop.toFixed(2)+' GFLOP입니다.',Math.round(x.accepts*scale)+' splits accepted in '+Math.round(x.trials*scale)+' trials. Discarded branches and decision handling cost '+x.extra_time.toFixed(2)+' seconds and '+x.extra_gflop.toFixed(2)+' GFLOP per run.');
 $('tail').textContent=t('검증용 4,096글자만으로 선택했습니다. 테스트 111,456글자는 각 실행이 끝나고 한 번만 평가했습니다.','Decisions use 4,096 validation targets. Each run scores 111,456 test targets once at the end.');
}
$('language').onclick=()=>{en=!en;render()};
$('short').onclick=()=>{suite=0;selectExample();render()};
$('long').onclick=()=>{suite=1;selectExample();render()};
$('which').onchange=e=>{seed=Number(e.target.value);selectExample();render()};
selectExample();render();
</script>
</html>"""
Path("results.html").write_text(
    html.replace("DATA_HERE", json.dumps(raw, separators=(",", ":")))
)
