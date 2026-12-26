/* A comparison of constant-budget schedules, plus a fresh counter sandbox. */
(function(L){
  'use strict';
  let cohort=new URLSearchParams(location.search).get('noise')==='20'?'noisy':'clean',lengthIndex=10;
  const events=[];
  const selection={clean:null,noisy:null};
  const $=id=>document.getElementById(id);
  L.renderCompact=function(entry,t,percent,pp,cells,metricName){
    const result=entry.result, c=result.cohorts[cohort], s=c.scores;
    const exam=entry.screen.results;
    const names={
      Full:t('完整磨合','Full training'),Stop800:t('示范后固定','Freeze at 1,600'),Short:t('缩短示范','Freeze at 700')
    };
    const cap=percent(1-c.p,0);
    function schedule(arm,i){
      const length=[5000,1600,700][i], demo=i===2?700:1600;
      return '<div class="budget"><strong>'+names[arm]+'</strong><div class="budget-track" aria-hidden="true">'+
        '<i style="width:'+demo/50+'%"></i><i style="width:'+(length-demo)/50+'%"></i></div>'+
        '<span>'+length.toLocaleString('en')+t(' 次调整',' adaptive trials')+'</span>'+
        '<span>'+result.packedBytes[arm]+t(' 字节',' bytes')+'</span></div>';
    }
    const summary=[[
      t('方案','Schedule'),t('前 1,600 次','First 1,600'),t('全程成功率','All 5,000'),
      'N','W',t('N 未达上限','N below max'),t('低分方向','Low directions')
    ]];
    for(const arm of result.arms){
      const v=s[arm];
      summary.push([names[arm],percent(v.first1600),percent(v.success),percent(v.N),percent(v.W),v.miss+' / 240',v.lowDirections+' / 240']);
    }
    const {primary,freeze,duration}=c.comparisons;
    const after=freeze.paired.success,shorter=duration.paired.success;
    const directions=[];
    for(let j=c.p?720:0;j<(c.p?1440:720);j+=3){
      const [full,long,short]=entry.rows.slice(j,j+3);
      directions.push({full,long,short,loss:short.hits-long.hits});
    }
    const weakest=directions.reduce((a,b)=>b.short.W<a.short.W?b:a);
    const setback=directions.reduce((a,b)=>b.loss<a.loss?b:a);
    if(selection[cohort]===null)selection[cohort]=directions.indexOf(weakest);
    const choices=directions.filter((_,i)=>!(i%2)).map(({short:u},i)=>
      '<option value="'+i+'">'+(u.i+1)+'</option>').join('');
    const conditions=[['',t('均值差','Mean gap'),t('95% 区间','95% interval'),t('下限须高于','Lower limit above')]];
    for(const m of ['N','W','success']){
      const g=primary.paired[m];
      const title=m==='success'?t('全程','Full horizon'):metricName(m);
      conditions.push([title,pp(g.mean,3),'['+pp(g.lo,3)+', '+pp(g.hi,3)+']',
        (primary.passed[m]?'✓ ':'× ')+pp(primary.thresholds[m])]);
    }
    const risks=arm=>[s[arm].lowDirections,s[arm].anyLowPairs,s[arm].lowPairMeans].join(' / ');
    const wasOpen=id=>$(id)?.open?' open':'';
    const card=$('compact');
    card.innerHTML='<div class="row-head"><h2>'+t('072 · 第 700 次就能停止学习吗？','072 · Can learning stop after 700 trials?')+
      '</h2><label>'+t('全程噪声','Noise throughout')+' <select id="compact-cohort"><option value="clean">0%</option>'+
      '<option value="noisy">20%</option></select></label></div>'+
      '<p class="note">'+t('每种方法都实际互动 5,000 次，先轮流示范。完整磨合在示范后继续更新，另两种方法直接固定首选动作。每个噪声条件各 120 对新样本。原搭档都按原来的概率选。',
      'All schedules ran for 5,000 interactions, starting with alternating demonstrations. Full training continues to update the policy. The other two schedules freeze top actions after the demonstrations. Each noise level has 120 fresh pairs. Original partners keep sampling.')+'</p>'+
      '<div class="budget-panel"><div class="budget-key"><span>'+t('轮流示范','Demonstrate')+'</span>'+
      '<span>'+t('继续学习','Keep learning')+'</span><span>'+t('固定动作','Fixed actions')+'</span></div>'+
      result.arms.map(schedule).join('')+'</div>'+
      '<p class="note">'+t('字节数是示范期间每方额外保存的紧凑状态，不计程序、临时运算和公共时钟。两人需提前约好示范顺序和如何处理冲突。固定后每人只需记 8 个动作，理论上可压到 3 字节。',
        'Bytes measure each role’s packed state during demonstrations, excluding code, temporary calculations and the shared clock. Both parties agree on the order and the conflict rule. A frozen eight-action map fits in three bytes.')+'</p>'+
      cells(summary,'id="compact-scores" aria-label="'+t('三种磨合时长','Three schedules')+'"')+
      '<p class="compact-result" id="compact-observation" aria-live="polite">'+
      t('700 次后固定，相对完整磨合','Freeze at 700 vs full training')+' · N '+pp(primary.paired.N.mean)+
      ' · W '+pp(primary.paired.W.mean)+' · '+t('全程 ','Overall ')+pp(primary.paired.success.mean)+'</p>'+
      '<p class="note" id="compact-split">'+t(
        '保持示范时长，只在示范后固定动作，全程成功率变化 '+pp(after.mean,3)+'。再把示范从 1,600 次减到 700 次，额外变化 '+pp(shorter.mean,3)+
          '。短方案最低的旧侧 W 为 '+percent(s.Short.minW)+'，随机猜测是 12.50%。',
        'Freezing after the original demonstrations changed overall success by '+pp(after.mean,3)+'. Shortening them from 1,600 to 700 added '+
          pp(shorter.mean,3)+'. The lowest W with the short schedule was '+percent(s.Short.minW)+'. Chance is 12.50%.')+'</p>'+
      '<p class="note">'+t('这一批 N 的理论上限为 '+cap+'。缩短示范后，有 '+s.Short.estimateError+
        ' 个方向推错了原有暗号，'+s.Short.disagreement+' 个方向未达成一致，'+s.Short.different+' 个方向的最终选择与完整磨合不同。',
        'The ceiling on N is '+cap+'. With the shorter schedule, the roles misestimated a code in '+s.Short.estimateError+
        ' directions, disagreed in '+s.Short.disagreement+' and finished with choices different from full training in '+s.Short.different+'.')+'</p>'+
      '<details id="compact-tests"'+wasOpen('compact-tests')+'><summary>'+t('核对六项门槛及低分计数','Inspect six conditions and the low counts')+'</summary>'+
      '<p class="note">'+t('下表显示这一批的配对差。最终判定需要无噪声和 20% 噪声各过三项，且三类低分计数都不增加。',
      'The table shows paired differences in this cohort. Both cohorts must clear all three conditions without increasing any low count.')+
      ' <strong>'+(result.recommend?t('全部满足。','All conditions met.'):t('未全部满足。','Some conditions failed.'))+'</strong></p>'+
      cells(conditions,'id="compact-ci" aria-label="'+t('早停的区间','Early-stop intervals')+'"')+
      '<p class="note">'+t('依次为低分方向、任一方向低分的队伍对数、双向均值低分的队伍对数。完整磨合 → 缩短示范 ',
        'Low directions, pairs with any low direction, then low pair means. Full training → shorter schedule ')+risks('Full')+' → '+risks('Short')+'</p></details>'+
      '<details id="compact-pairs"'+wasOpen('compact-pairs')+'><summary>'+
        t('缩短示范，哪些搭档吃亏了？','Which pairs lost out with fewer demonstrations?')+'</summary>'+
      '<p class="note" id="compact-duration">'+t(
        '只比较两种固定方案。按每对两个方向的平均成功率，缩短示范后 '+shorter.wins+' 对提高，'+shorter.losses+' 对降低，'+
          (c.n-shorter.wins-shorter.losses)+' 对持平。配对差的 95% 区间为 ['+pp(shorter.lo,3)+', '+pp(shorter.hi,3)+']。下方每次看一个方向。',
        'Compare the two frozen schedules. Averaged over both directions, '+shorter.wins+' pairs improved, '+shorter.losses+' declined and '+
          (c.n-shorter.wins-shorter.losses)+' tied. The paired 95% interval is ['+pp(shorter.lo,3)+', '+pp(shorter.hi,3)+']. Inspect one direction below.')+'</p>'+
      '<div class="counter-actions compact-select"><label>'+t('队伍对','Pair')+' <select id="compact-pair">'+choices+'</select></label>'+
      '<label>'+t('方向','Direction')+' <select id="compact-dir"><option>AB</option><option>BA</option></select></label>'+
      '<button type="button" id="compact-weak">'+t('短方案最低 W','Lowest W at 700')+'</button>'+
      (setback.loss<0?'<button type="button" id="compact-cost">'+t('缩短后损失最多','Largest loss from shortening')+'</button>':'')+
      '</div><div aria-live="polite" id="compact-detail"></div></details>'+
      '<details id="compact-lengths"'+wasOpen('compact-lengths')+'><summary>'+
      t('在旧样本中，为什么选每人 350 次？','Why choose 350 demonstrations per role?')+'</summary>'+
      '<p class="note">'+t('只使用 071 的旧样本。按相同随机流从头试 15 种时长。要在两种噪声下都推对旧暗号、得到和 800 次一样的分配，并且更长的所有备选也满足条件。这里的对数没有重复加到 072。下方可试任一时长。',
        'Revisit 071 only. Try 15 lengths on the original random streams. The chosen length and every longer option must recover both codes and reproduce the 800-trial assignment under both noise settings. These pairs are excluded from 072. Try any length below.')+'</p>'+
      '<div class="compact-range"><label for="compact-time">'+t('每人示范','Trials per role')+'</label>'+
      '<input type="range" min="0" max="14" step="1" id="compact-time" value="'+lengthIndex+'">'+
      '<output id="compact-value" for="compact-time"></output></div><div id="compact-screen" aria-live="polite"></div></details>'+
      '<details id="compact-demo"'+wasOpen('compact-demo')+'><summary>'+t('试试 16 字节怎样代替整张计数表','Try the 16-byte counter')+'</summary>'+
      '<p class="note">'+t('这里只演示一行，和上面的实验分开。每次按当前最高分选择，平分时从 1 起依次考虑。答对加 2，答错减 1。压缩版记住当前动作、还可抵消多少次答错，以及原来的首选。',
        'Try a fresh row, separate from the archived trials. Choose the highest score, starting at 1 for ties. A hit adds 2 and a miss subtracts 1. The compact version stores the action, credit against misses and the original favorite.')+'</p>'+
      '<div class="counter-row" id="compact-row"></div><div id="compact-state" aria-live="polite"></div>'+
      '<div class="counter-actions"><button type="button" id="compact-hit">'+t('答对 +2','Hit +2')+'</button>'+
      '<button type="button" id="compact-miss">'+t('答错 −1','Miss −1')+'</button>'+
      '<button type="button" id="compact-reset">'+t('重来','Reset')+'</button></div></details>'+
      '<p class="note"><a download href="reports/v080_compact.csv">'+t('逐方向明细 CSV','Directions CSV')+
      '</a> · <a href="configs/v080/compact.md">'+t('筛选和确认方案','Screen and test design')+'</a> · '+
      '<a download href="configs/v080/compact.selected.json">'+t('15 种时长 JSON','All 15 lengths JSON')+'</a></p>';
    $('compact-cohort').value=cohort;
    $('compact-cohort').onchange=e=>{
      cohort=e.target.value;
      L.renderCompact(entry,t,percent,pp,cells,metricName);
      $('compact-cohort').focus({preventScroll:true});
    };
    function showDirection(index){
      selection[cohort]=index;
      const {full,long,short,loss}=directions[index];
      $('compact-pair').value=String(Math.floor(index/2));
      $('compact-dir').value=short.direction;
      const values=[[t('方案','Schedule'),t('前 1,600 次答对','Hits by 1,600'),t('全程答对','Hits in 5,000'),'N','S','R','W']];
      for(const r of [full,long,short]){
        values.push([names[r.arm],r.hits1600,r.hits,...['N','S','R','W'].map(m=>percent(r[m]))]);
      }
      const signed=n=>(n>0?'+':'')+n;
      const info=t('第 '+(short.i+1)+' 对 '+short.direction+' · 种子 '+short.A+' / '+short.B,
        'Pair '+(short.i+1)+' '+short.direction+' · Seeds '+short.A+' / '+short.B);
      const msg=t('相对完整磨合，短方案答对次数变化 '+signed(short.hits-full.hits)+'。相对示范 1,600 次后固定，变化 '+signed(loss)+'。',
        'The short schedule changed hits by '+signed(short.hits-full.hits)+' vs full training and '+signed(loss)+' vs freezing at 1,600.');
      $('compact-detail').innerHTML='<p class="note"><strong id="compact-identity">'+info+'</strong></p>'+
        cells(values,'id="compact-individual" aria-label="'+t('同一方向的三种方案','Three schedules for this direction')+'"')+
        '<p class="note">'+msg+'</p>';
    }
    $('compact-pair').onchange=$('compact-dir').onchange=()=>
      showDirection(2*Number($('compact-pair').value)+$('compact-dir').selectedIndex);
    $('compact-weak').onclick=()=>showDirection(directions.indexOf(weakest));
    if($('compact-cost'))$('compact-cost').onclick=()=>showDirection(directions.indexOf(setback));
    showDirection(selection[cohort]);
    function screening(){
      const r=exam[lengthIndex];
      $('compact-value').textContent=r.length;
      $('compact-time').setAttribute('aria-valuetext',String(r.length));
      const rows=[[t('噪声','Noise'),t('估计错误','Wrong code'),t('未达成一致','Disagreement'),t('与 800 次分配不同','Different vs 800')]];
      for(const key of ['clean','noisy']){
        const v=r[key];
        rows.push([key==='clean'?'0%':'20%',...[v.wrong,v.disagree,v.different].map(n=>n+' / 160')]);
      }
      $('compact-screen').innerHTML=cells(rows,'aria-label="'+t('两批旧样本的错误方向数','Errors per direction in both cohorts')+'"');
    }
    $('compact-time').oninput=e=>{lengthIndex=Number(e.target.value);screening();};
    function demo(){
      const v=L.demoCounters(events);
      $('compact-row').innerHTML=v.full.map((x,k)=>'<div class="'+(k===v.action?'selected':'')+'">'+
        '<span>'+(k+1)+'</span><strong>'+x+'</strong></div>').join('');
      $('compact-state').textContent=t('下一次选 '+(v.action+1)+' · 余量 '+v.credit+' · 已试 '+events.length+' / 350',
        'Next choice '+(v.action+1)+' · Credit '+v.credit+' · Tried '+events.length+' / 350');
      $('compact-hit').disabled=$('compact-miss').disabled=events.length>=350;
    }
    $('compact-hit').onclick=()=>{events.push(1);demo();};
    $('compact-miss').onclick=()=>{events.push(0);demo();};
    $('compact-reset').onclick=()=>{events.length=0;demo();};
    screening();
    demo();
  };
})(window.SignalLab);
