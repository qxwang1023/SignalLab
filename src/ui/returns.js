/* Local playback of bank choices and outcomes. The selection rule never sees the labels shown here. */
(function () {
  'use strict';
  const store=window.SIGNALLAB_RETURNS;
  const $=id=>document.getElementById(id);
  const params=new URLSearchParams(location.search);
  let en=params.get('lang')==='en';
  const t=(zh,english)=>en?english:zh;
  const percent=(x,n=2)=>(x*100).toFixed(n)+'%';
  function diff(x) {
    const shown=(x*100).toFixed(2);
    const value=x!==0 && Number(shown)===0?'≈0.00':(x>0?'+':'')+shown;
    return value+t(' 个百分点',' pp');
  }
  const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const studies=['063','064','065','066'];
  const state={block:'063',arm:'',ref:'Current',i:0,d:'AB',at:0};
  let report, detail, trace, ticks, segments;
  function option(value,caption,selected,disabled=false) {
    return '<option value="'+esc(value)+'"'+(selected===value?' selected':'')+(disabled?' disabled':'')+'>'+esc(caption)+'</option>';
  }
  function armName(name) {
    const label={
      Current:t('只用新暗号','New only'),Original:t('只用旧暗号','Old only'),
      Known:t('告知身份','Given identity'),Toggle:t('失败就切换','Flip on failure')
    }[name];
    return label?label+' · '+name:name+t(' · 入选规则',' · Selected');
  }
  const title=b=>b+' · '+({
    '063':t('常规回访','Standard visits'),'064':t('20% 噪声','20% noise'),
    '065':t('短回访','Short visits'),'066':t('短回访加噪声','Short visits with noise')
  })[b];
  function keyName(k) {
    return ({
      total:t('全程成功率','All interactions'),N:t('新搭档','New partner'),W:t('旧搭档较差侧','Weaker old role'),
      first:t('换人后第 1 次','First tick'),first8:t('换人后前 8 次','First 8 ticks'),later:t('第 9 次起','After 8 ticks'),
      bank:t('选对暗号表','Bank matches'),falseRate:t('误切换','False changes'),
      S:t('发送方回访','Sender return'),R:t('接收方回访','Receiver return'),floor:t('三者取低','Worst of three')
    })[k];
  }
  function unpack(raw,n) {
    const bytes=atob(raw);
    if (bytes.length!==Math.ceil(n/2) || n%2 && bytes.charCodeAt(bytes.length-1)>15) throw Error('Invalid trace length');
    return Uint8Array.from({length:n},(_,j)=>(bytes.charCodeAt(j>>1)>>((j&1)*4))&15);
  }
  function score(schedule, values) {
    let now=0,old=0,n=0,s=0,r=0,at=0,hit8=0,cost8=0,h1=0,c1=0,late=0,lc=0,matching=0,falseChange=0;
    for (const [segment,[current,count]] of schedule.entries()) {
      for (let i=0;i<count;i++,at++) {
        const code=values[at], a=code>>2&1, b=code>>3;
        if (current) {
          if (a!==b) throw Error('Inconsistent reward');
          now++; n+=a;
        } else { old++; s+=a; r+=b; }
        const h=current?a:a+b, cost=2-current;
        if (segment && !i) { h1+=h; c1+=cost; }
        if (segment && i<8) { hit8+=h; cost8+=cost; }
        if (segment && i>=8) { late+=h; lc+=cost; }
        for (let role=0;role<=1;role++) {
          if (((code>>role)&1)===current) {
            matching++;
            if (i<count-1 && (((values[at+1]^code)>>role)&1)) falseChange++;
          }
        }
      }
    }
    return {N:n/now,S:s/old,R:r/old,W:Math.min(s,r)/old,floor:Math.min(n/now,s/old,r/old),
            total:(n+s+r)/(now+2*old),first:h1/c1,first8:hit8/cost8,later:late/lc,bank:matching/(2*at),
            falseRate:falseChange/(2*(at-schedule.length))};
  }
  function validate() {
    if (store?.schema!=='return-deployment-1') throw Error('Missing timeline data');
    const sel=store.blocks['062'].result.selection;
    if ((sel.all.find(x=>x.eligible)?.arm||null)!==sel.winner || sel.qualified!==sel.all.filter(x=>x.eligible).length) {
      throw Error('Invalid selection');
    }
    for (const b of studies) {
      const data=store.details[b], r=store.blocks[b].result;
      if (r.block!==b || r.n!==data.samples.length || r.candidate!==(sel.winner||'Toggle')) throw Error('Invalid sample');
      if (r.n!==(Number(b)<65?80:40)||r.noiseP!==(Number(b)%2===0 ? .2 : 0)||
          r.lengths.join(',')!==(Number(b)<65?'64,192':'8,24')) throw Error('Incorrect study conditions');
      const totals={}, byDirection={};
      for (const name of Object.keys(r.scores)) { totals[name]={}; byDirection[name]=[]; }
      for (const [i,row] of data.samples.entries()) for (const d of ['AB','BA']) {
        const seed=310001+(Number(b)-63)*10000+i*10;
        if (row.teams.A!==seed||row.teams.B!==seed+2000) throw Error('Inconsistent return team');
        const {schedule,traces}=row.directions[d];
        if (schedule.length!==12 || schedule.some(([c,n],j)=>![0,1].includes(c)||!Number.isInteger(n)||
          n<r.lengths[0]||n>r.lengths[1]||j>0&&schedule[j-1][0]===c)) throw Error('Invalid timing');
        const n=schedule.reduce((v,a)=>v+a[1],0);
        for (const arm of Object.keys(totals)) {
          const values=score(schedule,unpack(traces[arm],n));
          byDirection[arm].push(values);
          for (const [k,x] of Object.entries(values)) totals[arm][k]=(totals[arm][k]??0)+x;
        }
      }
      for (const [arm,values] of Object.entries(totals)) for (const [k,x] of Object.entries(values)) {
        if (!(Math.abs(x/(2*r.n)-r.scores[arm][k])<1e-10)) throw Error('Inconsistent '+b+' '+arm+' '+k);
      }
      for (const arm of Object.keys(totals)) profile(b,arm,'all');
      const selected=r.candidate;
      const paired=(arm,k,j)=>(byDirection[arm][2*j][k]+byDirection[arm][2*j+1][k])/2;
      for (const ref of ['Known','Toggle','Current','Original']) {
        for (const metric of Object.keys(totals[selected])) {
          const contrasts=Array.from({length:r.n},(_,j)=>paired(selected,metric,j)-paired(ref,metric,j));
          const center=contrasts.reduce((a,b)=>a+b,0)/r.n;
          const se=Math.sqrt(contrasts.reduce((s,x)=>s+(x-center)**2,0)/(r.n*(r.n-1)));
          const half=se*(r.n===80?1.9904502102301285:2.022690920036761);
          const v=r.vs[ref][metric];
          if (!(Math.abs(v.mean-center)<1e-10&&Math.abs(v.lo-center+half)<1e-10&&Math.abs(v.hi-center-half)<1e-10)) {
            throw Error('Inconsistent paired difference '+b+' '+ref+' '+metric);
          }
        }
      }
      const registered=b==='063'||b==='064';
      const margin=b==='063'?-.05:-.08;
      if (Boolean(r.tests)!==Boolean(registered&&sel.winner)||r.tests&&
          (r.thresholds.Current.total!==.1 || r.thresholds.Current.W!==.1 ||
          !['N','W','total'].every(k=>r.thresholds.Known[k]===margin))) throw Error('Inconsistent return criteria');
      if (r.tests) {
        const checks=[];
        for (const [ref,gates] of Object.entries(r.thresholds)) for (const [k,cut] of Object.entries(gates)) {
          const v=r.vs[ref][k], ok=v.lo>cut;
          checks.push(ok);
          if (r.tests[ref+'_'+k]!==ok || Math.abs(r.scores[r.candidate][k]-r.scores[ref][k]-v.mean)>1e-10) {
            throw Error('Invalid interval');
          }
        }
        if (checks.length!==5 || r.passed!==checks.every(Boolean)) throw Error('Invalid decision');
      } else if (r.passed!==null) throw Error('Unexpected decision');
    }
  }
  function select(b) {
    state.block=b; report=store.blocks[b].result; detail=store.details[b];
    state.arm=report.candidate; state.ref='Current'; state.i=0; state.d='AB';
    prepare(true);
  }
  function prepare(reset) {
    const study=detail.samples[state.i].directions[state.d];
    ticks=[]; segments=[]; trace={};
    for (const [number,[current,n]] of study.schedule.entries()) {
      segments.push({start:ticks.length,n,current});
      for (let i=0;i<n;i++) ticks.push({number,current,i});
    }
    for (const arm of [state.arm,state.ref]) trace[arm]=unpack(study.traces[arm],ticks.length);
    if (reset) state.at=segments[1].start;
  }
  function intro() {
    document.documentElement.lang=en?'en':'zh-CN';
    document.title='SignalLab · '+t('隐藏搭档身份','Hidden partners');
    $('skip').textContent=t('跳到结果','Skip to results');
    $('language').textContent=en?'中文':'EN';
    $('language').lang=en?'zh-CN':'en';
    $('language').setAttribute('aria-label',en?'切换中文':'Switch to English');
    $('mast-title').textContent=t('隐藏搭档身份','Hidden partners');
    $('home').textContent=t('训练台','Lab');
    $('partners-link').textContent=t('换人实验','Partners');
    $('home').href=$('brand').href='index.html?lang='+(en?'en':'zh');
    $('partners-link').href='partners.html?lang='+(en?'en':'zh');
    $('intro').innerHTML='<div><div class="kicker">SignalLab &nbsp; / &nbsp; 08 &nbsp; · &nbsp; '+
      t('搭档识别','Partner recognition')+'</div><h1>'+t('换人没提示，暗号还对吗？','Can feedback reveal a partner switch?')+
      '</h1><p class="sub">'+t('每一方都记得两套暗号。现在随机切换搭档，只凭自己的输入和成败反馈，什么时候该换一套？',
        'Both players remember two codes. Partners change without warning. When should a player switch codes using only local input and feedback?')+
      '</p></div><div class="about"><a href="#timeline">'+'<span class="long-nav">'+t('逐次回放 ↓','Replay the switches ↓')+'</span><span class="short-nav">'+t('回放 ↓','Replay ↓')+'</span>'+'</a><a href="#recovery">'+
      '<span class="long-nav">'+t('换人后的前八次 ↓','First eight ticks ↓')+'</span><span class="short-nav">'+t('前八次 ↓','First 8 ↓')+'</span>'+'</a><a href="#calibration">'+
      '<span class="long-nav">'+t('换表速度与噪声 ↓','Switching speed and noise ↓')+'</span><span class="short-nav">'+t('噪声变化 ↓','Noise ↓')+'</span>'+'</a><a href="#screening">'+
      '<span class="long-nav">'+t('看 20 条规则如何筛选 ↓','Inspect the 20 rules ↓')+'</span><span class="short-nav">'+t('筛选 ↓','Rules ↓')+'</span>'+'</a></div>';
  }
  function controls() {
    const names=Object.keys(report.scores);
    $('controls').innerHTML='<label>'+t('实验条件','Study')+'<select id="scenario">'+studies.map(b=>option(b,title(b),state.block)).join('')+
      '</select></label>'+['arm','ref'].map((k,j)=>'<label>'+(j?t('参照方法','Reference'):t('观察方法','Method'))+
      '<select id="'+k+'">'+names.map(a=>option(a,armName(a),state[k],a===state[j?'arm':'ref'])).join('')+'</select></label>').join('');
    for (const id of ['scenario','arm','ref']) $(id).onchange=e=>{
      if (id==='scenario') select(e.target.value);
      else { state[id]=e.target.value; prepare(false); }
      render(); $(id).focus({preventScroll:true});
    };
  }
  function totals() {
    const arm=report.scores[state.arm],ref=report.scores[state.ref];
    const context=[report.n+t(' 对队伍',' pairs'),t('每个方向 12 段','12 segments per direction'),
      t('每段 ','Each segment ')+report.lengths.join('–')+t(' 次',' ticks'),
      t('噪声 ','Noise ')+percent(report.noiseP,0),t('每方存储 ','Packed bits ')+report.bits[state.arm].join(' / ')+t(' 位（发 / 收）',' (S / R)')];
    let head='',text='';
    if (state.arm==='Known') {
      head=t('已告知搭档身份','Partner identity supplied');
      text=t('每次行动前都能读到正确身份，用于估算事先知道搭档的价值。',
        'The controller receives the identity before each action. This measures the value of that information.');
    } else if (state.arm==='Original'||state.arm==='Current') {
      head=t('固定使用一套暗号','One fixed code');
      text=t('这组对照全程只用同一套暗号。比较时，各方法遇到相同的换人顺序和时长。',
        'This control never changes its code. All methods see the same schedule and durations.');
    } else {
      const rule=detail.rules[state.arm];
      head=esc(state.arm);
      text=t('按旧表、新表的顺序，发送方切表门槛为 ','In old / new bank order, the sender switches at ')+rule.sender.join(' / ')+
        t('，接收方为 ','. Receiver thresholds are ')+rule.receiver.join(' / ')+t('。失败时加 1，','. Add one for each failure. ')+
        (rule.consecutive?t('成功时清零。','Reset on success. '):t('成功时减 1，最低为零。','Subtract one on success, stopping at zero. '))+
        (rule.skip_equal?t('两张表给出相同动作时不计数。','Ignore inputs where both banks agree. '):'')+
        t('达到门槛就换表并清零。','Switch at the threshold and clear the counter.');
    }
    $('summary').innerHTML='<div class="context"><span class="tag '+(report.passed===null?'caution':'')+'">'+
      (report.passed===null?t('压力测试','Stress test'):t('独立验证','Independent test'))+'</span>'+
      context.map(v=>'<span>'+v+'</span>').join('')+'</div><div class="metrics">'+
      ['total','N','W','first8'].map(k=>'<div class="metric '+(k==='total'?'highlight':'')+'" data-amount="'+k+
        '"><div class="label">'+keyName(k)+'</div><div class="value">'+percent(arm[k])+'</div><div class="diff"><b class="'+
        (arm[k]<ref[k]?'loss':'')+'">'+diff(arm[k]-ref[k])+'</b> <span>'+esc(state.ref)+' '+percent(ref[k])+'</span></div></div>').join('')+
      '</div><div class="insight"><strong>'+head+'</strong>'+text+'</div>';
  }
  function timeline() {
    const pair=detail.samples[state.i];
    $('timeline').innerHTML='<div class="row-head"><div><h2>'+t('换人瞬间','At the switch')+'</h2><p class="note">'+
      t('时间线展示真实身份，只有 Known 方法提前看得到。默认停在第一次换人的第一步。',
        'The timeline reveals identity to you. Only Known sees it in advance. Replay starts on the first tick after a change.')+
      '</p></div><div class="pair-tools"><label class="flex">'+t('队伍','Pair')+'<select id="pair">'+detail.samples.map((p,i)=>
        option(String(i),'#'+String(i+1).padStart(3,'0'),String(state.i))).join('')+'</select></label>'+
      '<div class="switcher" role="group" aria-label="'+t('方向','Direction')+'">'+['AB','BA'].map(d=>'<button id="dir-'+d+
        '" aria-pressed="'+(d===state.d)+'">'+d+'</button>').join('')+'</div></div></div>'+
      '<div id="track" class="track">'+segments.map((x,i)=>'<button class="'+(x.current?'new-bank':'old-bank')+
        '" data-section="'+i+'" style="flex-grow:'+x.n+'" aria-label="'+
        t('第 '+(i+1)+' 段','Segment '+(i+1))+t(x.current?' 新搭档':' 原搭档',x.current?' new partner':' original partner')+
        ' · '+x.n+'">'+(i+1)+'</button>').join('')+'</div>'+
      '<div class="row-head"><div class="keys"><span>'+t('原搭档','Original partner')+'</span><span>'+t('新搭档','New partner')+
      '</span></div><span class="note" id="seeds">A '+pair.teams.A+' · B '+pair.teams.B+'</span></div>'+
      '<div class="row-head tick-name"><h3 id="where"></h3><span id="clock-value" class="note"></span></div>'+
      '<div class="flex axis-tools"><button id="prev" aria-label="'+t('上一次','Previous tick')+'">←</button>'+
      '<input type="range" id="clock" min="0" max="'+(ticks.length-1)+'" value="'+state.at+'" aria-label="'+t('选择回合','Select tick')+'">'+
      '<button id="next" aria-label="'+t('下一次','Next tick')+'">→</button>'+
      '<button id="next-switch">'+t('下次换人','Next switch')+'</button></div>'+
      '<div class="observations" id="observations" aria-live="polite"></div>'+
      '<div class="outcome-key"><span id="tick-window"></span>'+
      ['hit-2','hit-1','hit-0','cursor'].map((cls,i)=>'<span><i class="'+cls+'" aria-hidden="true"></i>'+
        t(['都对','一对一错','都错','当前'][i],['Both hit','One hit','Both miss','Current'][i])+'</span>').join('')+'</div>'+
      '<p class="note">'+t('新搭档共同完成一次互动，共享结果。回访时两人分别找回自己的原搭档，各自完成一次互动。选错表仍可能答对。',
        'With the new partner, both active players share one result. On return, each plays once with their own original teammate. A mismatched bank can still work.')+'</p>';
    $('pair').onchange=e=>{state.i=Number(e.target.value); prepare(true); timeline(); $('pair').focus({preventScroll:true});};
    for (const d of ['AB','BA']) $('dir-'+d).onclick=()=>{state.d=d; prepare(true); timeline(); $('dir-'+d).focus({preventScroll:true});};
    $('track').onclick=e=>{
      const btn=e.target.closest('[data-section]');
      if (btn) update(segments[Number(btn.dataset.section)].start);
    };
    $('clock').oninput=e=>update(Number(e.target.value));
    $('next-switch').onclick=()=>update(segments[(ticks[state.at].number+1)%segments.length].start);
    $('prev').onclick=()=>update(state.at-1);
    $('next').onclick=()=>update(state.at+1);
    update(state.at);
  }
  function update(i) {
    state.at=Math.max(0,Math.min(i,ticks.length-1));
    const current=ticks[state.at], n=current.number;
    $('where').textContent=t('第 '+(n+1)+' 段','Segment '+(n+1))+' · '+
      t(current.current?'新搭档':'原搭档',current.current?'New partner':'Original partner')+
      ' · '+t('第 '+(current.i+1)+' 次','Tick '+(current.i+1))+' / '+segments[n].n;
    $('clock-value').textContent=t('全程进度 ','Position ')+(state.at+1)+' / '+ticks.length;
    $('clock').value=state.at;
    $('clock').setAttribute('aria-valuetext',$('where').textContent);
    document.querySelectorAll('[data-section]').forEach(button=>button.setAttribute('aria-pressed',Number(button.dataset.section)===n));
    $('next-switch').textContent=n===segments.length-1?t('回到开头','Restart'):t('下次换人','Next switch');
    $('prev').disabled=state.at===0;
    $('next').disabled=state.at===ticks.length-1;
    const shown=Math.min(24,segments[n].n);
    const start=Math.min(Math.max(0,current.i-12),segments[n].n-shown);
    const span=(start+1)+'–'+(start+shown);
    $('tick-window').textContent=t('本段第 '+span+' 次','Ticks '+span+' in segment');
    $('observations').innerHTML=[state.arm,state.ref].map((name,j)=>{
      const event=trace[name][state.at];
      const lines=[0,1].map(role=>{
        const bank=event>>role&1, hit=event>>(role+2)&1;
        return '<div class="choice-line"><span>'+t(role?'接收方':'发送方',role?'Receiver':'Sender')+'</span>'+
          '<span class="'+(bank?'new-bank':'old-bank')+'">'+t(bank?'新表':'旧表',bank?'New code':'Old code')+'</span>'+
          '<strong class="'+(hit?'correct':'incorrect')+'">'+(hit?t('✓ 答对','✓ Hit'):t('× 答错','× Miss'))+'</strong></div>';
      }).join('');
      const history=Array.from({length:shown},(_,k)=>{
        const index=segments[n].start+start+k, code=trace[name][index];
        const hits=(code>>2&1)+(code>>3);
        return '<span class="hit-'+hits+(index===state.at?' now':'')+'" title="'+t('段内第 '+(start+k+1)+' 次','Tick '+(start+k+1))+' · '+
          t(['全错','一对一错','全对'][hits],['Missed','Mixed','Correct'][hits])+'"></span>';
      }).join('');
      return '<article><div class="row-head"><h3>'+esc(name)+'</h3><span class="note">'+(j?t('参照','Reference'):t('观察','Method'))+
        '</span></div>'+lines+'<div class="hit-row" aria-hidden="true">'+history+'</div></article>';
    }).join('');
  }
  function table(head,rows,desc) {
    const group=(cells,header)=>'<tr>'+cells.map((v,i)=>(header||!i?'<th scope="'+(header?'col':'row')+'">':'<td>')+
      esc(v)+(header||!i?'</th>':'</td>')).join('')+'</tr>';
    return '<div class="table-scroll" tabindex="0" aria-label="'+esc(desc)+'"><table><thead>'+group(head,true)+
      '</thead><tbody>'+rows.map(row=>group(row,false)).join('')+'</tbody></table></div>';
  }
  // For each post-switch position, average actual rates within direction first.
  // Every segment has at least eight ticks, so the denominators at 1–8 agree.
  const recoveryPaths={};
  function recoveryData(b,dataset,arm,side) {
    const result=Array(8).fill(0);
    for (const sample of dataset.samples) for (const d of ['AB','BA']) {
      const raw=sample.directions[d], hits=Array(8).fill(0);
      const bytes=atob(raw.traces[arm]);
      let index=0, cost=0;
      for (const [j,[context,n]] of raw.schedule.entries()) {
        if (j && (side==='all' || context===(side==='new'?1:0))) {
          cost+=2-context;
          for (let k=0;k<8;k++) {
            const at=index+k,code=(bytes.charCodeAt(at>>1)>>((at&1)*4))&15;
            hits[k]+=(code>>2&1)+(context?0:code>>3);
          }
        }
        index+=n;
      }
      if (!cost) throw Error('Missing visits in '+b);
      for (let k=0;k<8;k++) result[k]+=hits[k]/cost/(2*dataset.samples.length);
    }
    if (side==='all') {
      const expected=store.blocks[b].result.scores[arm], avg=result.reduce((a,c)=>a+c)/8;
      if (!(Math.abs(result[0]-expected.first)<1e-10 && Math.abs(avg-expected.first8)<1e-10))
        throw Error('Inconsistent early success in '+b+' '+arm);
    }
    return result;
  }
  function profile(b,arm,side) {
    const id=[b,arm,side].join('/');
    return recoveryPaths[id]??=recoveryData(b,store.details[b],arm,side);
  }
  let side='all', mark=0;
  function recovery() {
    const names=[state.arm,state.ref], curves=names.map(a=>profile(state.block,a,side));
    const steps=curves[0].map((value,i)=>{
      const label=t('第 '+(i+1)+' 次','Tick '+(i+1))+' · '+names.map((a,j)=>a+' '+percent(curves[j][i])).join(' / ');
      return '<button data-tick="'+i+'" aria-pressed="'+(mark===i)+'" aria-label="'+esc(label)+'" title="'+esc(label)+'">'+
        '<span class="rods" aria-hidden="true"><i style="height:'+value*100+'%"></i><i style="height:'+curves[1][i]*100+'%"></i></span>'+
        '<span class="tick-index">'+(i+1)+'</span></button>';
    }).join('');
    const tabs=['all','new','old'].map((key,i)=>'<button data-side="'+key+'" aria-pressed="'+(key===side)+'">'+
      t(['全部互动','回到新搭档','回到原搭档'][i],['All trials','New partner','Originals'][i])+'</button>').join('');
    $('recovery').innerHTML='<div class="row-head"><h2>'+t('换人后，前八次答对了多少？','The first eight ticks after a switch')+'</h2>'+
      '<div class="switcher" role="group" aria-label="'+t('换到哪一方','Returning to')+'">'+tabs+'</div></div>'+
      '<p class="note">'+t('选择柱子看同一次互动的两组成功率。比较整批队伍在换人后的相同位置，排除起始段。新搭档每步计一次，回到原搭档每步计两次。',
        'Select a column to compare both methods at that tick across all pairs. The first segment is excluded. Each tick counts one interaction together or two on separate returns.')+
      '</p><div class="legend"><span><i></i>'+esc(names[0])+'</span><span><i class="ref"></i>'+esc(names[1])+'</span></div>'+
      '<div class="recovery-grid"><div class="ticks" aria-hidden="true"><span>100%</span><span>50%</span><span>0%</span></div>'+
      '<div class="columns">'+steps+'</div></div><div id="tick-result" aria-live="polite"></div>'+
      '<details><summary>'+t('逐次看数值','View all eight rates')+'</summary>'+
      table([t('换人后','Tick'),...names,t('差值','Difference')],curves[0].map((a,i)=>[i+1,percent(a),percent(curves[1][i]),diff(a-curves[1][i])]),
        t('换人后成功率','Post-switch rates'))+'</details>';
    function highlight(k) {
      mark=k;
      document.querySelectorAll('#recovery [data-tick]').forEach(x=>x.setAttribute('aria-pressed',Number(x.dataset.tick)===k));
      const values=curves.map(c=>c[k]);
      $('tick-result').innerHTML='<strong>'+t('第 '+(k+1)+' 次','Tick '+(k+1))+'</strong>'+
        names.map((a,i)=>'<span>'+esc(a)+' <b>'+percent(values[i])+'</b></span>').join('')+
        '<b class="'+(values[0]<values[1]?'incorrect':'correct')+'">'+diff(values[0]-values[1])+'</b>';
    }
    highlight(mark);
    $('recovery').onclick=e=>{
      const btn=e.target.closest('button');
      if (btn?.dataset.side) {
        side=btn.dataset.side; recovery();
        document.querySelector('#recovery [data-side="'+side+'"]').focus({preventScroll:true});
      } else if (btn?.dataset.tick) highlight(Number(btn.dataset.tick));
    };
  }
  function methods() {
    const keys=['total','N','W','S','R','first','first8','later','bank','falseRate'];
    const rows=Object.entries(report.scores).map(([a,m])=>[a,...keys.map(k=>percent(m[k]))]);
    const candidate=report.candidate;
    let note='';
    if (report.passed===null) {
      note=t('本组只观察快速切换或候选缺位时的表现，不作通过判断。',
             'This study is descriptive because visits are short or the screen selected no rule.');
    } else {
      note=esc(candidate)+' · '+(report.passed?t('五项均通过。','All five tests passed. '):t('五项未全部通过。','At least one test missed its threshold. '))+
        t('比较采用队伍配对差的双侧 95% 区间，按未取整下限严格判定。下表的判定始终针对已锁定的规则。',
          'Tests use unrounded lower limits of two-sided 95% paired intervals. The registered tests always refer to the selected rule.');
    }
    const comparisons=[];
    for (const ref of ['Current','Known','Toggle']) {
      for (const k of ['total','N','W','first','first8','later']) {
        const c=report.vs[ref][k], threshold=report.thresholds?.[ref]?.[k];
        comparisons.push([candidate+' − '+ref,keyName(k),diff(c.mean),'['+(100*c.lo).toFixed(2)+', '+(100*c.hi).toFixed(2)+']',
          threshold==null?'—':'> '+(100*threshold).toFixed(0),
          threshold==null?'—':c.lo>threshold?t('通过','Met'):t('未通过','Missed')]);
      }
    }
    $('methods').innerHTML='<div class="row-head"><h2>'+t('相同换人顺序下的表现','Methods on identical schedules')+'</h2><span class="note">'+
      title(state.block)+'</span></div><p class="note">'+t('滑动表格看首轮和后续的差异。每个方向先分别算命中率，再按每对队伍取平均。',
        'Scroll for first-tick and later performance. Compute rates per direction before averaging within a pair.')+'</p>'+
      table([t('方法','Method'),...keys.map(keyName)],rows,t('全部方法','All methods'))+
      '<div class="insight '+(report.passed===false?'warn':'')+'" id="decision">'+note+'</div>'+
      '<details id="intervals"><summary>'+t('查看预设门槛、逐项判断和补充差异','See thresholds, decisions and additional comparisons')+
      '</summary><p class="note">'+t('差、区间和门槛的单位都是百分点。横线表示没有预设检验。','All differences, intervals and thresholds are in pp. A dash means no test.')+
      '</p>'+table([t('比较','Comparison'),t('读数','Measure'),t('差','Difference'),t('95% 区间','95% interval'),t('下限要求','Lower limit'),t('结果','Decision')],
        comparisons,t('验证判断','Decisions'))+'</details>';
  }
  const exposure={length:'long',train:'0',test:params.get('test')==='20'?'20':'0'};
  function checkCalibration() {
    const body=store.calibration.result;
    if (body.block!=='070'||body.n!==80||Object.keys(body.cases).length!==8||store.calibration.reservation.collisions) {
      throw Error('Invalid calibration sample');
    }
    for (const [key,series] of Object.entries(body.cases)) {
      const [span,a,b]=key.split('-');
      if (series.n!==40 || !['long','short'].includes(span) || series.train!==Number(a)/100 ||
          series.test!==Number(b)/100 || series.fastDirections<0 || series.fastDirections>80 ||
          series.fastDirections!==body.cases['long-'+a+'-0'].fastDirections) throw Error('Invalid calibration conditions');
      for (const rule of body.arms) for (const k of ['total','N','S','R','W','first','first8','later','falseRate']) {
        const score=series.scores[rule][k];
        if (!Number.isFinite(score)||score<0||score>1) throw Error('Invalid calibration score');
      }
      for (const [pair,metrics] of Object.entries(series.comparisons)) {
        const [lhs,rhs]=pair.split('-');
        for (const [m,row] of Object.entries(metrics)) {
          if (!(Math.abs(series.scores[lhs][m]-series.scores[rhs][m]-row.mean)<1e-10 &&
                row.lo<=row.mean && row.hi>=row.mean)) throw Error('Invalid calibration comparison');
        }
      }
    }
    const active=body.cases, cal={}, tracking={};
    function guard(cell,ref,key,cut) {
      cal[cell+'/'+ref+'/'+key]=active[cell].comparisons['Cal1-'+ref][key].lo>cut;
    }
    guard('long-0-0','Conflict3','total',.005);
    guard('long-0-0','Conflict3','first8',.15);
    guard('long-20-20','Toggle','total',.05);
    for (const m of ['total','N','W']) {
      guard('long-0-0','Toggle',m,-.01);
      guard('long-20-20','Conflict3',m,-.01);
    }
    for (const [key,cut] of Object.entries({'long-0-0':-.01,'long-20-20':-.01,'long-0-20':.05,'long-20-0':.005})) {
      tracking[key]=active[key].comparisons['Track-Cal1'].total.lo>cut;
    }
    for (const [key,checks] of Object.entries({Cal1:cal,Track:tracking})) {
      const registered=body.decisions[key];
      if (registered.passed!==Object.values(checks).every(Boolean) ||
          Object.keys(registered.tests).length!==Object.keys(checks).length ||
          !Object.entries(checks).every(([a,v])=>registered.tests[a]===v)) throw Error('Calibration verdict mismatch');
    }
  }

  function calibration() {
    const {length,train,test}=exposure;
    const body=store.calibration.result, key=[length,train,test].join('-');
    const c=body.cases[key], metrics=['total','N','W','first8','later','falseRate'];
    const rows=['Cal1','Track','Toggle','Conflict3','Conflict2','Known','Current'].map(a=>
      [a,...metrics.map(m=>percent(c.scores[a][m])),body.bits[a]]);
    const controls=[
      ['length',t('每段步数','Ticks per visit'),[['long','64–192'],['short','8–24']]],
      ['train',t('训练噪声','Training noise'),[['0','0%'],['20','20%']]],
      ['test',t('回访噪声','Test noise'),[['0','0%'],['20','20%']]]
    ].map(([id,caption,options])=>'<label>'+caption+'<select id="exposure-'+id+'">'+options.map(([v,s])=>
      option(v,s,exposure[id])).join('')+'</select></label>').join('');
    const change=c.comparisons['Track-Cal1'].total;
    const decisions=['Cal1','Track'].map(rule=>{
      const verdict=body.decisions[rule],scores=Object.values(verdict.tests);
      return '<span class="tag '+(verdict.passed?'':'caution')+'">'+rule+' · '+scores.filter(Boolean).length+
        ' / '+scores.length+t(' 项通过',' tests met')+'</span>';
    }).join('');
    const out=[];
    for(const method of ['Cal1-Conflict3','Cal1-Toggle','Cal1-Conflict2','Track-Cal1']) {
      for(const m of ['total','first8','N','W']) {
        const q=c.comparisons[method][m];
        out.push([method.replace('-',' − '),keyName(m),diff(q.mean),
          '['+(q.lo*100).toFixed(2)+', '+(q.hi*100).toFixed(2)+']',q.wins+' / '+q.losses]);
      }
    }
    $('calibration').innerHTML='<div class="row-head"><h2>'+t('070 · 用过去的反馈决定等多久','070 · Learning how long to wait')+
      '</h2><span class="tag">'+t('另取 80 对','80 fresh pairs')+'</span></div><p class="note">'+
      t('磨合的最后 1,000 次里，若答对至少 900 次，Cal1 就错一次换表，否则采用 Conflict3。Track 从同一规则开始，每遇到 32 次两套表给出同一动作的输入，就根据这些互动更新判断，错了至少 4 次就用慢规则。都看不到实际噪声和换人时间。',
        'Cal1 flips on a miss if the last 1,000 adaptation trials had at least 900 hits. Otherwise it uses Conflict3. Track starts the same way. Every 32 inputs where the banks agree, it switches to the slow rule for four or more misses and the fast rule otherwise. Both are blind to noise and partner changes.')+
      '</p><div class="controls">'+controls+'</div><div class="context"><strong>'+
      (train===test?t('环境不变','Stable conditions'):t('噪声变化','Noise changed'))+'</strong>'+
      '<span>'+t('这批 40 对里有 ','This set of 40 pairs started ')+c.fastDirections+
      t(' / 80 个方向从快规则开始',' / 80 directions on the fast rule')+'</span></div>'+
      table([t('规则','Rule'),...metrics.map(keyName),t('每方位数','Bits each')],rows,t('速度校准结果','Speed calibration'))+
      '<div class="insight"><strong>Track − Cal1</strong>'+t('全程差 ','Overall change ')+diff(change.mean)+
      ' · 95% '+t('区间','CI')+' ['+(change.lo*100).toFixed(2)+', '+(change.hi*100).toFixed(2)+']</div>'+
      '<div class="context">'+decisions+'</div><p class="note">'+
      t('两项判定只看长回访。Cal1 检查环境稳定时能否兼顾两种噪声，Track 同时检查稳定与突变。每个训练噪声各有 40 对，每对重复测四种回访情形，不能算成 320 对。此处切换条件只影响本节。',
        'Decisions cover long visits only. Cal1 tests stable conditions, while Track tests stable and altered noise together. Each training condition uses 40 pairs in four repeated tests each. They remain 80 pairs in total. These controls affect this section only.')+
      '</p><details><summary>'+t('查看本条件配对差与区间','See paired changes and intervals in this condition')+'</summary>'+
      table([t('比较','Contrast'),t('读数','Score'),t('差值','Change'),t('95% 区间，百分点','95% CI, pp'),t('升 / 降','Up / down')],out,t('校准大表','Calibration intervals'))+
      '</details><p class="note"><a href="configs/v080/calibration.md">'+t('查看 070 规则与判据','Study 070 design and thresholds')+'</a></p>';
    for (const name of Object.keys(exposure)) $('exposure-'+name).onchange=e=>{
      exposure[name]=e.target.value;
      calibration();
      $('exposure-'+name).focus({preventScroll:true});
    };
  }
  function screen() {
    const r=store.blocks['062'].result, sel=r.selection;
    const rows=sel.all.map(v=>[v.arm,v.eligible?t('入围','Eligible'):t('未入围','Excluded'),
      ...[r.clean,r.noisy].flatMap(s=>[percent(s[v.arm].total),percent(s[v.arm].floor)]),v.bits]);
    const selected=sel.winner?esc(sel.winner):t('无人入选','No eligible rule');
    $('screening').innerHTML='<div class="row-head"><h2>'+t('062 · 怎样选出规则？','062 · How the rule was selected')+
      '</h2><span class="tag">'+sel.qualified+' / '+sel.all.length+t(' 入围',' eligible')+'</span></div><p class="note">'+
      t('无噪声与 20% 噪声各用 24 对队伍。两组全程成功率都要比 Current 高至少 10 个百分点。三者最低值与 Known 的差距分别不得超过 8、15 个百分点。合格者先比较两组中相对 Known 较差的差值。预先选定的结果为 ',
        'Two development sets used 24 pairs each. Both required a 10 pp gain over Current. The worst of N, S and R could trail Known by at most 8 pp clean or 15 pp with noise. Among qualifying rules, rank by the worse of their two gaps against Known. Selection · ')+
      '<strong>'+selected+'</strong></p><details><summary>'+t('查看全部规则和两组成绩','Show every candidate and both samples')+
      '</summary>'+table([t('规则','Rule'),t('资格','Status'),t('无噪声全程','Clean total'),t('无噪声最低','Clean floor'),
        t('有噪声全程','Noisy total'),t('有噪声最低','Noisy floor'),t('最多位数','Max bits')],rows,t('筛选','Development'))+'</details>';
  }
  function notes() {
    const cards=[
      [t('只认两位已经见过的搭档','Only two familiar contexts'),
       t('先各自练 15,000 次，再按 Ease16 和新搭档磨合 5,000 次。各自只留下原搭档、新搭档对应的首选动作。测试期间使用首选动作，不做梯度更新。双方同时切换。这组实验无法说明能认出陌生人。',
         'Each team trained for 15,000 trials, then adapted to a new partner for 5,000 with Ease16. Players keep preferred actions for both partners and choose greedily with no gradient updates. Both roles change context together. The results do not address strangers.')],
      [t('分数是答对的次数','Scores count actual hits'),
       t('全程只算换人测试，每次互动都计入分母。S、R 分别是发送方和接收方回到旧队伍的成功率。W 在每个方向取两者低值。新搭档成绩 N 和这两项取低得到三者最低值。这些实测值和换人页的即时策略期望有不同含义。',
         'The test counts every interaction after training. S and R are the old-team hit rates of each returning role. W uses the lower rate per direction. The floor is the lowest of N, S and R. Here N is the active pair’s hit rate. The partner study instead evaluates policy expectations at specific checkpoints.')],
      [t('刚换人会发生什么？','What happens after a change?'),
       t('首步、前八次和后续只看真正换人后的 11 段，排除起始段。两张表可能给出相同动作。误切换表示搭档没变，上一刻还用对了表，下一刻却切错。分母是每段内相邻的全部角色决策。',
         'The first-tick, first-eight and later rates cover the 11 post-switch segments. Both banks can agree on an action. A false change means leaving the matching bank while the same partner remains, divided by all adjacent within-segment role decisions.')],
      [t('记忆需要多少空间？','Memory cost'),
       t('每张表有 8 个动作，各占 3 位。两表合计 48 位，自动切换还要记录当前表和计数器。位数表示理论压缩量。分数不计学会这两套暗号所用的回合。',
         'Each bank has eight 3-bit entries. Two banks need 48 bits plus a bank bit and a counter for adaptive switching. These are theoretical packed sizes. Test scores exclude the cost of learning both codes.')]
    ];
    $('notes').innerHTML='<h2>'+t('怎样理解结果','How to interpret the results')+'</h2><div class="definitions">'+
      cards.map(([a,b])=>'<article><h3>'+a+'</h3><p>'+b+'</p></article>').join('')+'</div>';
    $('foot').innerHTML='<div class="links"><strong>SignalLab · 0.8</strong>'+
      '<a href="reports/v080_returns.csv" download>'+t('逐方向 CSV','Directional CSV')+'</a>'+
      '<a href="reports/v080_returns.json" download>'+t('分析 JSON','Analysis JSON')+'</a>'+
      '<a href="configs/v080/'+state.block+'.json" download>'+t('设置 JSON','Study plan JSON')+'</a>'+
      '<a href="#content">'+t('回到顶部 ↑','Back to top ↑')+'</a></div>';
  }
  function render() {
    intro(); controls(); totals(); timeline(); recovery(); methods(); calibration(); screen(); notes();
    try {
      const url=new URL(location.href);
      url.searchParams.set('lang',en?'en':'zh');
      url.searchParams.set('study',state.block);
      history.replaceState({},'',url);
    } catch { /* File URLs can be read-only. */ }
  }
  try {
    validate();
    checkCalibration();
    const b=params.get('study');
    select(studies.includes(b)?b:'063');
    $('language').onclick=()=>{en=!en; render();};
    render();
  } catch (e) {
    for (const s of document.querySelectorAll('main section')) s.hidden=true;
    $('error').hidden=false;
    $('error').textContent=t('回访数据缺失或不一致，请检查 data 文件夹。','Missing or inconsistent timeline. Check the data folder. ')+e.message;
  }
})();
