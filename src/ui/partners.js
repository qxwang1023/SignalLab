/* Offline study explorer. Official snapshots and local training always render separately. */
(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const data = window.SIGNALLAB_PARTNERS;
  const params = new URLSearchParams(location.search);
  let en = params.get('lang') === 'en';
  const t = (zh, english) => en ? english : zh;
  const percent = (x, n=2) => Number.isFinite(x) ? (x*100).toFixed(n) + '%' : '—';
  function diffPP(x,n=2) {
    const shown=(x*100).toFixed(n);
    if (x!==0 && Number(shown)===0) return '≈'+(0).toFixed(n);
    return (x>0?'+':'')+shown;
  }
  const pp = (x, n=2) => Number.isFinite(x) ? diffPP(x,n) + t(' 个百分点', ' pp') : '—';
  const f = n => Number(n).toLocaleString(en?'en-US':'zh-CN');
  const escape = value => String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const labels = {
    '049':['兼顾新旧搭档','Retention test','Keep65','N10'],
    '059':['提高磨合期成功率','Faster adaptation','Ease16','Keep65'],
    '056':['轮流试探 · 独立检验','Scheduled probes','Split800','Keep65'],
    '057':['轮流试探 · 20% 噪声','Probes with 20% noise','Split800','Keep65'],
    '050':['延长到 15,000 回合','15,000 episodes','Keep65','N10'],
    '051':['20% 信道噪声','20% channel noise','Keep65','N10'],
    '052':['仅用 4 个暗号','Four signals','Keep65','N10'],
    '061':['4 个暗号 · 再次检验','Four signals revisited','N10','Keep65'],
    '053':['连换三队','Three teams','P10Keep','P10N10'],
    '054':['三次往返切换','Three return cycles','Keep65','Plain'],
    '046':['同学习率复核','Matched learning rate','N10','P10'],
    '047':['初筛 · 13 个候选','Initial screen · 13 methods','ResetBal','N10'],
    '048':['复筛 · 16 个候选','Refinement · 16 methods','Keep65','N10'],
    '055':['试探时长筛选','Probe length screen','Split800','Keep65'],
    '058':['磨合速度筛选','Speed screen','Ease16','Keep65'],
    '060':['低容量方案筛选','Capacity screen','K4Own45','N10']
  };
  const order = ['049','059','056','057','050','051','052','061','053','054','046','047','048','055','058','060'];
  const state = {block:'049', candidate:'Keep65', reference:'N10', i:0, dir:0, step:0, mode:'worst'};
  let summary, verification, detail, sensitivity, clock, live, note;
  const isChain = () => state.block === '053';
  const isCycles = () => state.block === '054';
  const switching = () => isChain() || isCycles();
  const isProbe = () => ['055','056','057'].includes(state.block);
  const screening = () => ['047','048','055','058','060'].includes(state.block);
  const method = () => state.candidate;
  const baseline = () => state.reference;
  const label = id => labels[id][en?1:0];
  const record = (name, at=clock) => summary.steps[String(at)][name];
  const ids = () => [method(),baseline()];
  const schedule = () => detail.steps;
  const title = n => isCycles()?t('第 '+n+' 轮','Cycle '+n):t(f(n)+' 回合', f(n)+' episodes');
  const fields = () => isChain()?['N2','Wrecent','Wall','originalA']:isCycles()?
    ['endN','old1000','cycleSuccess','oldBefore']:['N','W','success','lowDirections'];
  const primaryW = () => fields()[1];
  function metricName(m) {
    const names = {
      N:['新搭档 N','New partner N'],W:['旧搭档较差侧 W','Weaker side W'],
      S:['发送者回配 S','Sender return S'], R:['接收者回配 R','Receiver return R'],
      M:['双方回配平均 M','Mean retention M'],success:['累计成功率','Training success'],
      lowDirections:['低分方向','Low directions'],N2:['第二次新配合','Second switch N'],
      Wrecent:['上一任与 C 的较差侧','Weaker of B and C'],Wall:['三方最低','Worst of three'],
      originalA:['最早搭档 A','Original A'], previousB:['上一任 B','Previous B'],freshC:['新队 C 回配','C with original'],
      oldBefore:['回访前','Before return'],oldReady:['干预后立即回配','After reset'],
      old200:['回访 200 回合','200 return episodes'],old1000:['回访后较差侧','Return W at 1k'],
      newAfterVisit:['再切新搭档','New pair before reset'],newReady:['再切后立即评测','After new reset'],
      endN:['再磨合后 N','Reunion N'],endW:['再磨合后 W','Reunion W'],
      cycleSuccess:['本轮成功率','Cycle success'],staySuccess:['不切换成功率','Stay success'],
      cumulative:['全程成功率','All interactions']
    };
    return names[m] ? names[m][en?1:0] : m;
  }
  function opt(value,text,selected,disabled=false) {
    return '<option value="'+escape(value)+'"'+(value===selected?' selected':'')+(disabled?' disabled':'')+'>'+escape(text)+'</option>';
  }
  function point(i,d,name,k) {
    const values = detail.points[i][d][summary.arms.indexOf(name)][k];
    const obj = Object.fromEntries(detail.fields.map((field,j)=>[field,values[j]]));
    if (!switching()) { obj.W = Math.min(obj.S,obj.R); obj.M=(obj.S+obj.R)/2; }
    return obj;
  }
  function validateStudy(block, b, d) {
    const s=b.result, sw=block==='053'||block==='054';
    const check=(ok,msg)=>{ if (!ok) throw Error(block+' · '+msg); };
    check(s.block===block && s.n===d.seeds.length && s.n===d.points.length && s.n>0 &&
      d.steps.every(ep=>s.steps[ep]) && new Set(s.arms).size===s.arms.length &&
      d.steps.every((ep,k)=>Number.isInteger(ep)&&(k===0||ep>d.steps[k-1])), 'Study index mismatch');
    if (!sw) check(d.config.K===s.K && d.config.noiseP===s.noiseP, 'Incorrect conditions');
    const keys=sw?d.fields:['N','S','R','M','W','success'];
    for (const [k,ep] of d.steps.entries()) for (const [j,arm] of s.arms.entries()) {
      const totals=Object.fromEntries(keys.map(q=>[q,0]));
      let low=0, any=0, pairLow=0, minimum=1, uncertain=false;
      const data=s.steps[ep][arm];
      for (const row of d.points) {
        const scores=[];
        for (const dir of row) {
          const v=dir[j][k];
          check(v.length===d.fields.length && v.every((p,m)=>Number.isFinite(p)?p>=0&&p<=1:
            p===null&&d.fields[m]==='success'&&ep===0),'Invalid direction');
          for (let m=0;m<v.length;m++) totals[d.fields[m]]+=v[m]??0;
          if (!sw) {
            const w=Math.min(v[1],v[2]);
            scores.push(w); totals.W+=w; totals.M+=(v[1]+v[2])/2;
            minimum=Math.min(w,minimum);
            low+=Number(w<=.125);
            if (Math.abs(w-.125)<1e-8) uncertain=true;
          }
        }
        check(row.length===2,'Missing direction');
        if (!sw) {
          const avg=(scores[0]+scores[1])/2;
          if (Math.abs(avg-.125)<1e-8) uncertain=true;
          any+=Number(Math.min(...scores)<=.125); pairLow+=Number(avg<=.125);
        }
      }
      for (const key of keys) {
        if (key==='success'&&ep===0) continue;
        check(Math.abs(data[key]-totals[key]/(2*s.n))<1e-7,'Inconsistent mean '+key);
      }
      if (!sw) {
        check(Math.abs(data.minW-minimum)<1e-7,'Inconsistent minimum');
        if (!uncertain) check(data.lowDirections===low&&data.anyLowPairs===any&&data.lowPairMeans===pairLow,
          'Inconsistent risk counts');
      }
    }
    for (const [ep,tests] of Object.entries(s.comparisons||{})) for (const [key,c] of Object.entries(tests)) {
      const arm=s.arms.find(a=>key.startsWith(a+'-')&&s.arms.includes(key.slice(a.length+1)));
      check(arm,'Unknown comparison');
      const cand=s.steps[ep][arm],ref=s.steps[ep][key.slice(arm.length+1)];
      const meets=[];
      for (const metric of ['N','W']) {
        const v=c.paired[metric];
        check(Math.abs(cand[metric]-ref[metric]-v.mean)<1e-10 && v.lo<=v.mean && v.mean<=v.hi &&
          Number.isFinite(c.thresholds[metric]),'Inconsistent interval');
        meets.push(v.lo>c.thresholds[metric]);
        check(c.passed[metric]===meets.at(-1),'Inconsistent gate');
      }
      check(c.both===meets.every(Boolean),'Inconsistent decision');
      check(c.riskNoWorse===['lowDirections','anyLowPairs','lowPairMeans'].every(m=>cand[m]<=ref[m]), 'Inconsistent risk');
    }
  }
  function loadBlock(block) {
    if (!Object.hasOwn(labels,block) || !data.blocks[block]) throw Error('Missing study ' + block);
    const b = data.blocks[block];
    summary=b.result; verification=b.verification; sensitivity=b.sensitivity;
    detail=data.details[block];
    if (summary.block!==block || summary.n!==detail.seeds.length || summary.n!==detail.points.length ||
        !detail.steps.every(s=>summary.steps[s])) throw Error('Study index mismatch');
    state.block=block;
    const proposed = labels[block][2], other=labels[block][3];
    state.candidate=summary.arms.includes(proposed)?proposed:summary.arms[0];
    state.reference=summary.arms.includes(other) && other!==method()?other:summary.arms.find(a=>a!==method());
    resetExample();
  }
  function resetExample() {
    state.step=detail.steps.length-1; clock=detail.steps[state.step];
    state.i=0; state.dir=0; state.mode='worst'; live=null; note='';
    const sample = rank('worst')[0]; state.i=sample.i; state.dir=sample.dir;
  }
  function intro() {
    document.documentElement.lang=en?'en':'zh-CN';
    document.title='SignalLab · '+t('换人实验','Partner studies');
    $('language').textContent=en?'中文':'EN';
    $('language').lang=en?'zh-CN':'en';
    $('language').setAttribute('aria-label',t('Switch to English','切换中文'));
    $('skip').textContent=t('跳到实验结果','Skip to the study');
    $('home').textContent=t('训练台','Lab');
    $('home').href='index.html?lang='+(en?'en':'zh');
    document.querySelector('.brand').href=$('home').href;
    $('returns-link').textContent=t('隐藏身份','Hidden partners');
    $('returns-link').href='returns.html?lang='+(en?'en':'zh');
    $('mast-title').textContent=t('换人实验','Partner studies');
    $('intro').innerHTML='<div><div class="kicker">SignalLab &nbsp; / &nbsp; 08 &nbsp; · &nbsp; '+
      t('协作与记忆','Cooperation and memory')+'</div><h1>'+t('换了搭档，旧暗号还管用吗？','Do old signals survive a new partner?')+'</h1>'+
      '<p class="sub">'+t('让两支队伍交换搭档，再把双方分别送回原来的队伍。哪一方还听得懂旧暗号？',
      'Swap partners, then test each player with their original teammate. Which side still understands the old code?')+'</p></div>'+
      '<div class="about"><a href="#examples">'+'<span class="long-nav">'+t('查看单对结果 ↓','Inspect one pair ↓')+'</span><span class="short-nav">'+t('逐对看 ↓','Pairs ↓')+'</span>'+'</a><a href="#methods">'+'<span class="long-nav">'+t('比较全部方法 ↓','Compare all methods ↓')+'</span><span class="short-nav">'+t('对比方法 ↓','Methods ↓')+'</span>'+'</a><a href="#confidence">'+'<span class="long-nav">'+t('只恢复不确定的暗号 ↓','Selective recall ↓')+'</span><span class="short-nav">'+t('四暗号试验 ↓','Four signals ↓')+'</span></a>'+
      '<a href="#deployment"><span class="long-nav">'+t('磨合后用首选 ↓','Top actions ↓')+'</span><span class="short-nav">'+t('首选试验 ↓','Top choice ↓')+'</span></a>'+
      '<a href="#compact"><span class="long-nav">'+t('缩短示范时间 ↓','Shorter training ↓')+'</span><span class="short-nav">'+t('700 次 ↓','700 trials ↓')+'</span></a></div>';
  }
  function controls() {
    $('controls').innerHTML='<label>'+t('实验条件','Study')+'<select id="block">'+
      order.filter(x=>data.blocks[x]).map(x=>opt(x,x+' · '+label(x),state.block)).join('')+'</select></label>'+
      ids().map((name,j)=>'<label>'+(j?t('参照方法','Reference'):t('观察方法','Method'))+
        '<select id="'+(j?'reference':'candidate')+'">'+summary.arms.map(a=>opt(a,a,name,a===ids()[1-j])).join('')+'</select></label>').join('');
    for (const id of ['block','candidate','reference']) $(id).onchange=e=>{
      if (id==='block') loadBlock(e.target.value);
      else { state[id]=e.target.value; resetExample(); }
      render(); $(id).focus({preventScroll:true});
    };
  }
  function decision() {
    const b=state.block;
    if (isChain()) return [false,t('第二次换人','Second switch'),
      t('先和 B 配合，再换到 C。三方最低值同时考虑 A 的老搭档、刚离开的 B 和 C 原来的搭档。P8Match 额外使用另一方的策略强度。',
        'A moves from B to C. The three-way minimum covers A’s first partner, B and C’s original partner. P8Match reads a partner norm.')];
    if (isCycles()) return [false,t('每轮 4,000 次互动','4,000 interactions per cycle'),
      t('双方各回访旧搭档 1,000 次，随后一起磨合 2,000 次。不换人对照的互动数和每个角色的更新数相同。Recall 会读取保存的首选动作。',
        'Each player gets 1,000 old-partner trials, followed by 2,000 together. Staying has the same interaction and update counts. Recall reloads saved preferences.')];
    if (screening()) {
      const winner=summary.selection?.winner;
      return [true,t('探索样本','Development sample'),
        (winner?t('本批按预定规则选出 ','This screen selected ')+winner+'。 ':t('本批无人达到入围条件。','No candidate qualified. '))+
        t('候选排名只用于选择下一批试验的方法，不能当作独立验证。','Use the ranking to choose a follow-up method. Independent tests use different pairs.')];
    }
    const tag=method()+'-'+baseline(), c=summary.comparisons?.[clock]?.[tag];
    if (!c) return [false,t('描述性比较','Descriptive comparison'),
      t('这组方法或这个节点没有预设的通过标准。下方数值是同批样本的观察差异。','This comparison or checkpoint has no prespecified decision. Values show observed differences on the same pairs.')];
    if (b==='059' && method()==='Ease16' && baseline()==='Keep65') {
      const p=c.paired, ok=p.success.lo>.01 && p.N.lo>-.01 && p.W.lo>-.02;
      if (verification.acceleration?.tests?.Keep65 &&
          ok !== Object.values(verification.acceleration.tests.Keep65).every(Boolean)) throw Error('Acceleration decision mismatch');
      return [!ok,ok?t('通过加速检验','Speed criteria met'):t('未通过加速检验','Speed criteria missed'),
        t('累计成功率差的 95% 区间为 ','95% interval for the training success difference is ')+pp(p.success.lo)+' – '+pp(p.success.hi)+
        t('。要求下限超过 +1，N、W 的下限分别超过 −1、−2 个百分点。',' with +1 pp required. N and W require lower bounds above −1 and −2 pp.')];
    }
    const passed=['N','W'].every(k=>c.paired[k].lo>c.thresholds[k]);
    if (passed!==c.both) throw Error('Decision mismatch');
    const primary=({'049':'Keep65-N10','046':'N10-P10','056':'Split800-Keep65'})[b]===tag;
    const heading=primary?t('预设主比较','Primary comparison'):t('补充比较','Additional comparison');
    const low=k=>k+' '+(100*c.paired[k].lo).toFixed(3)+' '+(c.paired[k].lo>c.thresholds[k]?' > ':' ≤ ')+(100*c.thresholds[k]).toFixed(0);
    return [!passed,heading+' · '+(passed?t('两项过关','Both criteria met'):t('未同时过关','Criteria not both met')),
      t('配对差的 95% 区间下限和门槛分别为 ','Lower 95% limits against thresholds, in pp · ')+
      low('N')+' · '+low('W')+t('（百分点）。',' pp. ')+
      (c.riskNoWorse?t('三项低分计数均未增加。','None of three low counts rose.'):t('至少一项低分计数增加了。','At least one low count rose.'))];
  }
  function metric(m) {
    const a=record(method())[m], b=record(baseline())[m], count=m==='lowDirections';
    const delta=Number.isFinite(a)&&Number.isFinite(b)?a-b:NaN, up=count?delta<=0:delta>=0;
    const fmt=x=>count?x+' / '+2*summary.n:percent(x);
    return '<div class="metric '+(m===primaryW()?'highlight':'')+'" data-amount="'+m+'"><div class="label">'+metricName(m)+
      '</div><div class="value">'+fmt(a)+'</div><div class="diff"><b class="'+(up?'':'loss')+'">'+
      (count?(delta>0?'+':'')+delta+t(' 个',''):pp(delta))+'</b> <span>'+escape(baseline())+' '+fmt(b)+'</span></div></div>';
  }
  function totals() {
    const verdict=decision(), k=detail.config.K, noise=detail.config.noiseP;
    const info = [t('第 ','Run ')+state.block+t(' 组',''), summary.n+t(isChain()?' 组三队':' 对队伍',isChain()?' triples':' pairs'),
      2*summary.n+t(' 个方向',' directions'), 'K = '+k,t('噪声 ','Noise ')+percent(noise,0), t('上限 ','Ceiling ')+percent(k*(1-noise)/8,0), title(clock)];
    $('summary').innerHTML='<div class="context"><span class="tag '+(isProbe()||screening()?'caution':'')+'">'+
      (isProbe()?t('另需共同约定','Public schedule'):screening()?t('筛选','Screen'):t('独立样本','Independent sample'))+
      '</span>'+info.map(x=>'<span>'+x+'</span>').join('')+'</div><div class="metrics">'+fields().map(metric).join('')+'</div>'+
      '<div class="insight '+(verdict[0]?'warn':'')+'" id="decision"><strong>'+verdict[1]+'</strong>'+verdict[2]+'</div>';
  }
  function plot(field) {
    const steps=schedule(), chartWidth=516, left=48, right=491, base=182, top=15;
    const cap=detail.config.K*(1-detail.config.noiseP)/8;
    const x=k=>left+(right-left)*k/(steps.length-1), y=v=>base-(base-top)*v/cap;
    const ticks=Array.from({length:5},(_,i)=>cap*i/4);
    const line=(x1,y1,x2,y2,cls)=>'<line class="'+cls+'" x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+'"/>';
    const abbr=v=>v>=1000?(v/1000)+'k':String(v);
    const names=ids().map(a=>a+' '+percent(record(a)[field])).join(' / ');
    const colors=['var(--pine)','var(--base)'];
    const axis=ticks.map(v=>line(left,y(v),right,y(v),'grid')+
      '<text text-anchor="end" x="'+(left-7)+'" y="'+(y(v)+4)+'">'+parseFloat((v*100).toFixed(1))+'%</text>').join('');
    const cross='<path d="M'+x(state.step)+' '+top+'V'+base+'" stroke="#83968b" stroke-dasharray="3 4"/>';
    const curves=ids().map((a,j)=>{
      const pts=steps.map((ep,k)=>[x(k),y(record(a,ep)[field])]);
      const trace='<polyline class="trace" stroke="'+colors[j]+'" '+(j?'stroke-dasharray="7 5" ':'')+
        'points="'+pts.map(p=>p.join(',')).join(' ')+'"/>';
      return trace+pts.map(([u,v],k)=>'<circle cx="'+u+'" cy="'+v+'" r="'+(k===state.step?5.7:3.4)+
        '" stroke="'+colors[j]+'" stroke-width="2" fill="'+(j?'var(--panel)':colors[j])+'"/>').join('');
    }).reverse().join('');
    const hits=steps.map((ep,k)=>{
      const titleText=title(ep)+' · '+ids().map(a=>a+' '+percent(record(a,ep)[field])).join(' / ');
      const w=(right-left)/(steps.length-1);
      const begin=Math.max(left-12,x(k)-w/2), end=Math.min(right+14,x(k)+w/2);
      return '<text text-anchor="middle" x="'+x(k)+'" y="202" class="'+(k===state.step?'emphasis':'')+'">'+abbr(ep)+'</text>'+
        '<rect class="hit" data-k="'+k+'" y="4" height="205" x="'+begin+'" width="'+(end-begin)+'"><title>'+escape(titleText)+'</title></rect>';
    }).join('');
    return '<div class="plot"><h3>'+metricName(field)+'</h3><svg viewBox="0 0 '+chartWidth+' 214" role="img" aria-label="'+
      escape(metricName(field)+' · '+names)+'">'+axis+cross+curves+hits+'</svg></div>';
  }
  function plots() {
    $('chart-panel').className='panel';
    $('chart-panel').innerHTML='<div class="row-head"><h2>'+t('磨合过程','Adaptation')+'</h2><div class="legend">'+
      ids().map((a,j)=>'<span><i class="'+(j?'ref':'')+'"></i>'+escape(a)+'</span>').join('')+'</div></div>'+
      '<div class="plot-grid" id="plots"></div><div class="flex axis-tools"><label for="clock">'+t('查看节点','Checkpoint')+
      '</label><input type="range" id="clock" min="0" max="'+(schedule().length-1)+'" value="'+state.step+'">'+
      '<output id="clock-value" for="clock"></output></div>'+
      '<p class="chart-foot">'+(isCycles()?t('每轮结束记录一次。','One observation after each cycle.'):
        t('横轴按记录点等距排布，每段回合数不同。','Checkpoints are evenly spaced. Elapsed episodes vary between them.'))+' '+
      t('点选曲线或拖动滑块，查看同一时刻的全部结果。','Choose a point or drag the slider to update the whole page.')+'</p>';
    $('clock').oninput=e=>selectStep(Number(e.target.value));
    $('plots').onclick=e=>{
      const el=e.target.closest('[data-k]');
      if (el) selectStep(Number(el.dataset.k));
    };
    draw();
  }
  function draw() {
    $('plots').innerHTML=fields().slice(0,2).map(plot).join('');
    $('clock-value').textContent=title(clock);
    $('clock').value=state.step;
    $('clock').setAttribute('aria-valuetext',title(clock));
  }
  function selectStep(k) {
    state.step=k; clock=detail.steps[k];
    totals(); draw(); examples(); table(); notes(); announce();
  }
  function rank(mode) {
    const result=[];
    for (let i=0;i<summary.n;i++) for (let dir=0;dir<2;dir++) {
      const [a,b]=ids().map(name=>point(i,dir,name,state.step)[primaryW()]);
      const value=mode==='loss'?a-b:mode==='benefit'?b-a:mode==='reference'?b:a;
      result.push({i,dir,a,b,value});
    }
    return result.sort((x,y)=>x.value-y.value||x.i-y.i||x.dir-y.dir);
  }
  const direction=d=>d===1?'BA':'AB';
  const dirLabel=d=>isChain()?(d===1?'BA → CA':'AB → AC'):direction(d);
  function exampleMeasures() {
    return isChain()?['N2','originalA','previousB','freshC','Wrecent','Wall']:
           isCycles()?['oldBefore','oldReady','old200','old1000','endN','endW']:
           ['N','S','R','W','success'];
  }
  function cells(rows, attrs='') {
    const tip=rows[0].length>=6&& !attrs.includes('method-table')
      ? '<span class="table-hint">'+t('左右滑动表格可看其余列','Scroll across the table for more columns')+' ↔</span>' : '';
    return tip+'<div class="table-scroll" tabindex="0" '+attrs+'><table>'+rows.map((row,i)=>{
      const wrapped=row.map((value,j)=>{
        const el=i&&j?'td':'th';
        return '<'+el+(i&&j?'':i?' scope="row"':' scope="col"')+'>'+value+'</'+el+'>';
      }).join('');
      return (i===0?'<thead>':i===1?'<tbody>':'')+'<tr>'+wrapped+'</tr>'+(i===0?'</thead>':'');
    }).join('')+'</tbody></table></div>';
  }
  // Descriptive overlaps within the same team pair. Each W is the directional
  // minimum. A viewer value is rounded to eight decimal places before loading.
  const jointOpen = {joint:false, 'recall-joint':false};
  function jointPanel(id, n, selected, read, caption, visit) {
    const box=$(id);
    const tolerance=1e-8;
    const rows=Array.from({length:n},(_,i)=>{
      const ab=read(i,0), ba=read(i,1), delta={};
      for (const key of ['N','W','S','R','success']) {
        if (![...ab,...ba].every(item=>Number.isFinite(item[key]))) continue;
        delta[key]=((ab[0][key]-ab[1][key])+(ba[0][key]-ba[1][key]))/2;
      }
      const weak=ab[0].W-ab[1].W<ba[0].W-ba[1].W?0:1;
      return {i,weak,delta};
    });
    const both=x=>x.N>tolerance&&x.W>tolerance;
    const rules=[
      ['both',t('新搭档 N 与旧搭档较差侧 W 都提高','Both N and W improve'),both],
      ['roles',t('其中，发送方 S 和接收方 R 也都提高','Of these, S and R also improve'),x=>both(x)&&x.S>tolerance&&x.R>tolerance],
      ...(Number.isFinite(rows[0].delta.success)?[
        ['earned',t('其中，磨合成功率也提高','Of these, training success also improves'),x=>both(x)&&x.success>tolerance]
      ]:[]),
      ['limits',t('按差值看，N 高于 −1 且 W 高于 +2 个百分点','Pair differences above −1 pp in N and +2 pp in W'),x=>x.N>-.01+tolerance&&x.W>.02+tolerance],
      ['trade',t('W 提高，N 降低','W improves, N declines'),x=>x.W>tolerance&&x.N< -tolerance],
      ['loss',t('W 降低','W declines'),x=>x.W< -tolerance]
    ];
    const matches=rules.map(r=>rows.filter(row=>r[2](row.delta)));
    const selectedRow=rows[selected];
    const buttons=rules.map(([key,description],j)=>{
      const hits=matches[j], number=hits.length;
      return '<button type="button" id="'+id+'-'+key+'" class="joint-choice" data-joint="'+key+'" data-count="'+number+'"'+
        (number?'':' disabled')+'><span>'+description+'</span><b>'+number+' / '+n+'</b>'+
        '<span class="joint-bar" aria-hidden="true"><i style="width:'+100*number/n+'%"></i></span></button>';
    }).join('');
    box.className='joint';
    box.open=jointOpen[id];
    box.innerHTML='<summary>'+t('同一对队伍里，N 和 W 都提高的有 ','Pairs gaining on both N and W · ')+
      matches[0].length+' / '+n+'</summary><p class="note">'+escape(caption)+
      t('。逐方向取 W，再平均 AB 与 BA。各行会重叠。点选任一行，跳到下一对符合条件的队伍，显示 W 差较小的方向。',
        '. Compute W within each direction and average AB and BA. Rows overlap. Select one to step through matching pairs, opening the direction with the smaller W gain.')+
      '</p><div class="joint-rows">'+buttons+'</div>'+
      '<div class="joint-selected" aria-live="polite"><b>#'+String(selected+1).padStart(3,'0')+t(' · 双向平均差',' · Pair differences')+'</b>'+
      Object.entries(selectedRow.delta).map(([key,d])=>'<span>'+(key==='success'?t('磨合','Training'):key)+' '+pp(d,3)+'</span>').join('')+
      '</div><p class="note">'+t('这里看每对的实际差值，不能当作总体区间检验。与界值相差不超过 0.000001 个百分点按相等处理。手动试验和本机重练不改动计数。',
        'These are per-pair differences. Population intervals are tested separately. Values within 0.000001 pp of a cutoff are ties. Previews and local replay leave these counts unchanged.')+'</p>';
    box.ontoggle=()=>{if(box.isConnected)jointOpen[id]=box.open;};
    box.querySelectorAll('button').forEach((button,j)=>{
      button.onclick=()=>{
        const next=matches[j].find(x=>x.i>selected)||matches[j][0];
        if(!next)return;
        jointOpen[id]=true;
        visit(next.i,next.weak,button.id);
        $(button.id).focus({preventScroll:true});
      };
    });
  }
  function pairStrip() {
    const xs=detail.seeds.map((_,i)=>{
      const parts=[0,1].map(d=>point(i,d,method(),state.step)[primaryW()]-point(i,d,baseline(),state.step)[primaryW()]);
      return {i,delta:(parts[0]+parts[1])/2,dir:parts[0]<parts[1]?0:1};
    }).sort((a,b)=>a.delta-b.delta||a.i-b.i);
    const wins=xs.filter(x=>x.delta>0).length, losses=xs.filter(x=>x.delta<0).length;
    const limit=Math.max(.01,...xs.map(x=>Math.abs(x.delta)));
    const step=1000/xs.length;
    const bars=xs.map(({i,delta,dir},index)=>{
      const x=step*index, color=delta>0?'var(--pine)':delta<0?'var(--base)':'#748985';
      const y=59-51*(delta/limit);
      const focus=i===state.i?'<path d="M'+(x+step/2)+' 1V117" stroke="#192f31" stroke-width="2.1" stroke-dasharray="4 3"/>':'';
      return '<g><rect x="'+(x+1)+'" y="'+Math.min(59,y)+'" width="'+Math.max(1,step-2)+'" height="'+
        Math.max(1,Math.abs(y-59))+'" rx="1" fill="'+color+'"/>'+focus+
        '<rect class="bar-hit" data-pair="'+i+'" data-weak="'+dir+'" x="'+x+'" width="'+step+'" height="118">'+
        '<title>#'+(i+1)+' · '+pp(delta)+'</title></rect></g>';
    }).join('');
    const selected=xs.find(x=>x.i===state.i);
    const key=metricName(primaryW());
    const unit=isChain()?t(' 组',' triples'):t(' 对',' pairs');
    const caption=wins+unit+t('提高',' improved')+' · '+losses+unit+t('降低',' declined')+
      (wins+losses===xs.length?'':' · '+(xs.length-wins-losses)+unit+t('持平',' tied'));
    return '<div class="strip"><div class="row-head"><h3>'+key+t('的逐对差值',' by pair')+'</h3><strong id="counts">'+caption+'</strong></div>'+
      '<svg viewBox="0 0 1000 118" preserveAspectRatio="none" role="img" aria-label="'+escape(key+' · '+caption)+'">'+
        '<line x1="0" y1="59" x2="1000" y2="59" stroke="#aebfb9" stroke-width="1"/>'+bars+'</svg>'+
      '<div class="row-head"><span class="loss">'+t('最低差值 ','Lowest ')+pp(xs[0].delta)+'</span>'+
      '<b>#'+(selected.i+1)+t(' 双向平均 ',' both directions ')+pp(selected.delta)+'</b>'+
      '<span class="gain">'+t('最高差值 ','Highest ')+pp(xs.at(-1).delta)+'</span></div>'+
      '<p class="note">'+t('每条代表一组样本，先平均两个方向。上方表示改善，下方表示退步。点选竖条查看该组中差值较低的方向。',
        'Each bar averages both directions. Above zero means improvement. Choose a bar to inspect the less favorable direction in that pair.')+'</p></div>';
  }
  function examples() {
    const best=rank(state.mode);
    const info=detail.seeds[state.i];
    const index=best.findIndex(s=>s.i===state.i&&s.dir===state.dir);
    const modes=[
      ['worst',t('方向最低','Lowest direction')],['loss',t('单向退步最大','Largest loss')],
      ['benefit',t('单向改善最大','Largest gain')],['reference',t('参照最低','Lowest reference')]
    ];
    const cp=exampleMeasures();
    const examples=ids().map(a=>point(state.i,state.dir,a,state.step));
    const rows=[[t('方法','Method'),...cp.map(metricName)],
      ...ids().map((id,j)=>[escape(id),...cp.map(k=>percent(examples[j][k]))])];
    const pairName=isChain()?t('三队编号','Triple'):t('队伍编号','Pair');
    $('examples').className='panel';
    $('examples').innerHTML='<div class="row-head"><div><h2>'+t(isChain()?'查看一组三队':'查看一对队伍','Inspect a real sample')+
      '</h2><p class="note">'+t('按钮按当前节点的','Buttons rank individual directions by ')+metricName(primaryW())+
      t('对各方向排序。拖动时间时保留当前样本。','. Changing the time keeps this sample.')+'</p></div>'+
      '<div class="switcher" role="group" aria-label="'+t('选择极端样本','Select a case')+'">'+
      modes.map(([m,text])=>'<button type="button" id="case-'+m+'" aria-pressed="'+
        (m===state.mode && !index)+'" data-mode="'+m+'">'+text+'</button>').join('')+'</div></div>'+
      pairStrip()+(switching()?'':'<details id="joint"></details>')+'<div class="pair-tools"><label class="flex">'+pairName+'<select id="pair">'+detail.seeds.map((s,i)=>
        opt(String(i),'#'+String(i+1).padStart(3,'0'),String(state.i))).join('')+'</select></label>'+
      '<div class="switcher" role="group" aria-label="'+t('配合方向','Direction')+'">'+[0,1].map(d=>
        '<button id="dir-'+d+'" aria-pressed="'+(state.dir===d)+'" data-dir="'+d+'">'+dirLabel(d)+'</button>').join('')+
      '</div><span id="seeds" class="note">'+t('种子','Seeds')+' '+Object.entries(info).map(([key,v])=>key+' '+v).join(' · ')+'</span></div>'+
      '<div class="pair-banner"><strong>'+metricName(primaryW())+' '+percent(examples[0][primaryW()])+'</strong>'+
      '<span>'+t('与参照相差 ','Difference ')+pp(examples[0][primaryW()]-examples[1][primaryW()])+'</span>'+
      '<span>'+title(clock)+'</span></div>'+cells(rows,'id="point-table" aria-label="'+t('单个方向','One direction')+'"')+
      '<p class="note index-note">'+t('页面从 1 开始编号，原始表 i = ','Numbering starts at 1. Source row i = ')+state.i+
      t('。首字母表示发送方。','. The first letter identifies the sender.')+'</p>'+
      '<div id="replay"></div>';
    if(!switching()) jointPanel('joint',summary.n,state.i,
        (i,d)=>ids().map(name=>point(i,d,name,state.step)),method()+' − '+baseline()+' · '+title(clock),choose);
    $('examples').querySelector('.strip').onclick=e=>{
      const target=e.target.closest('[data-pair]');
      if (target) choose(Number(target.dataset.pair),Number(target.dataset.weak),'pair');
    };
    $('pair').onchange=e=>choose(Number(e.target.value),state.dir,'pair');
    $('examples').querySelectorAll('[data-dir]').forEach(el=>el.onclick=()=>choose(state.i,Number(el.dataset.dir),el.id));
    $('examples').querySelectorAll('[data-mode]').forEach(el=>el.onclick=()=>{
      state.mode=el.dataset.mode;
      const x=rank(state.mode)[0]; choose(x.i,x.dir,el.id);
    });
    replayPanel();
  }
  function choose(i,d,focus) {
    if (i!==state.i||d!==state.dir) { live=null; note=''; }
    state.i=i; state.dir=d;
    examples(); $(focus).focus({preventScroll:true}); announce();
  }
  function replayPanel() {
    const box=$('replay');
    if (!detail.originals) {
      box.innerHTML='<p class="note">'+t('本组只提供原始记录。049、059 等常规验证组可在浏览器中重新训练。','This study shows recorded outcomes. Studies such as 049 and 059 also support browser replay.')+'</p>';
      return;
    }
    let html='<div class="row-head"><div><h3>'+t('本机重练这一方向','Retrain this direction locally')+'</h3><p class="note">'+
      t('从保存的换人前策略开始，按两种方法重新训练。原记录保持不变。','Start from saved pre-swap policies and train both methods. Recorded results stay unchanged.')+
      '</p></div><button type="button" id="train" class="primary">'+t('开始重练','Retrain')+'</button></div>';
    if (note) html+='<p role="alert" class="insight warn">'+escape(note)+'</p>';
    if (live) {
      const cols=['N','S','R','W','success'];
      let worst=0, here=0, peak=null;
      const rows=[[t('本机结果','Local result'),...cols.map(metricName)]];
      for (const name of ids()) {
        const trail=live.output[name];
        if (trail.length!==detail.steps.length) throw Error('Incomplete replay');
        trail.forEach((p,k)=>{
          const target=point(state.i,state.dir,name,k);
          if (p.ep!==detail.steps[k]) throw Error('Invalid checkpoint');
          for (const key of cols) {
            if (!Number.isFinite(target[key])) continue;
            if (!Number.isFinite(p[key]) || p[key]<0 || p[key]>1) throw Error('Invalid replay');
            const delta=Math.abs(p[key]-target[key]);
            if (delta>worst) {
              worst=delta;
              peak={name,key,k,saved:target[key],local:p[key]};
            }
            if (k===state.step) here=Math.max(here,delta);
          }
        });
        const p=live.output[name][state.step];
        rows.push([escape(name),...cols.map(key=>percent(p[key]))]);
      }
      const diverged=worst>.00005;
      let inspect='';
      if (diverged) {
        const atPeak=peak.k===state.step, last=detail.steps.length-1;
        const jump=atPeak?last:peak.k;
        const caption=atPeak?t('回到终点','Go to endpoint'):t('查看偏差最大处','Inspect largest gap');
        inspect='<div class="row-head gap-detail" id="gap-detail"><div><b>'+escape(peak.name)+' · '+
          title(detail.steps[peak.k])+' · '+metricName(peak.key)+'</b><br>'+
          t('保存值 ','Recorded ')+percent(peak.saved,4)+t('，本机重练 ',' · Local ')+percent(peak.local,4)+'</div>'+
          (jump===state.step?'':'<button type="button" id="jump-gap" data-step="'+jump+'">'+caption+'</button>')+'</div>';
      }
      html+='<div id="comparison" role="status" class="insight '+(diverged?'warn':'')+'"><strong>'+
        (diverged?t('重练出现偏差','Replay diverged'):t('本次偏差很小','Close agreement'))+'</strong> '+
        t('两种方法当前最大绝对差 ','Largest absolute difference here, across both methods ')+
        (here*100).toFixed(5)+t('，所有节点最大差 ', ' pp. Maximum over all checkpoints ')+(worst*100).toFixed(5)+
        t(' 个百分点。超过 0.005 时标记。浮点舍入可能改变后续采样，统计判断使用保存值。',' pp. Flagged above 0.005 pp. Rounding can affect sampling. Inference uses saved values.')+inspect+'</div>'+
        cells(rows,'id="local-table" aria-label="'+t('本机重练','Local training')+'"')+
        '<details><summary>'+t('查看本机重练的首选动作','View local top actions')+'</summary><p class="note">'+
        t('发送方按目标列出暗号，接收方按暗号列出目标。编号从 1 开始。','Sender signals by target. Receiver guesses by signal. Numbering starts at 1.')+'</p>'+
        ids().map(name=>{
          const p=live.output[name][state.step], list=xs=>xs.map(x=>x+1).join(' · ');
          return '<div class="choices"><strong>'+escape(name)+'</strong><div>'+t('发送 ','Sender ')+list(p.sender)+'</div><div>'+
            t('接收 ','Receiver ')+list(p.receiver)+'</div></div>';
        }).join('')+'</details>';
    }
    box.innerHTML=html;
    const jump=$('jump-gap');
    if (jump) jump.onclick=()=>{
      selectStep(Number(jump.dataset.step));
      ($('jump-gap')||$('train')).focus({preventScroll:true});
      $('comparison').scrollIntoView({block:'center'});
    };
    $('train').onclick=()=>{
      live=null; note='';
      try {
        const s=detail.seeds[state.i];
        live=window.SignalLab.replayBilateral({
          seedA:s.A,seedB:s.B,direction:direction(state.dir),config:detail.config,steps:detail.steps,
          methods:Object.fromEntries(ids().map(a=>[a,detail.methods[a]])),originals:detail.originals[state.i]
        });
        replayPanel();
      } catch (err) {
        live=null;
        note=t('本机重练失败，仍可查看保存值。','Replay failed. Saved values are still available. ')+err.message;
        replayPanel();
      }
      $('train').focus({preventScroll:true});
    };
  }
  function table() {
    const col=isChain()?['N2','originalA','previousB','freshC','Wrecent','Wall','cumulative']:
      isCycles()?['oldBefore','oldReady','old200','old1000','newAfterVisit','newReady','endN','endW','cycleSuccess','staySuccess']:
      ['N','S','R','M','W','success','lowDirections'];
    const titleRow=[t('方法','Method'),...col.map(metricName),t('额外位数 · 发 / 收','Extra bits · S / R')];
    const selection=summary.selection?.all;
    const marks=new Map(selection?.map(m=>[m.arm,m.eligible])||[]);
    const tableRows=summary.arms.map(a=>{
      const r=record(a), storage=detail.memory[a];
      const cls=method()===a?'chosen':baseline()===a?'against':'';
      const test=marks.has(a)?'<span class="mark">'+(marks.get(a)?t('入围','Eligible'):t('未入围','Excluded'))+'</span>':'';
      const name='<span class="'+cls+'">'+escape(a)+'</span>'+test;
      return [name,...col.map(k=>k==='lowDirections'?r[k]+' / '+(2*summary.n):percent(r[k])),
        storage.sender.bitsIfPacked+' / '+storage.receiver.bitsIfPacked];
    });
    $('methods').className='panel';
    $('methods').innerHTML='<div class="row-head"><h2>'+t('全部方法','All methods')+'</h2><span class="note">'+
      title(clock)+' · '+summary.arms.length+t(' 种设置',' settings')+'</span></div>'+
      '<p class="note">'+t('表格可左右滚动。位数是额外记忆的理论压缩量，不含策略本身、共有参数与运行开销。',
        'Scroll horizontally as needed. Bits are theoretical packed state beyond policy weights, shared parameters and runtime overhead.')+
      (selection?t(' 入围只按预设终点判断。',' Eligibility uses the registered endpoint only.'):'')+'</p>'+
      cells([titleRow,...tableRows],'id="method-table" aria-label="'+t('同一组所有方法','All study methods')+'"')+intervals();
  }
  function intervals() {
    const key=method()+'-'+baseline();
    const cmp=switching()?summary.differences?.[clock]?.[key]:summary.comparisons?.[clock]?.[key]?.paired;
    const cols=isChain()?['N2','originalA','previousB','freshC','Wrecent','Wall','cumulative']:
      isCycles()?['oldBefore','old1000','endN','endW','cycleSuccess']:['N','S','R','M','W','success'];
    let html='';
    if (cmp) {
      const row=[t('指标','Measure'),t('差值（百分点）','Difference in pp'),t('95% 区间（百分点）','95% interval in pp'),t('提高 / 降低','Wins / losses')];
      const fixed=x=>(x*100).toFixed(3);
      const stats=cols.filter(k=>cmp[k]).map(k=>{
        const v=cmp[k];
        return [metricName(k),fixed(v.mean),'[ '+fixed(v.lo)+', '+fixed(v.hi)+' ]',v.wins+' / '+v.losses];
      });
      html='<details id="intervals"><summary>'+t('查看同一批样本的配对差与 95% 区间','Paired differences and 95% intervals')+'</summary>'+
        '<p class="note">'+escape(method())+' − '+escape(baseline())+t('。每对或每组三队为一个单位，先平均两个方向，再计算配对 t 区间。并列不计入提高或降低。',' · One observation per pair or triple. Average directions before paired t intervals. Ties count as neither.')+'</p>'+
        cells([row,...stats],'aria-label="'+t('配对差','Paired contrasts')+'"')+'</details>';
    }
    if (isCycles()) {
      const r=record(method()), v=r.cycleSuccessMinusStay;
      html+='<p class="insight">'+escape(method())+t(' 在本轮相对同等预算、不换人的成功率差为 ',' · Cycle success difference against staying on the same budget ')+
        pp(v.mean)+t('，95% 区间为 ',' with 95% interval ')+pp(v.lo)+' – '+pp(v.hi)+'</p>';
    }
    return html;
  }
  let confidenceStudy=['067','068','069'].includes(params.get('recall'))?params.get('recall'):'067';
  let recallRecords, recallIndex=0, recallMask=null;
  function recallLab() {
    const b=confidenceStudy, obj=window.SIGNALLAB_SELECTIVE, result=obj.blocks[b].result;
    const series=recallRecords[b], rec=series[recallIndex], raw=obj.snapshots[b][rec.i];
    const row=window.SignalLab.readoutState(raw,rec.dir,result);
    if (!recallMask) recallMask=[...row.preset];
    const buttons=row.top.map((top,i)=>{
      const chosen=recallMask[i], old=row.old[i];
      return '<button data-recall-row="'+i+'" aria-pressed="'+chosen+'">'+
        '<span>'+t('目标 ','Target ')+(i+1)+'</span><strong>'+percent(row.confidence[i],1)+'</strong>'+
        '<small>'+t('新 ','New ')+(top+1)+' · '+t('旧 ','Old ')+(old+1)+'</small>'+
        '<small class="reply-hint">'+(row.represented[i]?t('首选答案','Top reply'):t('非首选答案','Never top'))+'</small>'+
        '<span class="row-choice">'+(chosen?t('✓ 用旧首选','✓ Use old'):t('沿用训练结果','Keep trained'))+'</span></button>';
    }).join('');
    const low=series.reduce((at,x,i)=>x.scores.Restore.W<series[at].scores.Restore.W?i:at,0);
    const fmt=x=>'#'+String(x.i+1).padStart(3,'0')+' '+x.dir;
    const header=['N','S','R','W'];
    const calc=window.SignalLab.evaluateReadout(row,recallMask);
    const defaultMask=recallMask.every((m,k)=>m===row.preset[k]);
    const readout=[...header.map(k=>'<div><span>'+k+'</span><strong>'+percent(calc[k])+'</strong>'+
      '<small>'+pp(calc[k]-rec.scores[result.selected.base][k])+'</small></div>')].join('');
    $('recall-lab').innerHTML='<div class="row-head"><h3>'+t('动手试一次恢复','Try a different set of targets')+'</h3>'+
      '<div class="recall-tools"><label for="recall-pair">'+t('队伍和方向','Pair and direction')+'</label>'+
      '<select id="recall-pair">'+series.map((x,k)=>opt(String(k),fmt(x),String(recallIndex))).join('')+'</select>'+
      '<button id="recall-low">'+t('查看最低分','Lowest score')+'</button></div></div>'+
      '<p class="note">'+t('每格显示训练后最有把握的暗号及其概率和旧首选。点击目标，切换使用旧首选或完整的训练概率。下方只计算这一方向的期望值，整批结果保持原样。“首选答案”指新接收方至少对一个暗号最愿猜这个目标。',
        'Each tile shows the top trained signal, its probability, and the old favorite. Toggle targets between that old action and the full trained distribution. Only this direction changes in the preview. A top reply is the new receiver’s favorite guess for at least one signal.')+'</p>'+
      '<div class="recall-grid">'+buttons+'</div><div class="row-head"><div class="recall-tools">'+
      '<button id="recall-reset">'+t('按入选规则','Apply selected rule')+'</button>'+
      '<button id="recall-none">'+t('都不恢复','Restore none')+'</button>'+
      '<button id="recall-all">'+t('全部恢复','Restore all')+'</button></div>'+
      '<span class="note">A '+rec.seeds.A+' · B '+rec.seeds.B+'</span></div>'+
      '<div aria-live="polite"><div class="recall-label"><strong>'+fmt(rec)+' · '+
      (defaultMask?t('入选规则','Selected rule'):t('手动试验','Custom preview'))+'</strong> '+
      t('恢复 ','Restored ')+calc.restored+' / 8 · '+t('首选改变 ','Top choice changed ')+calc.changed+
      ' / 8 · '+t('差值相对恢复前','Change vs before recall')+'</div>'+
      '<div class="recall-scores">'+readout+'</div></div>'+
      '<p class="note">'+t('N 是新搭档的表现。只有发送方改变，所以旧搭档的发送方回配 S 可能变动，接收方回配 R 保持不变。W 取两者低值。','N is the current pair’s score. Only the sender changes, so S can change on return and R stays fixed. W uses the lower of S and R.')+'</p>';
    jointPanel('recall-joint',result.n,rec.i,(i,d)=>{
      const scores=series[2*i+d].scores;
      return [scores.Restore,scores.N10];
    },result.selected.base+'@'+Math.round(100*result.selected.cutoff)+' − N10 · '+b,(i,d)=>{
      recallIndex=2*i+d; recallMask=null; recallLab();
    });
    function refresh(selector) { recallLab(); document.querySelector(selector).focus({preventScroll:true}); }
    $('recall-pair').onchange=e=>{recallIndex=Number(e.target.value); recallMask=null; refresh('#recall-pair');};
    $('recall-low').onclick=()=>{recallIndex=low; recallMask=null; refresh('#recall-low');};
    $('recall-reset').onclick=()=>{recallMask=null; refresh('#recall-reset');};
    $('recall-none').onclick=()=>{recallMask=Array(8).fill(false);refresh('#recall-none');};
    $('recall-all').onclick=()=>{recallMask=Array(8).fill(true);refresh('#recall-all');};
    for(const btn of document.querySelectorAll('#recall-lab [data-recall-row]')) {
      const i=Number(btn.dataset.recallRow);
      btn.onclick=()=>{recallMask[i]=!recallMask[i];refresh('[data-recall-row="'+i+'"]');};
    }
  }

  function confidence() {
    const obj=window.SIGNALLAB_SELECTIVE;
    const box=$('confidence');
    if (obj?.schema!=='selective-release-1') {
      box.textContent=t('选择性恢复实验的数据文件暂不可用。','The selective recall data file is unavailable.');
      return;
    }
    const screen=obj.blocks['060'].result, result=obj.blocks[confidenceStudy].result;
    const chosen=screen.selection.winner;
    const groups=obj.blocks[confidenceStudy].targetDiagnostics.groups, missed=groups.absent, retained=groups.represented;
    const placed=missed.restored+retained.restored;
    const explanation=t('事后核对目标和接收方的选择。共恢复 '+placed+' 行，其中 '+missed.restored+' 行对应的目标，从来不是新接收方对任何暗号的首选答案。恢复规则只看自己的概率，不读取接收方。',
      'Post hoc check · '+missed.restored+' of '+placed+' restored rows are targets that the new receiver never ranks first for any signal. The sender uses only its own probabilities.');
    const raw=result.selected.base, cut=result.selected.cutoff;
    const sets=[
      ['067',t('4 个暗号 · 独立验证','4 signals · Independent test')],
      ['068',t('4 个暗号 · 噪声 20%','4 signals · 20% noise')],
      ['069',t('8 个暗号 · 迁移','8 signals · Transfer')]
    ];
    const names={Restore:t('恢复旧首选','Restore favorite'), Rotate:t('故意错移一位','Rotate by one')};
    const rows=Object.entries(result.scores).map(([name,r])=>[names[name]||name,percent(r.N),percent(r.S),percent(r.R),percent(r.W),
      r.lowDirections+' / '+(2*result.n),r.restored.toFixed(2)+' / 8',percent(r.success)]);
    const key=t('方法','Method'),g=result.vs.N10, base=result.vs[raw];
    if (result.block!==confidenceStudy || (chosen&&chosen!==(raw+'@'+Math.round(cut*100))) ||
        !['N','W'].every(k=>Math.abs(result.scores.Restore[k]-result.scores.N10[k]-g[k].mean)<1e-10)) {
      throw Error('Inconsistent selective readout');
    }
    const ci=v=>diffPP(v.mean)+' ['+(v.lo*100).toFixed(2)+', '+(v.hi*100).toFixed(2)+']';
    let verdict=t('补充检验','Transfer check');
    if (result.passed!==null) {
      const pass=g.N.lo>-.01&&g.W.lo>.02&&base.N.lo>-.005&&base.W.lo>.02;
      if (pass!==result.passed||result.recommend!==(pass&&result.riskNoWorse)) throw Error('Incorrect recall decision');
      verdict=result.recommend?t('四项通过，低分计数未增加','Four criteria met, low counts stable or lower'):
        pass?t('四项通过，仍有低分风险','Four criteria met, a low count rose'):t('未通过全部条件','Not all criteria met');
    }
    const bits=8*Math.log2(result.K);
    const items=[key,'N','S','R','W',t('低分方向','Low directions'),t('平均恢复行数','Rows restored'),t('原磨合成功率','Original training')];
    box.innerHTML='<div class="row-head"><h2>'+t('没把握时，能沿用旧暗号吗？','Can uncertain choices return to the old code?')+
      '</h2><label class="select-label">'+t('选择性恢复实验','Selective recall')+'<select id="confidence-study">'+
      sets.map(([b,desc])=>opt(b,b+' · '+desc,confidenceStudy)).join('')+'</select></label></div>'+
      '<p class="note">'+t('这里用 ', 'The sender trains with ')+escape(raw)+t(' 训练。换人磨合 5,000 回合后，如果某个目标最可能的暗号概率低于 ',
        '. After 5,000 trials, for any target where the highest signal probability falls below ')+percent(cut,0)+
      t('，发送方在部署时直接使用自己的旧首选，接收方保持不变。错移组替换相同的目标，却把原暗号循环后移一位。',
        ', it uses its own old favorite at deployment. The receiver stays unchanged. The rotation control shifts those same stored choices by one.')+'</p>'+
      '<div class="context"><span>'+result.n+t(' 对新队伍',' new pairs')+'</span><span>'+t('理论上限 ','Ceiling ')+
      percent(result.K*(1-result.noiseP)/8,0)+'</span><span>'+t('发方额外记忆 ','Extra sender memory ')+bits+t(' 位',' bits')+
      '</span></div>'+cells([items,...rows],'id="confidence-table" aria-label="'+t('读出比较','Deployment comparison')+'"')+
      '<div id="confidence-decision" class="insight '+(result.recommend===false?'warn':'')+'"><strong>'+verdict+'</strong>'+
      t('对 N10 的差和 95% 区间，单位为百分点。','Against N10, difference and 95% interval in pp. ')+
      'N '+ci(g.N)+' · W '+ci(g.W)+'</div><p class="note">'+t(
        '这是部署时主动调回旧动作。恢复和错移两组没有多练，沿用原方法的累计成功率。筛选只复用 060 的 24 对，21 种组合中有 ',
        'This loads old actions at deployment. Both readouts retain the underlying learner’s training success. Screening reused only the 24 pairs of 060. Eligible choices · ')+
      screen.selection.qualified+t(' 种入围。',' / 21. ')+
      ' <a href="reports/v080_selective.csv" download>'+t('方向明细 CSV','Directional CSV')+'</a> · <a href="reports/v080_selective.json" download>'+
      t('筛选和比较 JSON','Screen and contrasts JSON')+'</a></p>';
    box.insertAdjacentHTML('beforeend','<p class="note" id="target-diagnostic">'+explanation+'</p><details id="recall-joint"></details><div id="recall-lab"></div>');
    recallLab();
    $('confidence-study').onchange=e=>{confidenceStudy=e.target.value; recallIndex=0;recallMask=null; confidence(); $('confidence-study').focus({preventScroll:true});};
  }
  let compactEntry, deployRecords, deployMode='both';
  let deployCohort=params.get('noise')==='20'?'noisy':'clean';
  let deployRef=params.get('ref')==='sampled'?'sampled':'Ease16';
  let extraNoise=20;
  function channelView(a,b,observed,other) {
    const compare=$('shift-table');
    const calc=x=>window.SignalLab.fixedChannelScore(x,observed,extraNoise/100);
    const bar=x=>'<span class="shift-track" aria-hidden="true"><i style="width:'+percent(x,5)+'"></i></span>';
    const display=(name,base,tone)=>'<div class="shift-method '+tone+'"><b>'+name+'</b>'+
      ['N','W'].map(m=>{
        const value=calc(base[m]);
        return '<span class="shift-metric"><span>'+m+'</span>'+bar(value)+'<strong data-projected="'+m+'">'+percent(value)+'</strong></span>';
      }).join('')+'</div>';
    $('shift-value').textContent=extraNoise+'%';
    $('shift-noise').setAttribute('aria-valuetext',extraNoise+'%');
    compare.innerHTML=display('Split800',a,'left')+display(other,b,'right')+
      '<p class="note">'+t('固定策略的预期差值','Expected gaps with policies held fixed')+
      ' · N '+pp(calc(a.N)-calc(b.N))+' · W '+pp(calc(a.W)-calc(b.W))+'</p>';
  }
  let limitPair=0, limitDirection='AB', limitMethod='Split800';
  function showLimit() {
    if(!$('deploy-limit').open)return;
    const row=window.SIGNALLAB_DEPLOYMENT.snapshots[(deployCohort==='noisy'?80:0)+limitPair];
    const m=window.SignalLab.deploymentLimit(row,limitDirection,limitMethod);
    const title=t('队伍种子','Team seeds')+' '+row.seeds.A+' / '+row.seeds.B+' · '+limitDirection;
    const gap=m.valid?(m.gap<=1e-8?t('达到上限','At the limit'):t('距上限 ','Gap to limit ')+(100*m.gap).toFixed(3)+t(' 个百分点',' pp')):
      t('新搭档未达上限，不能据此计算保留差距。','New accuracy is below capacity. This bound cannot measure the gap.');
    const codes=(x)=>x.map(v=>v+1).join('  ');
    $('limit-view').innerHTML='<div class="note">'+title+'</div>'+
      '<div class="deploy-diff"><b>'+limitMethod+'</b>'+
      '<div><span>'+metricName('N')+'</span><b>'+percent(m.N)+'</b></div>'+
      '<div><span>'+metricName('W')+'</span><b>'+percent(m.W,3)+'</b></div>'+
      '<div><span>'+t('满分条件下 W 上限','W limit at capacity')+'</span><b>'+percent(m.upper,3)+'</b></div></div>'+
      '<strong id="limit-gap">'+gap+'</strong><p class="note">'+
      t('按目标 1 到 8，依次列出发送方的首选暗号。','Sender choices for targets 1 through 8, in order.')+'</p>'+
      '<div class="limit-map"><span>'+t('实际','Learned')+'</span><code>'+codes(m.choice)+'</code>'+
      '<span>'+t('一个上界解','One optimum')+'</span><code>'+codes(m.assignment)+'</code>'+
      (m.alternative?'<span>'+t('整圈平分','Balanced cycles')+'</span><code>'+codes(m.alternative.code)+'</code>':'')+'</div>'+
      (m.alternative?'<p class="note" id="limit-extra">'+t('补充试算。若能把有冲突的整圈刚好平分，优先整圈分配，否则沿用原法。这里两方都正确估计了对方的旧码表。','Post-hoc check. Split whole cycles evenly if possible. Otherwise keep the original rule. Both players inferred the other code correctly here.')+
        ' '+(m.alternative.changed?'W '+percent(m.W,3)+' → '+percent(m.alternative.W,3):t('本例保持原分配。','The assignment stays the same.'))+'</p>':'');
  }
  function deployment() {
    const result=window.SIGNALLAB_DEPLOYMENT.blocks['071'].result;
    const c=result.cohorts[deployCohort], records=deployRecords[deployCohort];
    const labels={sampled:t('双方按概率选','Both sample'),sender:t('仅发送方用首选','Sender takes top action'),
      receiver:t('仅接收方用首选','Receiver takes top action'),both:t('双方都用首选','Both take top actions')};
    const sampleLabel=t('Split800 · 双方按概率选','Split800 · Both sample');
    const controls=(id,title,entries,selected)=>'<label>'+title+'<select id="'+id+'">'+
      Object.entries(entries).map(([v,label])=>opt(v,label,selected)).join('')+'</select></label>';
    const arms=['Split800','Ease16','Keep65','N10','Whole'];
    const same=deployRef==='sampled';
    const key='Split800/'+deployMode, ref=same?'Split800/sampled':deployRef+'/'+deployMode;
    const a=c.scores[key], b=c.scores[ref], caption='Split800 − '+(same?sampleLabel:deployRef);
    const diffs=['N','W','success'].map(k=>'<div><span>'+metricName(k)+'</span><b>'+pp(a[k]-b[k])+'</b></div>').join('');
    const pairs=Array.from({length:80},(_,i)=>{
      const pairMean=(k,m)=>(records[i*2].scores[k][m]+records[i*2+1].scores[k][m])/2;
      return {n:pairMean(key,'N')-pairMean(ref,'N'),w:pairMean(key,'W')-pairMean(ref,'W')};
    });
    const both=pairs.filter(x=>x.n>1e-8&&x.w>1e-8).length;
    const allowed=pairs.filter(x=>x.n>=-1e-8&&x.w>1e-8).length;
    const caption2=t('较差侧提升且新搭档不下降','W higher and N at least as high');
    const table=[['',...['N','S','R','W','success','lowDirections'].map(metricName)]];
    table[0][0]=t('方法','Method');
    for(const arm of arms.concat(same&&deployMode!=='sampled'?['sampled']:[])) {
      const stats=arm==='sampled'?b:c.scores[arm+'/'+deployMode];
      const isRef=arm===(same?'sampled':deployRef);
      const title=arm==='sampled'?sampleLabel:arm;
      const klass=arm==='Split800'?'gain':isRef?'loss':'';
      table.push(['<span class="'+klass+'">'+title+'</span>',...['N','S','R','W','success'].map(k=>percent(stats[k])),
        stats.lowDirections+' / 160']);
    }
    const evidence=tag=>{
      const outcome=result.decisions[tag],yes=outcome.passed;
      const what=tag==='method'?t('同用首选，Split800 对 Ease16','Both top · Split800 vs Ease16'):
        t('同一份 Split800，双方首选对双方按概率选','Split800 · Both top vs both sampled');
      const ci=c.comparisons[tag], metrics=Object.keys(ci.thresholds);
      const count=metrics.length*2;
      const counts=name=>['lowDirections','anyLowPairs','lowPairMeans'].map(k=>c.scores[name][k]).join(' / ');
      const riskCounts=counts(result.references[tag])+' → '+counts(result.candidate);
      const rows=metrics.map(m=>{
        const v=ci.paired[m];
        return [metricName(m),diffPP(v.mean),'['+diffPP(v.lo)+', '+diffPP(v.hi)+']',
          (ci.passed[m]?'✓ ':'× ')+t('下限须高于 ','Lower limit above ')+diffPP(ci.thresholds[m])];
      });
      return '<div><h4>'+what+'</h4><p>'+t('两种噪声合计 '+count+' 项条件','Across both noise settings · '+count+' tests')+
        t(yes?'均通过':'未全部通过',yes?' all passed':' did not all pass')+' · '+
        (outcome.riskNoWorse?t('三种低分计数均未增加','No increase in any low count'):
          t('至少一项低分计数增加','At least one low count increased'))+'</p>'+
        cells([[t('指标','Metric'),t('差值','Change'),t('95% 区间','95% interval'),t('本条件判定','This setting')],...rows],
          'aria-label="'+what+'"')+'<p class="note">'+t('本组低分计数，按方向、任一方向低分的对数、双向均值低分的对数，依次为 ',
          'Low counts in this cohort, by direction, by pairs with any low direction and by low pair mean. ')+
        t('参照 → 候选 ','Reference → candidate ')+riskCounts+'</p></div>';
    };
    const refs={Ease16:'Ease16',Keep65:'Keep65',N10:'N10',Whole:'Whole',sampled:sampleLabel};
    const savedOpen=$('deploy-tests')?.open, savedShift=$('deploy-shift')?.open, savedLimit=$('deploy-limit')?.open;
    $('deployment').innerHTML='<div class="row-head"><h2>'+t('071 · 练完以后，还要随机选吗？','071 · Should trained players keep sampling?')+
      '</h2><span class="pill">'+t('两组各 80 对','Two groups of 80 pairs')+'</span></div>'+
      '<p class="note">'+t('只改变当前两人在磨合 5,000 回合后如何选动作。用首选时，每一行直接选概率最大的动作。两人分别回访时也沿用该规则，原搭档仍按原来的概率选。磨合期的实际成败不变。',
        'Change how the active players act after 5,000 interactions. Each top action is the most probable in its row. Each active player keeps that rule on return. Original partners still sample. Training results remain fixed.')+'</p>'+
      '<div class="deploy-controls">'+controls('deploy-noise',t('训练与评测噪声','Noise throughout'),{clean:'0%',noisy:'20%'},deployCohort)+
      controls('deploy-mode',t('当前两人的选择','Active players'),labels,deployMode)+
      controls('deploy-ref',t('与 Split800 比较','Compare Split800 with'),refs,deployRef)+'</div>'+
      '<div class="deploy-diff" id="deploy-comparison" aria-live="polite"><b>'+caption+'</b>'+diffs+'</div>'+
      '<p class="note" id="deploy-counts">'+caption2+' '+allowed+' / 80 · '+t('其中两项都提高 ','Both strictly higher ')+both+
      ' / 80'+t('。先平均每对的两个方向。差不超过 0.000001 个百分点视为持平。','. Average both directions per pair. Differences within 0.000001 pp count as ties.')+'</p>'+
      cells(table,'id="deploy-table" aria-label="'+t('部署方式对比','Action choice after training')+'"')+
      '<p class="note">'+t('Split800 和 Whole 需事先约定顺序，双方各有 800 回合示范，每人另需约 131 字节。前者拆分冲突环，后者整环分配。Ease16、Keep65、N10 没有这段约定。只有比较同一份 Split800 的两种出招方式，才能单独看出选动作的影响。',
        'Split800 and Whole require an agreed schedule, 800 demonstrations per side and about 131 extra bytes each. One divides conflict cycles and the other allocates whole cycles. Ease16, Keep65 and N10 have no such schedule. Comparing both readouts on one Split800 run isolates the effect of action choice.')+'</p>'+
      '<details id="deploy-tests"'+(savedOpen?' open':'')+'><summary>'+t('查看预设检验与风险','Check prespecified tests and risks')+'</summary>'+
      '<p class="note">'+t('区间为当前噪声下的配对差，单位为百分点。更改出招方式或参照不会改写预设比较。','Paired intervals use the selected noise level, in pp. Other controls leave the registered tests fixed.')+'</p>'+
      evidence('method')+evidence('readout')+'</details>'+
      '<details id="deploy-shift"'+(savedShift?' open':'')+'><summary>'+
      t('只在练完以后改变噪声，会怎样？','What if only the test noise changes?')+'</summary>'+
      '<p class="note">'+t('上表的队伍在 '+percent(c.noiseP,0)+' 噪声下训练。固定所有策略和出招方式，只调整评测时暗号被换成另一个暗号的概率。下方是公式推算，不会改写存档。',
      'The teams above trained with '+percent(c.noiseP,0)+' noise. Keep every policy and action rule fixed. Change only the chance of replacing a signal at test time. The estimates below leave the archive unchanged.')+'</p>'+
      '<div class="shift-control"><label for="shift-noise">'+t('评测噪声','Test noise')+'</label>'+
      '<input id="shift-noise" type="range" min="0" max="40" step="1" value="'+extraNoise+'">'+
      '<output id="shift-value" for="shift-noise"></output></div><div id="shift-table" aria-live="polite"></div>'+
      '<p class="note">'+t('细线表示随机猜测的 12.5%。噪声为 p 时，分数和这条线之间的距离缩为无噪声时的 1 − 8p/7。双方差距随噪声增大而缩小，排序不变。训练中加入噪声则可能改变学到的暗号。',
      'The marker is chance, 12.5%. Noise p scales the distance from chance by 1 − 8p/7 relative to a clean test. Differences narrow without changing the ranking. Noise during training can change the learned code.')+'</p></details>'+
      '<details id="deploy-limit"'+(savedLimit?' open':'')+'><summary>'+
      t('要让新搭档达到最高分，旧配合最多能保留多少？','What is the best possible W at maximum new accuracy?')+'</summary>'+
      '<p class="note">'+t('补充分析。固定双方都用首选，原搭档仍按概率选。用当前组的原始噪声，新搭档最高分为 '+percent(1-c.noiseP,0)+'。达到它时，8 个目标与 8 个暗号必须一一对应。逐一检查全部 40,320 种分配，找出对旧搭档较差一方最有利的分配。',
      'Post-hoc analysis. Both active roles use top actions. Original partners still sample. With the original noise level of this cohort, N can reach '+percent(1-c.noiseP,0)+'. Reaching it requires a one-to-one code. Check all 40,320 assignments for the best weaker-role score.')+'</p>'+
      '<div class="deploy-controls">'+controls('limit-pair',t('队伍对','Team pair'),
        Object.fromEntries(Array.from({length:80},(_,i)=>[i,'#'+(i+(deployCohort==='noisy'?81:1))])),String(limitPair))+
      controls('limit-dir',t('方向','Direction'),{AB:'AB',BA:'BA'},limitDirection)+
      controls('limit-arm',t('方法','Method'),Object.fromEntries(arms.map(x=>[x,x])),limitMethod)+'</div>'+
      '<button type="button" id="limit-case">'+t('查看 Split800 差距最大的一对','Largest Split800 gap')+'</button>'+
      '<div id="limit-view" aria-live="polite"></div>'+
      '<p class="note">'+t('这里的上界需要读到两个原搭档的完整策略，学习者没有这些信息。选择队伍即可单独复算。上面的出招与试算噪声选项不会修改此处的条件。',
      'This benchmark uses both original policies. Learners cannot see them. Choose any pair to recalculate. The action and hypothetical noise controls above leave this check fixed.')+'</p></details>'+
      '<p class="note">'+
      '<a href="reports/v080_deployment.csv" download>'+t('逐方向明细 CSV','Directional CSV')+'</a> · '+
      '<a href="configs/v080/071.json" download>'+t('预设方案 JSON','Plan JSON')+'</a> · '+
      '<a href="reports/v080_deployment.json" download>'+t('全部读数 JSON','All readouts JSON')+'</a></p>';
    $('deploy-limit').ontoggle=showLimit;
    $('limit-case').onclick=()=>{
      // One-based global indices 58 and 98 in the two sealed cohorts. The
      // independent full search also checks both example links in QA.
      limitPair=deployCohort==='noisy'?17:57;
      limitDirection='AB';limitMethod='Split800';
      $('limit-pair').value=String(limitPair);
      $('limit-dir').value=limitDirection;
      $('limit-arm').value=limitMethod;
      showLimit();
    };
    $('limit-pair').onchange=evt=>{limitPair=Number(evt.target.value);showLimit();};
    $('limit-dir').onchange=evt=>{limitDirection=evt.target.value;showLimit();};
    $('limit-arm').onchange=evt=>{limitMethod=evt.target.value;showLimit();};
    showLimit();
    const showChannel=()=>channelView(a,b,c.noiseP,refs[deployRef]);
    $('shift-noise').oninput=evt=>{extraNoise=Number(evt.target.value);showChannel();};
    showChannel();
    for(const selector of ['deploy-mode','deploy-ref','deploy-noise']) {
      $(selector).onchange=e=>{
        if(selector==='deploy-mode')deployMode=e.target.value;
        if(selector==='deploy-ref')deployRef=e.target.value;
        if(selector==='deploy-noise')deployCohort=e.target.value;
        deployment(); $(selector).focus({preventScroll:true});
      };
    }
  }
  function notes() {
    const topics=[];
    topics.push([t('三个不同的问题','Three different questions'),
      t('N 是和新搭档现在合作的期望正确率。S、R 分别把活跃的发送者、接收者交还冻结的原搭档，立即计算正确率。W 先在每个方向取 S、R 中较小的，再求平均。M 是两侧均值。累计成功率按磨合期实际成功次数计算。起点还没发生互动，所以显示横线。',
        'N is the expected accuracy of the new pair. S and R test each active role immediately with its frozen original partner. W averages the lower of S and R within each direction. M averages both. Training success counts actual hits since the swap, so it has no value before the first interaction.')]);
    if (!switching()) {
      const r=record(method());
      topics.push([t('谁没能保住旧暗号？','Whose old code failed?'),
        t('均匀猜测 8 个目标的正确率为 12.5%。当前 ', 'Chance is 12.5% for eight targets. At this checkpoint, ')+method()+
        t(' 最低方向 W 为 ',' has a minimum directional W of ')+percent(r.minW)+t('。至少一个方向 W 不超过 12.5% 的有 ','. Pairs with either direction at or below 12.5% · ')+
        r.anyLowPairs+'/'+summary.n+t(' 对，两个方向平均后仍在低分区的有 ','. Pairs still that low after averaging directions · ')+r.lowPairMeans+'/'+summary.n+
        t(' 对。样本中没有低分也不能保证以后不会出现。','. Observing no low scores cannot rule out future failures.')]);
    }
    if (isProbe()) topics.push([t('共同约定的代价','Cost of coordination'),
      t('Split800 要求双方预先知道试探顺序，各用 800 次互动轮流展示旧习惯，依据本地反馈协调冲突。它的计数器和偏好共需约 131 字节的额外状态，每次试探也计入预算。试探期保存的策略评分与试探动作的实际得分含义不同。',
        'Split800 assumes a shared schedule. Each side demonstrates its old preferences for 800 interactions and resolves conflicts using local feedback. Counters and preferences use about 131 packed bytes per agent. Probes consume budget. A policy snapshot during probing is distinct from actual probe success.')]);
    if (isCycles()) topics.push([t('记住、载入或重学','Remembering, reloading or relearning'),
      t('回访前才是原样保留。干预后立刻测量可能包含显式载入。回访 1,000 次后的分数还包含重学。Recall 需要知道搭档身份并保存两套首选动作。',
        'Before return measures retention. The next test may include explicit loading. Scores after 1,000 trials include relearning. Recall requires partner identity and two stored maps of preferred actions.')]);
    topics.push([t('常用方法','Core methods'),
      t('UL10 只让发送方学习。P10 把双方初始策略分数减半。N10 再把各自的策略强度维持 1,000 回合。Keep65 使双方从相同强度出发，短期平衡选择、保护自己的旧首选。当原首选动作的平均概率低于 0.65 时才保护。Ease16 在前 1,500 回合加大学习率，并提前结束保护。',
        'UL10 updates only the sender. P10 halves both policies’ initial scores. N10 also holds each side’s strength for 1,000 episodes. Keep65 starts both at equal strength, balances choices and briefly protects old favorites. The guard activates below 0.65 mean probability on old favorites. Ease16 raises the learning rate for the first 1,500 episodes and ends protection earlier.')]);
    $('notes').innerHTML='<h2>'+t('读数说明','Reading the results')+'</h2><div class="definitions">'+
      topics.map(([head,body])=>'<article><h3>'+head+'</h3><p>'+escape(body)+'</p></article>').join('')+'</div>';
    const path='reports/'+(switching()?'v080_switches':'v080_directions')+'.csv';
    $('foot').innerHTML='<div class="links"><strong>SignalLab · 0.8</strong><a href="'+path+'" download>'+
      (switching()?t('切换明细 CSV','Switch records CSV'):t('终点明细 CSV','Endpoint CSV'))+'</a>'+
      '<a href="reports/v080_bilateral.json" download>'+t('分析结果 JSON','Analysis JSON')+'</a>'+
      '<a href="configs/v080/'+state.block+'.json" download>'+t('实验设置 JSON','Study plan JSON')+'</a>'+
      '<a href="#content">'+t('回到顶部 ↑','Back to top ↑')+'</a></div>';
  }
  function announce() {
    $('status').textContent=label(state.block)+' · '+title(clock)+' · '+method()+' · '+metricName(primaryW())+
      ' '+percent(record(method())[primaryW()])+' · #'+(state.i+1)+' '+dirLabel(state.dir);
  }
  function render() {
    intro(); controls(); totals(); plots(); examples(); table(); confidence(); deployment();
    window.SignalLab.renderCompact(compactEntry,t,percent,pp,cells,metricName);
    notes(); announce();
    $('language').onclick=()=>{en=!en; render();};
    try {
      const dest=new URL(location.href);
      dest.searchParams.set('study',state.block); dest.searchParams.set('lang',en?'en':'zh');
      history.replaceState({},'',dest);
    } catch { /* Some browsers do not allow rewriting a file URL. */ }
  }
  function fail(err) {
    for (const id of ['controls','summary','chart-panel','examples','methods','confidence','deployment','compact','notes','foot']) $(id).hidden=true;
    $('error').hidden=false;
    $('error').textContent=t('未能读取完整的换人实验。请确认页面和 data 文件夹在同一项目中。','Cannot load the complete study. Check that the page and data folder are in the same project. ')+err.message;
  }
  try {
    if (data?.schemaVersion!=='signallab-partners-1' || !order.every(x=>data.blocks?.[x]&&data.details?.[x])) throw Error('Missing partner data');
    for (const id of order) validateStudy(id,data.blocks[id],data.details[id]);
    recallRecords=window.SignalLab.inspectRecall(window.SIGNALLAB_SELECTIVE);
    deployRecords=window.SignalLab.inspectDeployment(window.SIGNALLAB_DEPLOYMENT);
    compactEntry=window.SignalLab.inspectCompact(window.SIGNALLAB_DEPLOYMENT);
    const requested=params.get('study');
    loadBlock(order.includes(requested)?requested:order[0]);
    render();
  } catch (err) { fail(err); }
})();
