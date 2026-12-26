/* Recompute deployment expectations from unrounded matrices. Originals stay sampled. */
(function(root, factory) {
  if (typeof module==='object' && module.exports) {
    module.exports=factory(Object.assign({},require('./metrics.js'),require('./policy.js'),require('./bilateral.js')));
  } else Object.assign(root.SignalLab,factory(root.SignalLab));
})(typeof globalThis!=='undefined'?globalThis:this,function (L) {
  'use strict';
  const measures=['N','S','R','W','success'];
  const arms=['N10','Keep65','Ease16','Whole','Split800'];
  const modes=['sampled','sender','receiver','both'];
  const mean=v=>v.reduce((a,x)=>a+x,0)/v.length;
  function check(ok) { if(!ok)throw Error('Inconsistent deployment evidence'); }
  function close(a,b) { check(Number.isFinite(b)&&Math.abs(a-b)<1e-10); }
  function top(matrix) {
    return matrix.map(row=>{
      const winner=L.argmax(row);
      return row.map((v,k)=>Number(k===winner));
    });
  }
  function readDirection(pair,d) {
    const home=L.decodeBilateral(pair.originals[d[0]],8);
    const away=L.decodeBilateral(pair.originals[d[1]],8);
    const oldReceiver=L.softmaxMatrix(home.receiver), oldSender=L.softmaxMatrix(away.sender);
    const score=(a,b)=>L.computeAnalyticalAccuracy(a,b,pair.p);
    const scores={};
    check(Object.keys(pair.directions[d]).length===arms.length);
    for(const arm of arms) {
      const [binary,hits]=pair.directions[d][arm];
      check(Number.isInteger(hits)&&hits>=0&&hits<=5000);
      const active=L.decodeBilateral(binary,8);
      const send=[L.softmaxMatrix(active.sender),top(active.sender)];
      const receive=[L.softmaxMatrix(active.receiver),top(active.receiver)];
      for(const mode of modes) {
        const a=send[Number(mode==='sender'||mode==='both')];
        const b=receive[Number(mode==='receiver'||mode==='both')];
        const S=score(a,oldReceiver), R=score(oldSender,b);
        scores[arm+'/'+mode]={N:score(a,b),S,R,W:Math.min(S,R),success:hits/5000};
      }
    }
    return {i:pair.i,dir:d,seeds:pair.seeds,scores};
  }
  function inspectDeployment(data) {
    check(data.schema==='signallab-deployment-1'&&data.activeReadoutOnly===true&&data.snapshots.length===160);
    const {result:r,verification:v}=data.blocks['071'];
    check(v.uniqueProbeInteractions===512000&&v.scoreRows===6400&&data.reservation.collisions===0);
    check(r.block==='071'&&r.n===160&&r.candidate==='Split800/both');
    check(arms.join()===r.arms.join()&&modes.join()===r.readouts.join());
    const refs={method:'Ease16/both',readout:'Split800/sampled',keep:'Keep65/both',norm:'N10/both',allocation:'Whole/both'};
    const gates={method:{N:-.01,W:.02,success:.10},readout:{N:.01,W:-.01}};
    const byNoise={};
    for (const name of ['clean','noisy']) {
      const base=name==='clean'?0:80, p=base ? .2 : 0;
      const c=r.cohorts[name],probes=v.probeChecksByCohort[name];
      check(probes.wrongEstimate===0&&probes.incomplete===0&&probes.disagreement===0);
      check(c.n===80&&c.noiseP===p&&Object.keys(c.scores).length===arms.length*modes.length);
      const records=data.snapshots.slice(base,base+80).flatMap((item,i)=>{
        const seed=(base?620001:610001)+i*10;
        check(item.i===base+i&&item.p===p&&item.seeds.A===seed&&item.seeds.B===seed+2000);
        return ['AB','BA'].map(d=>readDirection(item,d));
      });
      byNoise[name]=records;
      const indices=Array.from({length:80},(_,i)=>i);
      const avg=(key,m,i)=>(records[2*i].scores[key][m]+records[2*i+1].scores[key][m])/2;
      for (const [key,t] of Object.entries(c.scores)) {
        const xs=records.map(row=>row.scores[key]);
        for(const m of measures)close(mean(xs.map(x=>x[m])),t[m]);
        close(Math.min(...xs.map(x=>x.W)),t.minW);
        check(t.lowDirections===xs.filter(x=>x.W<=.125).length);
        check(t.anyLowPairs===indices.filter(i=>Math.min(xs[2*i].W,xs[2*i+1].W)<=.125).length);
        check(t.lowPairMeans===indices.filter(i=>avg(key,'W',i)<=.125).length);
      }
      for (const [tag,other] of Object.entries(refs)) {
        check(r.references[tag]===other);
        const comp=c.comparisons[tag], key=r.candidate;
        const dx=m=>indices.map(i=>avg(key,m,i)-avg(other,m,i));
        for(const m of measures) {
          const delta=dx(m), z=mean(delta), g=comp.paired[m];
          const half=1.9904502102301285*Math.sqrt(mean(delta.map(x=>(x-z)**2))/79);
          close(z,g.mean); close(z-half,g.lo); close(z+half,g.hi);
        }
        const n=dx('N'),w=dx('W');
        check(comp.jointGains===indices.filter(i=>w[i]>1e-8&&n[i]>1e-8).length);
        check(comp.sameOrBetterNAndHigherW===indices.filter(i=>w[i]>1e-8&&n[i]>=-1e-8).length);
        const risk=['lowDirections','anyLowPairs','lowPairMeans'].every(m=>c.scores[key][m]<=c.scores[other][m]);
        check(risk===comp.riskNoWorse);
        if (gates[tag]) {
          const results=Object.entries(gates[tag]).map(([m,cutoff])=>{
            const ok=comp.paired[m].lo>cutoff;
            check(comp.passed[m]===ok&&comp.thresholds[m]===cutoff);
            return ok;
          });
          check(results.every(Boolean)===comp.both);
        }
      }
    }
    for(const tag of Object.keys(gates)) {
      const outcomes=['clean','noisy'].map(c=>r.cohorts[c].comparisons[tag]);
      const passed=outcomes.every(x=>x.both), risk=outcomes.every(x=>x.riskNoWorse);
      const d=r.decisions[tag];
      check(d.passed===passed&&d.riskNoWorse===risk&&d.recommend===(passed&&risk));
    }
    return byNoise;
  }
  // For eight equiprobable targets and K symbols, changing only the symmetric
  // channel multiplies the accuracy gap above chance by (1 - p*K/(K-1)).
  // A positive factor commutes with min(S,R), even before averaging.
  function fixedChannelScore(value, measuredAt, evaluateAt, k=8) {
    check([4,8].includes(k));
    check([measuredAt,evaluateAt].every(x=>Number.isFinite(x)&&x>=0&&x<=.4));
    check(Number.isFinite(value)&&value>=-1e-12&&value<=1+1e-12);
    const scale=p=>1-p*k/(k-1);
    const clean=.125+(value-.125)/scale(measuredAt);
    check(clean>=-1e-10&&clean<=k/8+1e-10);
    const next=.125+(clean-.125)*scale(evaluateAt);
    return Math.min(1,Math.max(0,next));
  }
  // Post-hoc benchmark. Enumerate all 8! possible codes for just one
  // direction on request, keeping the original teammates stochastic.
  // Supplement only. In 071 every local estimate matched the repaired code.
  // The baseline here is the recorded Split800, kept separate from the variant.
  function cycleBalance(ownS,ownR,base) {
    function repair(rows){
      const values=rows.map(row=>row.indexOf(Math.max(...row)));
      const missing=values.map((_,k)=>k).filter(k=>!values.includes(k));
      return values.map((v,k)=>values.indexOf(v)===k?v:missing.shift());
    }
    const a=repair(ownS), b=repair(ownR), other=b.map((_,i)=>b.indexOf(i));
    const used=new Set(), groups=[];
    for(let i=0;i<8;i++){
      const ring=[];
      for(let k=i;!used.has(k);k=a.indexOf(other[k])){
        used.add(k);ring.push(k);
      }
      if(ring.length>1)groups.push(ring);
    }
    const n=groups.flat().length;
    const count=v=>v.filter((x,j)=>x===base[j]).length;
    if(n%2===0&&Math.min(count(a),count(other))<8-n/2) {
      for(let mask=1;mask<(1<<groups.length);mask++){
        const indices=groups.filter((_,j)=>mask&(1<<j)).flat();
        if(indices.length===n/2)return a.map((x,i)=>indices.includes(i)?other[i]:x);
      }
    }
    return base;
  }
  function deploymentLimit(pair,direction,arm) {
    check(['AB','BA'].includes(direction)&&arms.includes(arm));
    const p=pair.p;
    check(p===0||p===.2);
    const oldS=L.softmaxMatrix(L.decodeBilateral(pair.originals[direction[1]],8).sender);
    const oldR=L.softmaxMatrix(L.decodeBilateral(pair.originals[direction[0]],8).receiver);
    const active=L.decodeBilateral(pair.directions[direction][arm][0],8);
    const s=top(active.sender),r=top(active.receiver);
    const score=(x,y)=>L.computeAnalyticalAccuracy(x,y,p);
    const choice=s.map(row=>row.indexOf(1));
    const valid=choice.every((m,t)=>r[m][t]===1);
    const N=score(s,r),W=Math.min(score(s,oldR),score(oldS,r));
    let best=-1, winner, visited=0;
    const path=[];
    function enumerate(t,used,x,y) {
      if(t===8){
        visited++;
        if(Math.min(x,y)>best){best=Math.min(x,y);winner=path.slice();}
        return;
      }
      for(let m=0;m<8;m++)if(!(used&(1<<m))){
        path[t]=m;
        enumerate(t+1,used|(1<<m),x+oldR[m][t],y+oldS[t][m]);
      }
    }
    enumerate(0,0,0,0);
    check(visited===40320);
    const upper=fixedChannelScore(best/8,0,p);
    check(!valid||W<=upper+1e-12);
    let alternative=null;
    if(arm==='Split800'&&valid){
      const originalSender=L.decodeBilateral(pair.originals[direction[0]],8).sender;
      const originalReceiver=L.decodeBilateral(pair.originals[direction[1]],8).receiver;
      const different=cycleBalance(originalSender,originalReceiver,choice);
      const v=different.map(m=>different.map((_,i)=>Number(i===m)));
      const w=v.map((_,j)=>v.map(row=>row[j]));
      check(Math.abs(score(v,w)-(1-p))<1e-12);
      alternative={code:different,changed:different.some((x,i)=>x!==choice[i]),
        W:Math.min(score(v,oldR),score(oldS,w))};
    }
    return {N,W,valid,assignment:winner,choice,alternative,upper,gap:valid?Math.max(0,upper-W):null};
  }
  return {inspectDeployment,fixedChannelScore,deploymentLimit};
});
