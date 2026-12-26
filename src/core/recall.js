/* Recover single-target actions from archived probabilities. No training is run. */
(function(root, factory) {
  if (typeof module==='object' && module.exports) {
    module.exports=factory(Object.assign({},require('./metrics.js'),require('./policy.js'),require('./bilateral.js')));
  } else Object.assign(root.SignalLab,factory(root.SignalLab));
})(typeof globalThis!=='undefined'?globalThis:this,function (L) {
  'use strict';
  const metrics=['N','S','R','M','W','success'];
  const learners=['UL10','N10','Keep65'];
  const mean=xs=>xs.reduce((sum,x)=>sum+x,0)/xs.length;
  function insist(test) { if (!test) throw Error('Inconsistent selective recall data'); }
  function close(x,y) { insist(Number.isFinite(y)&&Math.abs(x-y)<1e-10); }
  function probabilities(raw,k) {
    const x=L.decodeBilateral(raw,k);
    return {S:L.softmaxMatrix(x.sender),R:L.softmaxMatrix(x.receiver)};
  }
  function readoutState(pair,dir,result) {
    const {K,noiseP,selected}=result;
    insist(['AB','BA'].includes(dir)&&learners.includes(selected.base));
    const own=probabilities(pair.originals[dir[0]],K);
    const other=probabilities(pair.originals[dir[1]],K);
    const policies={};
    for(const name of learners) {
      const [data,hits]=pair.directions[dir][name];
      insist(Number.isInteger(hits)&&hits>=0&&hits<=5000);
      policies[name]={...probabilities(data,K),success:hits/5000};
    }
    const trained=policies[selected.base], old=own.S.map(x=>L.argmax(x));
    const top=trained.S.map(x=>L.argmax(x));
    const confidence=trained.S.map((x,i)=>x[top[i]]);
    return {K,noiseP,old,top,confidence,trained,oldSender:other.S,oldReceiver:own.R,policies,
            represented:confidence.map((_,i)=>trained.R.some(prob=>L.argmax(prob)===i)),
            preset:confidence.map(p=>p<selected.cutoff)};
  }
  function evaluateReadout(state,mask,rotate=false,model=state.trained) {
    insist(Array.isArray(mask)&&mask.length===8&&mask.every(v=>typeof v==='boolean'));
    const sender=model.S.map((row,i)=>{
      if (!mask[i]) return row;
      const action=(state.old[i]+Number(rotate))%state.K;
      return row.map((x,j)=>Number(j===action));
    });
    const accuracy=(s,r)=>L.computeAnalyticalAccuracy(s,r,state.noiseP);
    const N=accuracy(sender,model.R), S=accuracy(sender,state.oldReceiver),R=accuracy(state.oldSender,model.R);
    const changed=mask.filter((yes,i)=>yes&&L.argmax(model.S[i])!==L.argmax(sender[i])).length;
    return {N,S,R,M:(S+R)/2,W:Math.min(S,R),success:model.success,restored:mask.filter(Boolean).length,changed};
  }
  function inspectRecall(obj) {
    insist(obj.schema==='selective-release-1');
    const sel=obj.blocks['060'].result.selection, eligible=sel.all.filter(x=>x.eligible);
    insist(sel.all.length===21 && eligible.length===sel.qualified && (eligible[0]?.name??null)===sel.winner);
    const result={};
    for (const [id,n,k,p,start] of [['067',120,4,0,410001],['068',40,4,.2,420001],['069',40,8,0,430001]]) {
      const body=obj.blocks[id].result, snapshots=obj.snapshots[id];
      insist(body.n===n && n===snapshots.length && body.K===k && body.noiseP===p && body.block===id);
      insist(body.selected.base+'@'+Math.round(100*body.selected.cutoff)===(sel.winner||'UL10@75'));
      const names=[...learners,'Restore','Rotate'];
      const none=Array(8).fill(false);
      const split={};
      for (const a of ['represented','absent']) split[a]={targets:0,restored:0,changedFavorite:0,oldCodeExact:0};
      const records=snapshots.flatMap((pair,i)=>{
        insist(pair.seeds.A===start+10*i&&pair.seeds.B===pair.seeds.A+2000);
        return ['AB','BA'].map(dir=>{
          const state=readoutState(pair,dir,body);
          state.represented.forEach((visible,g)=>{
            const cat=split[visible?'represented':'absent'];
            cat.targets++;
            if (state.preset[g]) {
              cat.restored++;
              cat.changedFavorite+=Number(state.old[g]!==state.top[g]);
              cat.oldCodeExact+=Number(L.argmax(state.oldReceiver[state.old[g]])===g);
            }
          });
          const scores={};
          for (const a of learners) scores[a]=evaluateReadout(state,none,false,state.policies[a]);
          scores.Restore=evaluateReadout(state,state.preset);
          scores.Rotate=evaluateReadout(state,state.preset,true);
          return {i,dir,seeds:pair.seeds,scores};
        });
      });
      const splits=obj.blocks[id].targetDiagnostics;
      insist(splits.targets===16*n);
      for(const [key,q] of Object.entries(split)) for(const [field,value] of Object.entries(q))
        insist(value===splits.groups[key][field]);
      const avg=(i,a,m)=>(records[2*i].scores[a][m]+records[2*i+1].scores[a][m])/2;
      const array=Array.from({length:n},(_,i)=>i);
      for (const a of names) {
        const rows=records.map(x=>x.scores[a]),score=body.scores[a];
        for (const m of [...metrics,'restored','changed']) close(mean(rows.map(x=>x[m])),score[m]);
        close(Math.min(...rows.map(x=>x.W)),score.minW);
        insist(rows.filter(x=>x.W<=.125).length===score.lowDirections &&
               array.filter(i=>Math.min(rows[2*i].W,rows[2*i+1].W)<=.125).length===score.anyLowPairs &&
               array.filter(i=>avg(i,a,'W')<=.125).length===score.lowPairMeans);
        if (a==='Restore') continue;
        for (const m of metrics) {
          const dx=array.map(i=>avg(i,'Restore',m)-avg(i,a,m));
          const center=mean(dx), tc=n===120?1.9800998764569397:2.022690920036761;
          const half=tc*Math.sqrt(mean(dx.map(x=>(x-center)**2))/(n-1)), v=body.vs[a][m];
          close(center,v.mean);close(center-half,v.lo);close(center+half,v.hi);
        }
      }
      const ok=['lowDirections','anyLowPairs','lowPairMeans'].every(f=>body.scores.Restore[f]<=body.scores.N10[f]);
      insist(body.riskNoWorse===ok);
      if (id==='067'&&sel.winner) {
        const prior=body.vs.N10,base=body.vs[body.selected.base];
        const checks={N10_N:prior.N.lo>-.01,N10_W:prior.W.lo>.02,base_N:base.N.lo>-.005,base_W:base.W.lo>.02};
        const pass=Object.values(checks).every(Boolean);
        insist(Object.keys(checks).every(k=>checks[k]===body.tests[k]) && body.passed===pass && body.recommend===(pass&&ok));
      } else insist(body.passed===null&&body.recommend===null);
      result[id]=records;
    }
    return result;
  }
  return {readoutState,evaluateReadout,inspectRecall};
});
