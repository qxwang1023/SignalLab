/* Scheduled probes, independently checked from the saved directional scores. */
(function(root,factory){
  if(typeof module==='object'&&module.exports)module.exports=factory();
  else Object.assign(root.SignalLab,factory());
})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  const mean=xs=>xs.reduce((total,x)=>total+x,0)/xs.length;
  const check=ok=>{if(!ok)throw Error('Inconsistent compact evidence');};
  const close=(a,b)=>check(Number.isFinite(b)&&Math.abs(a-b)<1e-10);
  const bit=x=>x===0||x===1;
  const bound=(x,top)=>Number.isInteger(x)&&x>=0&&x<=top;

  // The interactive example uses a new, isolated row. Values follow the
  // 350-demonstration schedule. One row fits exactly in 16 packed bits.
  function demoCounters(events,row=0,original=0){
    check(Array.isArray(events)&&events.length<=350&&bound(row,7)&&bound(original,7));
    const full=Array(8).fill(0);
    let packed=(row<<3)|original;
    function best(){
      let a=row;
      for(let k=1;k<8;k++){
        const j=(row+k)%8;
        if(full[j]>full[a])a=j;
      }
      return a;
    }
    for(const hit of events){
      check(bit(hit));
      const j=best();
      check(((packed>>3)&7)===j);
      full[j]+=hit?2:-1;
      if(hit)packed+=128;
      else if(packed>=64)packed-=64;
      else packed=(((j+1)%8)<<3)|(packed&7);
      check(packed<=65535&&((packed>>3)&7)===best());
    }
    return {full,action:best(),credit:packed>>6,original:packed&7,packed};
  }

  function inspectCompact(data){
    const {result:r,screen,verification:v,reservation:z}=data.blocks['072'];
    check(v.compactInteractions===4800000&&v.uniqueEnvironmentSteps===2400000&&
      v.matchedFullProbeInteractions===768000&&v.scoreRows===1440&&v.directions===480);
    check(z.newPairs===240&&z.collisions===0);
    const arms=['Full','Stop800','Short'], steps=[5000,1600,700], bytes=[131,17,16];
    check(r.arms.join()===arms.join()&&r.n===240&&r.horizon===5000&&r.block==='072'&&r.length===350);
    const lengths=[50,75,100,125,150,175,200,225,250,300,350,400,500,600,800];
    check(screen.archivedInteractionsChecked===512000&&screen.results.length===lengths.length);
    let lastFailed=-1;
    screen.results.forEach((entry,k)=>{
      check(entry.length===lengths[k]);
      let eligible=true;
      for(const label of ['clean','noisy']){
        const x=entry[label];
        check(x.directions===160&&['wrong','disagree','different','changedLater'].every(m=>bound(x[m],160)));
        check(bound(x.probeHits,160*2*entry.length));
        if(x.wrong||x.disagree||x.different)eligible=false;
      }
      check(eligible===entry.eligible);
      if(!eligible)lastFailed=k;
    });
    check(screen.cleanScreen===true&&screen.selected===lengths[lastFailed+1]&&r.length===screen.selected);
    const rows=data.compactRows;
    check(rows.length===1440);
    const risk=['lowDirections','anyLowPairs','lowPairMeans'];
    const fields=['N','W','S','R','success'];
    let good=true,safe=true;
    for(const label of ['clean','noisy']){
      const c=r.cohorts[label], noisy=label==='noisy';
      const offset=noisy?120:0,p=noisy ? .2 : 0;
      check(c.p===p&&c.n===120);
      const byArm={};
      arms.forEach((arm,j)=>{
        const vals=[],pairs=[];
        check(r.packedBytes[arm]===bytes[j]);
        for(let ix=0;ix<120;ix++){
          const i=ix+offset,seed=(noisy?720001:710001)+10*ix;
          for(const d of [0,1]){
            const index=6*i+3*d+j;
            const u=rows[index];
            check(u.i===i&&u.direction===(d?'BA':'AB')&&u.arm===arm&&u.noiseP===p);
            check(u.A===seed&&u.B===seed+2000&&u.adaptive===steps[j]&&u.probes===(j===2?700:1600));
            check(bound(u.hits,5000)&&bound(u.hits1600,1600)&&bound(u.probeHits,u.probes)&&
              bound(u.hits1600-u.probeHits,1600-u.probes)&&bound(u.hits-u.hits1600,3400));
            check(fields.every(k=>Number.isFinite(u[k])&&u[k]>=0&&u[k]<=1+1e-12));
            check([u.estimateError,u.miss,u.disagreement,u.different].every(bit));
            close(u.hits/5000,u.success);
            close(Math.min(u.S,u.R),u.W);
            check(u.miss===Number(u.N<1-p-1e-10));
            check(u.N<=1-p+1e-10);
            if(j===0)check(u.different===0);
            if(j>0&&!u.different){
              const full=rows[index-j];
              for(const field of ['N','S','R','W'])close(full[field],u[field]);
              if(j===2&&!rows[index-1].different){
                // Identical frozen actions see the same draws after the 1,600 checkpoint.
                const other=rows[index-1];
                check(u.hits-u.hits1600===other.hits-other.hits1600);
              }
            }
            if(j===1)check(u.hits1600===rows[index-1].hits1600&&u.estimateError===rows[index-1].estimateError);
            if(j>0)check(u.disagreement===u.miss);
            vals.push(u);
          }
          pairs.push(vals.slice(-2));
        }
        const x=c.scores[arm];
        for(const m of fields)close(mean(vals.map(v=>v[m])),x[m]);
        close(mean(vals.map(v=>v.hits1600/1600)),x.first1600);
        close(mean(vals.map(v=>v.probeHits/v.probes)),x.duringProbes);
        close(Math.min(...vals.map(v=>v.W)),x.minW);
        for(const k of ['miss','estimateError','disagreement','different']){
          check(x[k]===vals.filter(v=>v[k]).length);
        }
        check(x.lowDirections===vals.filter(v=>v.W<=.125).length);
        check(x.anyLowPairs===pairs.filter(([a,b])=>Math.min(a.W,b.W)<=.125).length);
        check(x.lowPairMeans===pairs.filter(([a,b])=>a.W+b.W<=.25).length);
        check(x.pairsWithMiss===pairs.filter(([a,b])=>a.miss||b.miss).length);
        byArm[arm]=pairs.map(([a,b])=>Object.fromEntries(fields.map(k=>[k,(a[k]+b[k])/2])));
      });
      for(const [tag,left,right] of [['primary','Short','Full'],['freeze','Stop800','Full'],['duration','Short','Stop800']]){
        const ct=c.comparisons[tag], primary=tag==='primary';
        const gates=primary?{N:-.005,W:-.005,success:.01}:{};
        const noWorse=risk.every(m=>c.scores[left][m]<=c.scores[right][m]);
        check(noWorse===ct.riskNoWorse);
        check(Object.keys(ct.thresholds).length===Object.keys(gates).length);
        let passed=true;
        for(const m of fields){
          const changes=byArm[left].map((a,i)=>a[m]-byArm[right][i][m]);
          const avg=mean(changes);
          const half=1.9800998764569397*Math.sqrt(mean(changes.map(x=>(x-avg)**2))/119);
          const interval=ct.paired[m];
          check(interval.wins===changes.filter(x=>x>0).length&&interval.losses===changes.filter(x=>x<0).length);
          close(avg,interval.mean);close(avg-half,interval.lo);close(avg+half,interval.hi);
          if(m in gates){
            check(ct.thresholds[m]===gates[m]&&ct.passed[m]===(interval.lo>gates[m]));
            passed=passed&&ct.passed[m];
          }
        }
        if(primary){
          check(ct.both===passed);
          good=good&&passed;
          safe=safe&&noWorse;
        }
      }
    }
    check(r.passed===good&&r.riskNoWorse===safe&&r.recommend===(good&&safe));
    return {...data.blocks['072'],rows};
  }
  return {demoCounters,inspectCompact};
});
