const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {inspectDeployment}=require('../src/core/deployment.js');
const source=fs.readFileSync(path.join(__dirname,'../data/deployment_data.js'),'utf8').trim();
assert.ok(source.startsWith('window.SIGNALLAB_DEPLOYMENT = ')&&source.endsWith(';'));
const data=JSON.parse(source.slice(source.indexOf('=')+1,-1));
test('All 6,400 directional readouts match CSV including fixed old partners',()=>{
  const cohorts=inspectDeployment(data);
  const rows=fs.readFileSync(path.join(__dirname,'../reports/v080_deployment.csv'),'utf8').trim().split(/\r?\n/);
  const keys=rows.shift().split(',');
  const seen=new Set();
  for(const row of rows){
    const values=row.split(',');
    const x=Object.fromEntries(keys.map((key,i)=>[key,values[i]]));
    const i=Number(x.i), label=i>=80?'noisy':'clean';
    const record=cohorts[label][2*(i%80)+Number(x.direction==='BA')];
    const tag=x.arm+'/'+x.readout;
    const y=record.scores[tag];
    const index=[i,x.direction,tag].join('/');
    assert.ok(!seen.has(index));
    seen.add(index);
    assert.equal(record.i,i);
    assert.equal(record.dir,x.direction);
    assert.equal(record.seeds.A,Number(x.A));
    assert.equal(record.seeds.B,Number(x.B));
    assert.equal(Number(x.noiseP),i>=80 ? .2 : 0);
    for(const key of ['N','S','R','W','success']){
      assert.ok(Math.abs(y[key]-Number(x[key]))<1e-12,index+' '+key);
    }
    const base=record.scores[x.arm+'/sampled'];
    assert.equal(y.success,base.success);
    if(x.readout==='sender')assert.equal(y.R,base.R);
    if(x.readout==='receiver')assert.equal(y.S,base.S);
  }
  assert.equal(seen.size,6400);
});
test('Untrusted decision, interval, sample, role or policy never renders as a valid study',()=>{
  for(const change of [
    d=>{d.activeReadoutOnly=false;},
    d=>{d.snapshots[79].p=.2;},
    d=>{d.snapshots[81].seeds.A=d.snapshots[82].seeds.A;},
    d=>{d.snapshots[3].directions.AB.Ease16=d.snapshots[3].directions.BA.N10;},
    d=>{d.snapshots[0].directions.BA.Whole[1]=5001;},
    d=>{d.blocks['071'].result.cohorts.noisy.comparisons.method.paired.W.lo+=.01;},
    d=>{const x=d.blocks['071'].result.decisions.readout;x.recommend=!x.recommend;}
  ]){
    const clone=structuredClone(data);
    change(clone);
    assert.throws(()=>inspectDeployment(clone));
  }
});

test('Fixed-policy test noise matches a fresh sum over targets, sent and received symbols',()=>{
  const {fixedChannelScore}=require('../src/core/deployment.js');
  const {decodeBilateral}=require('../src/core/bilateral.js');
  const {softmaxMatrix}=require('../src/core/policy.js');
  const cohorts=inspectDeployment(data);
  const top=M=>M.map(row=>row.map((_,i)=>Number(i===row.indexOf(Math.max(...row)))));
  function direct(S,R,p){
    let sum=0;
    const k=R.length;
    for(let t=0;t<8;t++)for(let sent=0;sent<k;sent++)for(let received=0;received<k;received++){
      const probability=sent===received?1-p:p/(k-1);
      sum+=S[t][sent]*probability*R[received][t]/8;
    }
    return sum;
  }
  function same(a,b){assert.ok(Math.abs(a-b)<1e-12,a+' vs '+b);}
  let checked=0;
  for(const item of data.snapshots) for(const dir of ['AB','BA']){
    const oldR=softmaxMatrix(decodeBilateral(item.originals[dir[0]],8).receiver);
    const oldS=softmaxMatrix(decodeBilateral(item.originals[dir[1]],8).sender);
    const scores=cohorts[item.p?'noisy':'clean'][2*(item.i%80)+Number(dir==='BA')].scores;
    for(const [arm,[snap]] of Object.entries(item.directions[dir])){
      const {sender,receiver}=decodeBilateral(snap,8);
      const send=[softmaxMatrix(sender),top(sender)],receive=[softmaxMatrix(receiver),top(receiver)];
      for(const [m,i,j] of [['both',1,1],['sampled',0,0],['sender',1,0],['receiver',0,1]]){
        const base=scores[arm+'/'+m];
        for(const p of [0,.07,.2,.4]){
          const x=direct(send[i],oldR,p), y=direct(oldS,receive[j],p);
          const expected={N:direct(send[i],receive[j],p),S:x,R:y,W:Math.min(x,y)};
          for(const name of Object.keys(expected))same(fixedChannelScore(base[name],item.p,p),expected[name]);
          checked++;
        }
      }
    }
  }
  assert.equal(checked,25600);
  const S=softmaxMatrix(Array.from({length:8},(_,i)=>[i,1,i%3,8-i]));
  const R=softmaxMatrix(Array.from({length:4},(_,m)=>Array.from({length:8},(_,i)=>Math.abs(m-i))));
  for(const p of [0,.2,.31,.4])same(fixedChannelScore(direct(S,R,.2),.2,p,4),direct(S,R,p));
  for(const args of [[1,.2,0],[.3,.1,.41],[NaN,0,0],[.51,0,0,4],[1,0,0,6]])assert.throws(()=>fixedChannelScore(...args));
});

test('Exhaustive 8! bound is attainable and restricted to maximum N',()=>{
  const {deploymentLimit}=require('../src/core/deployment.js');
  const {decodeBilateral}=require('../src/core/bilateral.js');
  const {softmaxMatrix}=require('../src/core/policy.js');
  const {computeAnalyticalAccuracy:metric}=require('../src/core/metrics.js');
  const cohorts=inspectDeployment(data);
  let eligible=0, excluded=0;
  for(const item of data.snapshots)for(const dir of ['AB','BA']){
    const arm=item.i%2?'Split800':'N10';
    const bound=deploymentLimit(item,dir,arm);
    const observed=cohorts[item.p?'noisy':'clean'][2*(item.i%80)+Number(dir==='BA')].scores[arm+'/both'];
    const origR=softmaxMatrix(decodeBilateral(item.originals[dir[0]],8).receiver);
    const origS=softmaxMatrix(decodeBilateral(item.originals[dir[1]],8).sender);
    const a=bound.assignment.map(m=>bound.assignment.map((_,j)=>Number(j===m)));
    const b=a.map((_,j)=>a.map(row=>row[j]));
    const limit=Math.min(metric(a,origR,item.p),metric(origS,b,item.p));
    assert.ok(Math.abs(limit-bound.upper)<1e-12);
    assert.ok(Math.abs(metric(a,b,item.p)-(1-item.p))<1e-12);
    assert.equal(observed.W,bound.W);
    assert.equal(observed.N,bound.N);
    if(bound.valid){
      assert.ok(Math.abs(bound.W+bound.gap-limit)<1e-12);
      eligible++;
    } else {
      assert.equal(bound.gap,null);
      excluded++;
    }
  }
  assert.ok(eligible>0&&excluded>0);
});


test('Balanced cycles repair both highlighted directional examples using top mappings',()=>{
  const {deploymentLimit}=require('../src/core/deployment.js');
  for(const index of [57,97]){
    const u=deploymentLimit(data.snapshots[index],"AB","Split800");
    assert.ok(u.valid&&u.alternative.changed);
    assert.ok(u.alternative.W<=u.upper+1e-12);
    assert.deepEqual([...u.alternative.code].sort(),[0,1,2,3,4,5,6,7]);
  }
});
