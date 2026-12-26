const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {readoutState,evaluateReadout,inspectRecall}=require('../src/core/recall.js');
const source=fs.readFileSync(path.join(__dirname,'../data/selective_data.js'),'utf8').trim();
assert.ok(source.startsWith('window.SIGNALLAB_SELECTIVE = ')&&source.endsWith(';'));
const data=JSON.parse(source.slice(source.indexOf('=')+1,-1));
const loadCSV=()=>{
  const lines=fs.readFileSync(path.join(__dirname,'../reports/v080_selective.csv'),'utf8').trim().split(/\r?\n/);
  const headers=lines.shift().split(',');
  const map=new Map();
  for (const line of lines) {
    const values=line.split(',');
    assert.equal(headers.length,values.length);
    const row=Object.fromEntries(headers.map((h,i)=>[h,values[i]]));
    map.set([row.block,row.i,row.direction,row.arm].join('/'),row);
  }
  return map;
};
test('All 2,000 held-out direction/readout combinations reproduce the external CSV',()=>{
  const expected=loadCSV(), batches=inspectRecall(data);
  let count=0;
  for (const [b,batch] of Object.entries(batches)) for (const sample of batch) {
    for(const [a,v] of Object.entries(sample.scores)) {
      const x=expected.get([b,sample.i,sample.dir,a].join('/'));
      assert.equal(Number(x.A),sample.seeds.A);
      assert.equal(Number(x.B),sample.seeds.B);
      for(const key of ['N','S','R','M','W','success','restored','changed']) {
        assert.ok(Math.abs(Number(x[key])-v[key])<1e-12,[b,sample.i,sample.dir,a,key]);
      }
      count++;
    }
  }
  assert.equal(count,2000);
});

test('Every single-target counterfactual keeps the receiver and training history intact',()=>{
  let count=0;
  for(const [b,sub] of Object.entries(data.snapshots)) for(const pair of sub) {
    for(const dir of ['AB','BA']) {
      const before=JSON.stringify(pair), state=readoutState(pair,dir,data.blocks[b].result);
      const base=evaluateReadout(state,state.preset);
      for(let i=0;i<8;i++) {
        const custom=[...state.preset]; custom[i]=!custom[i];
        const x=evaluateReadout(state,custom);
        assert.equal(x.R,base.R);
        assert.equal(x.success,base.success);
        assert.equal(x.restored,base.restored+(custom[i]?1:-1));
        assert.ok(Math.abs(x.N-base.N)<=.1250000000001 && Math.abs(x.S-base.S)<=.1250000000001);
        assert.equal(x.W,Math.min(x.S,x.R));
        count++;
      }
      assert.equal(JSON.stringify(pair),before);
    }
  }
  assert.equal(count,3200);
});

test('Selective readout rejects changed decisions, confidence limits, seeds or matrices',()=>{
  for (const mutate of [
    obj=>{obj.blocks['067'].result.recommend=false;},
    obj=>{obj.blocks['067'].targetDiagnostics.groups.absent.restored--;},
    obj=>{obj.blocks['068'].result.vs.N10.W.lo=0;},
    obj=>{obj.snapshots['069'][3].seeds.A++;},
    obj=>{obj.snapshots['067'][0].directions.BA.UL10[0]='A';},
    obj=>{obj.blocks['067'].result.scores.Restore.lowDirections=5;}
  ]) {
    const copy=JSON.parse(JSON.stringify(data));
    mutate(copy);
    assert.throws(()=>inspectRecall(copy));
  }
});
