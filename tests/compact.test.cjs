const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {demoCounters,inspectCompact}=require('../src/core/compact.js');
const source=fs.readFileSync(path.join(__dirname,'../data/deployment_data.js'),'utf8').trim();
const data=JSON.parse(source.slice(source.indexOf('=')+1,-1));

test('Local packed example agrees with uncompressed choices after all short histories',()=>{
  for(let row=0;row<8;row++){
    for(let i=0;i<1024;i++){
      const events=Array.from({length:10},(_,j)=>(i>>j)&1);
      const v=demoCounters(events,row,7-row);
      const order=Array.from({length:8},(_,j)=>(j+row)%8);
      const reference=order.find(j=>v.full[j]===Math.max(...v.full));
      assert.equal(v.action,reference);
      assert.equal(v.original,7-row);
    }
    assert.equal(demoCounters(Array(350).fill(1),row).credit,700);
    assert.equal(demoCounters(Array(350).fill(0),row).action,(row+350)%8);
  }
  for(const events of [[undefined],[1,-1],Array(351).fill(0)]){
    assert.throws(()=>demoCounters(events));
  }
});

test('Every compact observation agrees with the directional CSV',()=>{
  const r=inspectCompact(data);
  assert.equal(r.result.n,240);
  assert.equal(r.rows.length,1440);
  const rows=fs.readFileSync(path.join(__dirname,'../reports/v080_compact.csv'),'utf8').trim().split(/\r?\n/);
  const keys=rows.shift().split(',');
  assert.equal(rows.length,1440);
  rows.forEach((row,i)=>{
    const fields=row.split(',');
    const obj=data.compactRows[i];
    assert.deepEqual(Object.keys(obj).sort(),keys.slice().sort());
    keys.forEach((name,j)=>assert.equal(typeof obj[name]==='number'?Number(fields[j]):fields[j],obj[name]));
  });
});

test('Bad source cohorts, aggregate claims, clocks and altered schedules are rejected',()=>{
  for(const change of [
    x=>{x.blocks['072'].result.packedBytes.Short=3;},
    x=>{x.blocks['072'].screen.results[9].eligible=true;},
    x=>{x.blocks['072'].result.cohorts.clean.comparisons.primary.paired.N.lo+=.1;},
    x=>{x.blocks['072'].result.recommend=!x.blocks['072'].result.recommend;},
    x=>{x.compactRows[722].hits1600+=1;},
    x=>{x.blocks['072'].result.cohorts.noisy.comparisons.duration.paired.success.wins++;},
    x=>{x.blocks['072'].result.cohorts.noisy.comparisons.freeze.paired.success.losses++;},
    x=>{x.compactRows[722].hits1600++;x.compactRows[725].hits1600--;},
    x=>{x.compactRows[722].R+=.001;x.compactRows[725].R-=.001;},
    x=>{x.compactRows[1].W=-.1;},
    x=>{x.compactRows[119].probes=800;},
    x=>{x.compactRows[723].A=x.compactRows[6].A;},
    x=>{x.compactRows.pop();}
  ]){
    const clone=structuredClone(data);
    change(clone);
    assert.throws(()=>inspectCompact(clone));
  }
});
