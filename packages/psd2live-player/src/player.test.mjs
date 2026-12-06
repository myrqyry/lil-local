import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { validateModelBytes, modelLocation, normalizeLevel } from './player.mjs'
describe('portable player input boundary', () => {
  it('rejects invalid and empty model headers', () => {
    assert.throws(() => validateModelBytes(new Uint8Array()))
    assert.throws(() => validateModelBytes(new Uint8Array(32)))
  })
  it('limits explicit model URL to the same origin', () => {
    assert.equal(modelLocation('./character.p2lrt', 'http://localhost:8080/player/index.html'), 'http://localhost:8080/player/character.p2lrt')
    assert.throws(() => modelLocation('https://elsewhere.example/a.p2lrt', 'http://localhost:8080/'))
    assert.throws(() => modelLocation('javascript:alert(1)', 'http://localhost:8080/'))
  })
  it('clamps finite animation input', () => {
    assert.equal(normalizeLevel(NaN), 0)
    assert.equal(normalizeLevel(7), 1)
    assert.equal(normalizeLevel(-1), 0)
  })
})

it('maps only available non-LipSync vowel ranges and resets unused shapes', async()=>{
  const {vowelTargets}=await import('./player.mjs')
  const ranges=[{id:'ParamA',min:0,max:2,default:.2},{id:'ParamE',min:0,max:1,default:0},{id:'ParamI',min:0,max:1,default:0},{id:'ParamAngleX',min:-30,max:30,default:0}]
  assert.deepEqual(vowelTargets(ranges,['ParamI'],'aa',.5),[{id:'ParamA',value:1.1},{id:'ParamE',value:0}])
  assert.deepEqual(vowelTargets(ranges,['ParamI'],'neutral',1),[{id:'ParamA',value:.2},{id:'ParamE',value:0}])
})
