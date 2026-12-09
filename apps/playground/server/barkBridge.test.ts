import {describe,it,expect} from 'vitest'
import {barkBridgeRoute} from './barkBridge'
describe('Bark native bridge admission',()=>{
 const base={host:'127.0.0.1:5173',remote:'127.0.0.1',url:'/api/lil-local/bark/speech',method:'POST',origin:'http://127.0.0.1:5173',contentType:'application/json',site:'same-origin'}
 it('only maps the two fixed local paths',()=>{
  expect(barkBridgeRoute(base)).toBe('/api/bark-tts')
  expect(barkBridgeRoute({...base,url:'/api/lil-local/bark/status',method:'GET',origin:undefined})).toBe('/api/bark-tts/status')
  expect(barkBridgeRoute({...base,url:'/api/lil-local/bark/speech?target=http://example.org'})).toBeNull()
  expect(barkBridgeRoute({...base,url:'/api/lil-local/bark/other'})).toBeNull()
 })
 it('rejects cross-origin requests, foreign hosts, nonlocal peers and unsafe methods',()=>{
  for(const change of [{origin:'https://example.org'},{origin:undefined},{host:'example.org'},{remote:'192.168.1.1'},{site:'cross-site'},{method:'PUT'},{contentType:'text/plain'}])
   expect(barkBridgeRoute({...base,...change})).toBeNull()
 })
})
