import {describe,it,expect,vi} from 'vitest'
import {connectBark,synthesizeBark,validateBarkWav,isBarkLocalOrigin} from './barkNative'
function wav(){
 const b=new Uint8Array(4844),v=new DataView(b.buffer)
 b.set(new TextEncoder().encode('RIFF'),0);v.setUint32(4,b.length-8,true)
 b.set(new TextEncoder().encode('WAVEfmt '),8);v.setUint32(16,16,true)
 v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,24000,true);v.setUint32(28,48000,true);v.setUint16(32,2,true);v.setUint16(34,16,true)
 b.set(new TextEncoder().encode('data'),36);v.setUint32(40,b.length-44,true);v.setInt16(44,1024,true)
 return b
}
describe('native Bark client',()=>{
 it('allows only plain HTTP loopback origins',()=>{
  for(const origin of ['http://127.0.0.1:5173','http://localhost:4173'])expect(isBarkLocalOrigin(origin)).toBe(true)
  for(const origin of ['https://myrqyry.github.io','http://192.168.1.1:5173','http://localhost.example.org:5173','null','http://127.0.0.1.evil.example:5173'])expect(isBarkLocalOrigin(origin)).toBe(false)
 })
 it('discovers only advertised qualified voices',async()=>{
  const f=vi.fn().mockResolvedValue(Response.json({available:true,voices:['default','en_speaker_1','unknown']}))
  expect(await connectBark(f)).toEqual(['default','en_speaker_1'])
  expect(f.mock.calls[0][0]).toBe('/api/lil-local/bark/status')
 })
 it('never substitutes another voice or backend',async()=>{
  const f=vi.fn()
  await expect(synthesizeBark('hello','en_speaker_0',['default'],42,.7,.5,new AbortController().signal,f)).rejects.toThrow()
  expect(f).not.toHaveBeenCalled()
 })
 it('uses the local path with explicit options and validates WAV',async()=>{
  const f=vi.fn().mockResolvedValue(new Response(wav(),{headers:{'Content-Type':'audio/wav'}}))
  const result=await synthesizeBark('It’s fine.','default',['default'],42,.7,.5,new AbortController().signal,f)
  expect(result.seconds).toBe(.1)
  expect(JSON.parse(f.mock.calls[0][1].body)).toEqual({text:'It’s fine.',voice:'default',seed:42,temperature:.7,fine_temperature:.5})
  expect(f.mock.calls[0][0]).toBe('/api/lil-local/bark/speech')
 })
 it('rejects truncated, silent and wrong-rate WAV',()=>{
  const b=wav();expect(()=>validateBarkWav(b.slice(0,-2))).toThrow()
  const v=new DataView(b.buffer);v.setInt16(44,0,true);expect(()=>validateBarkWav(b)).toThrow()
  v.setInt16(44,1024,true);v.setUint32(24,16000,true);expect(()=>validateBarkWav(b)).toThrow()
 })
})
