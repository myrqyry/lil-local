import {afterEach,describe,it,expect,vi} from 'vitest'
import {listOpfsEntries,removeOpfsEntry} from './cache'
import {listHuggingFaceEntries,removeHuggingFaceEntry} from './verified'

afterEach(()=>vi.unstubAllGlobals())
describe('read-only inventory and scoped removal',()=>{
 it('lists encoded OPFS files using size metadata only, ignoring directories and preserving malformed names',async()=>{
  const arrayBuffer=vi.fn()
  const name=encodeURIComponent('model/asset/path/revision')
  const files=new Map([[name,{kind:'file',getFile:async()=>({size:31,arrayBuffer})}],['%broken',{kind:'file',getFile:async()=>({size:4,arrayBuffer})}],['subdir',{kind:'directory'}]])
  const removeEntry=vi.fn(async(n:string)=>{files.delete(n)})
  const getDirectoryHandle=vi.fn(async()=>({entries:()=>files.entries(),getFileHandle:async(n:string)=>files.get(n),removeEntry}))
  vi.stubGlobal('navigator',{storage:{getDirectory:async()=>({getDirectoryHandle})}})
  expect(await listOpfsEntries()).toEqual([
   {key:'%broken',bytes:4,fileName:'%broken'},
   {key:'model/asset/path/revision',bytes:31,fileName:name},
  ])
  expect(arrayBuffer).not.toHaveBeenCalled()
  expect(getDirectoryHandle).toHaveBeenCalledWith('litert-playground')
  await removeOpfsEntry(name)
  expect(removeEntry).toHaveBeenCalledWith(name)
  expect(files.has('%broken')).toBe(true)
  expect(files.has('subdir')).toBe(true)
  await expect(removeOpfsEntry('../outside')).rejects.toThrow()
 })
 it('does not create a missing OPFS directory',async()=>{
  const getDirectoryHandle=vi.fn(async()=>{throw new DOMException('missing','NotFoundError')})
  vi.stubGlobal('navigator',{storage:{getDirectory:async()=>({getDirectoryHandle})}})
  expect(await listOpfsEntries()).toEqual([])
  expect(getDirectoryHandle).toHaveBeenCalledWith('litert-playground')
 })
 it('reports unknown sizes without consuming cache bodies and preserves unrelated requests',async()=>{
  const a='https://huggingface.co/owner/model/resolve/main/model.onnx'
  const b='https://huggingface.co/owner/model/resolve/other/tokenizer.json'
  const c='https://example.com/other'
  const entries=new Map([[a,new Response('abc',{headers:{'content-length':'3'}})],[b,new Response('x')],[c,new Response('z',{headers:{'content-length':'1'}})]])
  const match=vi.fn(async(r:Request)=>entries.get(r.url))
  const del=vi.fn(async(r:Request)=>entries.delete(r.url))
  const open=vi.fn(async()=>({keys:async()=>[...entries.keys()].map(k=>new Request(k)),match,delete:del}))
  vi.stubGlobal('caches',{has:async()=>true,open})
  const result=await listHuggingFaceEntries()
  expect(result).toEqual([
   {url:a,repo:'owner/model',revision:'main',path:'model.onnx',bytes:3},
   {url:b,repo:'owner/model',revision:'other',path:'tokenizer.json',bytes:null},
   {url:c,repo:null,revision:null,path:c,bytes:1},
  ])
  expect([...entries.values()].every(r=>!r.bodyUsed)).toBe(true)
  await removeHuggingFaceEntry(a)
  expect(entries.has(a)).toBe(false)
  expect(entries.has(b)).toBe(true)
  expect(entries.has(c)).toBe(true)
  await expect(removeHuggingFaceEntry(c)).rejects.toThrow()
 })
 it('does not open a missing cache',async()=>{
  const open=vi.fn()
  vi.stubGlobal('caches',{has:async()=>false,open})
  expect(await listHuggingFaceEntries()).toEqual([])
  expect(open).not.toHaveBeenCalled()
 })
})
