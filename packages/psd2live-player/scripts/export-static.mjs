import { cp, mkdir, readFile, writeFile, readdir } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import { resolve, join } from 'node:path'
const root=fileURLToPath(new URL('../',import.meta.url))
const dest=resolve(process.argv[2]||'dist')
await mkdir(dest,{recursive:true})
for(const name of ['player.html','page.mjs','player.mjs','assets'])await cp(join(root,'src',name),join(dest,name),{recursive:true})
await cp(join(root,'LICENSE'),join(dest,'LICENSE'))
const files={}
async function walk(dir=''){
  for(const entry of await readdir(join(dest,dir),{withFileTypes:true})){
    const path=join(dir,entry.name)
    if(entry.isDirectory())await walk(path)
    else if(path!=='manifest.json')files[path]=createHash('sha256').update(await readFile(join(dest,path))).digest('hex')
  }
}
await walk()
await writeFile(join(dest,'manifest.json'),JSON.stringify({package:'@lil-local/psd2live-player',version:'0.1.0',upstream:'f4aa42b50410b4cbfdc87729c111cf15c03b5a82',files},null,2)+'\n')
