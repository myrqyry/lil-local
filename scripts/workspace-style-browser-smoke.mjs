#!/usr/bin/env node
// Real catalog/workbench styling and interaction checks; never loads a model.
import assert from 'node:assert/strict'
import {chromium} from 'playwright'
import {mkdir} from 'node:fs/promises'
import {join} from 'node:path'
const origin=process.env.LIL_LOCAL_STYLE_URL ?? 'http://127.0.0.1:5194/'
const screenshotDir=process.env.LIL_LOCAL_STYLE_SCREENSHOTS
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',headless:true,args:['--no-sandbox']})
try {
 const page=await browser.newPage({viewport:{width:1440,height:900},reducedMotion:'reduce'})
 const errors=[], external=[]
 page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url())&&!r.url().startsWith(new URL(origin).origin))external.push(r.url())})
 await page.goto(origin);await page.locator('.compact-model__name').first().waitFor()
 assert.equal(await page.locator('.integrated-lab').getAttribute('data-eui-workspace'),'quiet')
 const style=(loc,prop)=>loc.evaluate((e,p)=>getComputedStyle(e)[p],prop)
 const modelCount=await page.locator('.compact-model').count();assert.ok(modelCount>100)
 const shell=page.locator('.integrated-lab'), density=page.getByRole('combobox',{name:'Workspace density'}), textSize=page.getByRole('combobox',{name:'Workspace text size'});
 assert.equal(await shell.getAttribute('data-eui-ink-status'),'ready');
 const first=page.locator('.compact-model').first();
 const geometry=()=>first.evaluate(e=>({height:e.getBoundingClientRect().height,font:parseFloat(getComputedStyle(e.querySelector('.compact-model__name')).fontSize),icon:e.querySelector('.compact-model__icon').getBoundingClientRect().width}));
 await density.selectOption('compact');const compact=await geometry();await density.selectOption('comfortable');const comfortable=await geometry();
 assert.ok(comfortable.height>compact.height);assert.equal(comfortable.font,compact.font);assert.ok(comfortable.icon>compact.icon);
 await textSize.selectOption('1.2');const large=await geometry();assert.ok(large.font>comfortable.font);assert.ok(large.height>comfortable.height);
 await page.reload();await first.waitFor();assert.equal(await density.inputValue(),'comfortable');assert.equal(await textSize.inputValue(),'1.2');
 await density.selectOption('normal');await textSize.selectOption('1');
 const measureContrast=()=>page.evaluate(()=>{
   const c=document.createElement('canvas');c.width=c.height=1;const ctx=c.getContext('2d');
   const luminance=color=>{ctx.clearRect(0,0,1,1);ctx.fillStyle=color;ctx.fillRect(0,0,1,1);const rgb=Array.from(ctx.getImageData(0,0,1,1).data).slice(0,3).map(v=>{v/=255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4});return rgb[0]*.2126+rgb[1]*.7152+rgb[2]*.0722};
   const ratio=(fg,bg)=>{const a=luminance(fg),b=luminance(bg);return (Math.max(a,b)+.05)/(Math.min(a,b)+.05)};
   return [...document.querySelectorAll('.compact-model')].flatMap(row=>{
     const bg=getComputedStyle(row).backgroundColor;
     return [...row.querySelectorAll('.compact-model__name:not(:disabled),.compact-model__name:not(:disabled) .compact-model__tags,.compact-model__meta,.asset-link,.compact-action:not(:disabled),.compact-model__icon')].map(e=>({selector:e.className,minimum:e.matches('.compact-model__icon')?3:4.5,ratio:ratio(getComputedStyle(e).color,e.matches('.compact-action,.compact-model__icon')?getComputedStyle(e).backgroundColor:bg)}));
   });
 });
 const assertContrast=async()=>{const ratios=await measureContrast();const failed=ratios.filter(r=>r.ratio<r.minimum);assert.deepEqual(failed,[]);return ratios.length};
 const pairCount=await assertContrast();

 const speech=page.locator('.model-card--audio').first(), vision=page.locator('.model-card--vision').first()
 assert.notEqual(await style(speech,'backgroundColor'),await style(vision,'backgroundColor'))
 if(screenshotDir){await mkdir(screenshotDir,{recursive:true});await page.screenshot({path:join(screenshotDir,'after-library.png')})}
 await page.getByRole('searchbox',{name:'Search models'}).fill('Gemma 4 E2B')
 const row=page.locator('.compact-model').first(), favorite=row.locator('.compact-favorite'), name=row.locator('.compact-model__name')
 await page.mouse.move(1300,700);assert.equal(await style(row.locator('.eui-context-actions'),'opacity'),'0')
 const bounds=await name.boundingBox();await row.hover();assert.equal(await style(row.locator('.eui-context-actions'),'opacity'),'1');assert.deepEqual(await name.boundingBox(),bounds);await assertContrast()
 await page.mouse.move(1300,700);await favorite.focus();assert.equal(await style(row.locator('.eui-context-actions'),'opacity'),'1');await favorite.press('Space');
 await page.getByRole('button',{name:'Favorites',exact:true}).click();assert.equal(await page.locator('.compact-model').count(),1)
 await page.getByRole('button',{name:'All models',exact:true}).click();await page.locator('.compact-model__name').first().click()
 await page.getByRole('textbox',{name:'Gemma prompt'}).waitFor();await assertContrast()
 const composer=page.locator('.eui-workspace-composer'), idle=await style(composer,'borderRadius');await page.getByRole('textbox',{name:'Gemma prompt'}).focus();assert.notEqual(await style(composer,'borderRadius'),idle)
 await page.getByRole('textbox',{name:'Gemma prompt'}).fill('Style verification — no inference')
 assert.ok(await page.getByRole('button',{name:'Generate with Gemma locally'}).isDisabled())
 assert.equal(await page.locator('.integrated-tool').getAttribute('data-eui-context'),'')
 if(screenshotDir) await page.screenshot({path:join(screenshotDir,'after-workspace.png')})
 await page.getByRole('button',{name:/Storage ·/}).click();await page.getByRole('region',{name:'Local storage'}).waitFor();await page.getByRole('button',{name:'Close',exact:true}).click()
 const mobile=await browser.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true,reducedMotion:'reduce'})
 mobile.on('pageerror',e=>errors.push(e.message));mobile.on('request',r=>{if(/^https?:/.test(r.url())&&!r.url().startsWith(new URL(origin).origin))external.push(r.url())})
 await mobile.goto(origin);await mobile.locator('.compact-model').first().waitFor();assert.ok(await mobile.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 assert.equal(await style(mobile.locator('.eui-context-actions').first(),'opacity'),'1');await mobile.getByRole('combobox',{name:'Workspace density'}).selectOption('compact');assert.ok((await mobile.locator('.compact-action').first().boundingBox()).height>=44);await mobile.getByRole('combobox',{name:'Workspace text size'}).selectOption('1.2');assert.ok(await mobile.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 await mobile.getByRole('searchbox',{name:'Search models'}).fill('Gemma 4 E2B');await mobile.locator('.compact-model__name').first().tap();await mobile.getByRole('textbox',{name:'Gemma prompt'}).waitFor();assert.ok(await mobile.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 await mobile.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));assert.ok(await mobile.locator('.integrated-header').evaluate(e=>Math.abs(e.getBoundingClientRect().top)<1));if(screenshotDir) await mobile.screenshot({path:join(screenshotDir,'after-mobile.png')})
 assert.deepEqual(errors,[]);assert.deepEqual(external,[]);console.log('PASS: '+modelCount+' real catalog entries, '+pairCount+' rendered foreground/background pairs; density, text scale, keyboard/hover/favorite/filter, model selection, composer focus, storage, touch, no external requests or page errors')
}finally{await browser.close()}
