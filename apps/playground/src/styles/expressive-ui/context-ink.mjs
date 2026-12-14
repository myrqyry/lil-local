/* Synced from myrqyry/neumorphic-ui web contract. Keep app-specific overrides outside this directory. */
// Independent implementation of WCAG 2 relative luminance and contrast.
// Colorway's design contract motivates separate foregrounds for actual surfaces;
// no Colorway implementation is imported. All inputs are opaque sRGB hex.
function channels(hex) {
  if (typeof hex !== 'string' || !/^#[0-9a-f]{6}$/i.test(hex)) throw new TypeError('Expected opaque #RRGGBB color');
  return [1,3,5].map(i => Number.parseInt(hex.slice(i,i+2),16));
}
function luminance(hex) {
  const linear = channels(hex).map(v=>{const c=v/255;return c<=0.04045?c/12.92:((c+0.055)/1.055)**2.4;});
  return linear[0]*0.2126+linear[1]*0.7152+linear[2]*0.0722;
}
export function contrastRatio(a,b) {
  const x=luminance(a),y=luminance(b);
  return (Math.max(x,y)+0.05)/(Math.min(x,y)+0.05);
}
export function fitInk(seed,surfaces,minimum=4.5) {
  const rgb=channels(seed);
  if (!Array.isArray(surfaces)||surfaces.length===0) throw new TypeError('Expected at least one surface');
  if (!Number.isFinite(minimum)||minimum<1||minimum>21) throw new RangeError('Invalid contrast target');
  const backgrounds=surfaces.map(luminance);
  const passes=hex=>{const l=luminance(hex);return backgrounds.every(b=>(Math.max(l,b)+0.05)/(Math.min(l,b)+0.05)>=minimum);};
  if(passes(seed)) return seed.toLowerCase();
  // Search quantized steps toward both neutral endpoints in increasing order
  // of adjustment. Also finds a feasible interior interval on mixed surfaces.
  for(let step=1;step<=255;step++) {
    const candidates=[0,255].map(end=>rgb.map(v=>Math.round(v+(end-v)*step/255)));
    const valid=candidates.filter(c=>passes('#'+c.map(v=>v.toString(16).padStart(2,'0')).join('')));
    if(valid.length) {
      valid.sort((a,b)=>a.reduce((n,v,i)=>n+(v-rgb[i])**2,0)-b.reduce((n,v,i)=>n+(v-rgb[i])**2,0));
      return '#'+valid[0].map(v=>v.toString(16).padStart(2,'0')).join('');
    }
  }
  throw new RangeError('No shared readable ink along the neutral adjustment paths');
}
export function deriveContextInk({text,muted,accent,link,surfaces:s}, {textMinimum=4.5,glyphMinimum=3}={}) {
  const rows=[s.surface,s.hover,s.selected];
  return {
    text:fitInk(text,[...rows,s.canvas],textMinimum),
    muted:fitInk(muted,rows,textMinimum),
    accent:fitInk(accent,rows,textMinimum),
    link:fitInk(link,[...rows,s.strong],textMinimum),
    icon:fitInk(accent,[s.high],glyphMinimum),
    button:fitInk(text,[s.high,s.strong],textMinimum),
    composer:fitInk(text,[s.composer],textMinimum),
    focus:fitInk(accent,Object.values(s),glyphMinimum),
  };
}
// Read the actual browser-computed colors rather than reimplementing CSS
// OKLab mixing. Canvas converts to quantized sRGB; transparent colors fail.
// Call once per distinct context, not once per list row or animation frame.
export function readContextInk(scope) {
  const doc=scope.ownerDocument,probe=doc.createElement('span');
  probe.style.cssText='position:absolute;visibility:hidden;pointer-events:none';
  const canvas=doc.createElement('canvas');canvas.width=canvas.height=1;
  const ctx=canvas.getContext('2d',{willReadFrequently:true,colorSpace:'srgb'});
  if(!ctx) throw new Error('Cannot resolve sRGB colors');
  scope.append(probe);
  const read=expr=>{
    probe.style.color=expr;
    const computed=doc.defaultView.getComputedStyle(probe).color;
    ctx.clearRect(0,0,1,1);ctx.fillStyle=computed;ctx.fillRect(0,0,1,1);
    const data=ctx.getImageData(0,0,1,1).data;
    if(data[3]!==255) throw new Error('Expected opaque rendered color: '+expr);
    return '#'+Array.from(data.slice(0,3),v=>v.toString(16).padStart(2,'0')).join('');
  };
  try {
    const keys={surface:'surface',hover:'hover',selected:'selected',high:'surface-high',strong:'selected-strong',canvas:'canvas',composer:'composer'};
    return deriveContextInk({text:read('var(--eui-text)'),muted:read('var(--eui-muted)'),accent:read('var(--eui-context-accent, var(--eui-accent))'),link:read('var(--eui-context-link-seed, var(--eui-accent))'),surfaces:Object.fromEntries(Object.entries(keys).map(([k,v])=>[k,read('var(--eui-context-'+v+')')]))},{textMinimum:4.6,glyphMinimum:3.1});
  } finally {probe.remove();}
}
