import { buildSharpPly } from '../../packages/sharp-onnx/src/ply.ts';
import {writeFileSync} from 'node:fs';
const count=100000, g={count,totalCount:count,means:new Float32Array(count*3),scales:new Float32Array(count*3),quaternions:new Float32Array(count*4),colors:new Float32Array(count*3),opacities:new Float32Array(count),camera:{width:640,height:480,focalPx:550}};
for(let i=0;i<count;i++){
 const x=i%400,y=Math.floor(i/400), a=.4*Math.sin(i*.013);
 g.means.set([(x-200)*.01,(y-125)*.01,2+.25*Math.sin(x*.04)*Math.cos(y*.03)],i*3);
 g.scales.set([.003+.002*(1+Math.sin(x*.03)),.004+.002*(1+Math.cos(y*.03)),.002+.001*(1+Math.sin(i*.07))],i*3);
 g.quaternions.set([Math.cos(a),0,Math.sin(a),0],i*4);
 g.colors.set([x/399,y/249,.5+.45*Math.sin((x+y)*.02)],i*3);
 g.opacities[i]=.05+.9*(.5+.5*Math.sin(i*.001));
}
writeFileSync(process.argv[2],buildSharpPly(g));
