"""Real browser, local HTTP only. Pass the exported player directory and private rig."""
import io, sys, threading
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
from playwright.sync_api import sync_playwright
from PIL import Image, ImageChops

root, model = map(lambda p: Path(p).resolve(), sys.argv[1:3])
server = ThreadingHTTPServer(('127.0.0.1', 0), partial(SimpleHTTPRequestHandler, directory=str(root)))
thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
origin = f'http://127.0.0.1:{server.server_port}'
try:
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport={'width':640,'height':800},device_scale_factor=1)
        errors=[]; external=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:external.append(r.url) if not r.url.startswith(origin+'/') and not r.url.startswith('blob:') else None)
        page.goto(origin+'/player.html')
        page.locator('#model').set_input_files(str(model))
        page.wait_for_function("document.querySelector('#stage').dataset.status?.startsWith('Ready')",timeout=15000)
        stage=page.locator('#stage')
        def image():
            return Image.open(io.BytesIO(stage.screenshot(omit_background=True))).convert('RGBA')
        def diff(a,b):
            return sum(any(abs(x-y)>12 for x,y in zip(a1,b1)) for a1,b1 in zip(a.getdata(),b.getdata()))
        neutral=image(); visible=sum(px[3]>80 for px in neutral.getdata())
        assert visible>3000,visible
        assert neutral.getpixel((0,0))[3]==0,neutral.getpixel((0,0))
        page.locator('#motion').select_option(label='Nod')
        page.wait_for_timeout(450); nod=image(); motion_delta=diff(neutral,nod)
        assert motion_delta>100,motion_delta
        page.locator('#motion').select_option('')
        page.locator('#expression').select_option(label='Smile')
        page.wait_for_timeout(1100); smile=image(); expression_delta=diff(neutral,smile)
        assert expression_delta>20,expression_delta
        page.locator('#expression').select_option('')
        page.wait_for_timeout(1000)
        before=image()
        page.locator('#mouth').fill('1')
        page.wait_for_timeout(300); mouth_delta=diff(before,image())
        assert mouth_delta>20,mouth_delta
        page.locator('#close').click()
        assert page.locator('#stage canvas').count()==0
        page.locator('#model').set_input_files({'name':'broken.p2lrt','mimeType':'application/octet-stream','buffer':b'bad'})
        page.wait_for_function("document.querySelector('#stage').dataset.status?.includes('valid local')")
        assert page.locator('#stage canvas').count()==0
        page.locator('#model').set_input_files(str(model))
        page.wait_for_function("document.querySelector('#stage').dataset.status?.startsWith('Ready')")
        page.locator('#close').click()
        assert page.locator('#stage canvas').count()==0
        assert not errors,errors
        assert not external,external
        print(f'P2L_BROWSER {model.name} visible={visible} motion={motion_delta} expression={expression_delta} mouth={mouth_delta} unload_reload=1 external_requests=0')
        browser.close()
finally:
    server.shutdown();server.server_close()
