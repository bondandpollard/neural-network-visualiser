from playwright.sync_api import sync_playwright
from pathlib import Path
import os
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser=p.chromium.launch(**({'executable_path':os.environ['CHROMIUM_PATH']} if os.environ.get('CHROMIUM_PATH') else {}))
    page=browser.new_page(viewport={'width':1440,'height':1100})
    errors=[]; page.on('pageerror',lambda e:errors.append(str(e)))
    html=(root/'index.html').read_text()
    import re
    html=re.sub(r'<link rel="stylesheet" href="([^"]+)">',lambda m:'<style>'+ (root/m[1]).read_text()+'</style>',html)
    scripts=re.findall(r'<script defer src="([^"]+)"></script>',html)
    html=re.sub(r'<script defer src="([^"]+)"></script>',lambda m:'',html)
    page.set_content(html)
    for name in scripts:page.add_script_tag(content=(root/name).read_text())
    page.wait_for_selector('#network-canvas')
    def text(id):return page.locator('#'+id).inner_text()
    def click(id):page.locator('#'+id).click()
    def mode(v):page.select_option('#mode',v)
    def epoch():return int(text('epochs').replace(',',''))
    def run_to(n):
        page.fill('#epoch-limit',str(n));page.select_option('#speed','fast');click('play');page.wait_for_function('(n)=>document.getElementById("epochs").textContent.replaceAll(",", "")==String(n)',arg=n,timeout=60000);assert page.locator('#pause').is_disabled()
    assert text('prediction')=='0.668188';print('PASS default single neuron')
    for guide in ['quick-start','guide-phases','guide-surface','guide-parameters','guide-classification','guide-slope','guide-maths']:
        panel=page.locator('#'+guide);assert not panel.evaluate('(e)=>e.open');panel.locator('summary').click();assert panel.evaluate('(e)=>e.open');panel.locator('summary').click();assert not panel.evaluate('(e)=>e.open')
    assert 'batches of 50' in page.locator('#speed option[value=fast]').inner_text();assert page.locator('a[href="documents/USER_GUIDE.md"]').count()==1;print('PASS contextual guide panels and accepted speed setting')
    assert page.locator('#network-canvas').is_visible()
    page.select_option('#component-select','input1:output');assert '0.800' in text('component-detail')
    original=page.locator('#network-canvas').evaluate('(c)=>c.toDataURL()');click('rotate-right');assert page.locator('#network-canvas').evaluate('(c)=>c.toDataURL()')!=original
    click('camera-reset');assert page.locator('#network-canvas').evaluate('(c)=>c.toDataURL()')==original
    click('zoom-in');assert page.locator('#network-canvas').evaluate('(c)=>c.toDataURL()')!=original;click('camera-reset')
    page.locator('#network-canvas').scroll_into_view_if_needed();box=page.locator('#network-canvas').bounding_box();page.mouse.move(box['x']+box['width']/2,box['y']+box['height']/2);page.mouse.down();page.mouse.move(box['x']+box['width']/2+50,box['y']+box['height']/2+30,steps=5);page.mouse.up();assert page.locator('#network-canvas').evaluate('(c)=>c.toDataURL()')!=original;click('camera-reset')
    page.select_option('#network-view','2d');assert page.locator('#network svg').is_visible() and page.locator('#scene3d').is_hidden()
    page.select_option('#network-view','surface');assert page.locator('#surface3d').is_visible() and page.locator('#scene3d').is_hidden();surface_original=page.locator('#surface-canvas').evaluate('(c)=>c.toDataURL()');click('rotate-right');assert page.locator('#surface-canvas').evaluate('(c)=>c.toDataURL()')!=surface_original;click('camera-reset');assert page.locator('#surface-canvas').evaluate('(c)=>c.toDataURL()')==surface_original;assert 'surface height is the current prediction' in text('camera-help').lower();
    page.select_option('#network-view','3d');assert page.locator('#scene3d').is_visible() and page.locator('#surface3d').is_hidden();print('PASS 3D camera, learning surface and 2D fallback')
    initial=page.input_value('#output-weight1');click('step-phase');assert text('examples')=='0' and page.input_value('#output-weight1')==initial;assert 'Forward pass only' in text('calculation-caption')
    first_frame=page.locator('#network-canvas').evaluate('(c)=>c.toDataURL()');page.wait_for_timeout(180);assert page.locator('#network-canvas').evaluate('(c)=>c.toDataURL()')!=first_frame;print('PASS actual forward animation advances between frames')
    click('step-phase');assert text('examples')=='0' and 'Gradients visible' in text('calculation-caption');assert 'Backward derivative along edge' in text('component-detail')
    click('step-phase');assert text('examples')=='1' and page.input_value('#output-weight1')!=initial;assert 'Actual weight change' in text('component-detail');print('PASS staged calculations and atomic commit')
    click('reset');assert text('examples')=='0' and page.input_value('#output-weight1')==initial
    page.fill('#input1','0.3');page.fill('#target','0.7');assert page.locator('#play').is_disabled();click('apply');assert text('correct')=='N/A';assert '0.3' in text('results');print('PASS editable example and reset')
    page.fill('#rate','0');click('apply');assert page.locator('#error').is_visible();click('discard');assert page.input_value('#rate')=='0.1';print('PASS input validation and discard')
    mode('or');run_to(1000);assert text('correct')=='4 / 4';print('PASS OR 1000 epochs')
    mode('xor');run_to(5000);assert text('correct')!='4 / 4';print('PASS single XOR limitation')
    mode('hidden-xor');click('step-phase');click('step-phase');page.fill('#hidden1-weight1','0.9');click('apply');assert epoch()==0 and text('examples')=='0';assert 'new training history' in text('status');click('defaults');print('PASS editing safely discards pending trace')
    page.select_option('#inspect','3');assert epoch()==0 and text('actual-target')=='0.000000';click('step-example');assert text('examples')=='1';click('step-epoch');assert epoch()==1 and text('examples')=='4';print('PASS inspection and partial epoch completion')
    page.select_option('#speed','slow');click('play');page.wait_for_function('document.querySelector("[data-phase=forward]").classList.contains("active")');click('pause');assert text('examples')=='4';frozen=page.locator('#network-canvas').evaluate('(c)=>c.toDataURL()');page.wait_for_timeout(850);assert text('examples')=='4' and page.locator('#network-canvas').evaluate('(c)=>c.toDataURL()')==frozen;assert 'No parameter update committed' in text('status');click('play');page.wait_for_function('document.getElementById("examples").textContent=="5"');click('pause');page.wait_for_timeout(1200);assert text('examples')=='5';page.select_option('#network-view','surface');surface_before=page.locator('#surface-canvas').evaluate('(c)=>c.toDataURL()');click('step-example');assert page.locator('#surface-canvas').evaluate('(c)=>c.toDataURL()')!=surface_before;page.select_option('#network-view','3d');run_to(5000);assert text('correct')=='4 / 4' and text('epoch-loss')=='0.004065';assert text('examples')=='20,000';assert '0.070415' in text('results') and '0.936063' in text('results') and '0.942592' in text('results') and '0.062388' in text('results');print('PASS pause/resume, learning surface and C++ XOR reference')
    page.wait_for_timeout(800)
    if os.environ.get('NN_SCREENSHOT'):page.screenshot(path=os.environ['NN_SCREENSHOT'],full_page=True)
    page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(100);assert page.evaluate('document.documentElement.scrollWidth <= innerWidth');print('PASS mobile viewport no horizontal overflow')
    # Reduced-motion preference suppresses movement but not calculation results.
    page.emulate_media(reduced_motion='reduce');click('defaults');click('step-phase');page.wait_for_timeout(80)
    static=page.locator('#network-canvas').evaluate('(c)=>c.toDataURL()');page.wait_for_timeout(350)
    assert page.locator('#network-canvas').evaluate('(c)=>c.toDataURL()')==static and text('examples')=='0'
    click('step-phase');click('step-phase');assert text('examples')=='1';print('PASS reduced motion preserves training')
    assert not errors,errors;print('PASS no browser exceptions');browser.close()
