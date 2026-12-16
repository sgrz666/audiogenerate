from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as p:
 browser=p.chromium.launch(channel='chrome',headless=True)
 for f in ['index.html','HSK4-Ming.html']:
  page=browser.new_page()
  errors=[]
  page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto(Path(f).resolve().as_uri())
  assert page.locator('article').count()==14 and page.locator('.track').count()==74
  page.locator('nav button').nth(1).click()
  assert page.locator('article').count()==3
  page.locator('#jump').click()
  for k in ['issue_13','sft_u134','v3_decl','v4_u134','idx_u134','idx_decl']:
   page.locator('#'+k).click()
   page.wait_for_function("player.currentTime>0 && !player.paused")
   print(f,k,page.evaluate('player.duration'))
  page.locator('#u134 .seek').click()
  page.wait_for_function("player.currentTime>1083 && player.currentTime<1086 && !player.paused")
  page.locator('#u016 .wave').first.click()
  page.wait_for_function("player.currentTime>1 && player.currentTime<2.5 && !player.paused")
  page.locator('#u016 button').last.click()
  page.evaluate("player.currentTime=player.duration-.1")
  page.wait_for_function("document.querySelector('#sft_u016').classList.contains('on')")
  page.evaluate('player.pause()')
  page.locator('#q').fill('宾馆')
  assert page.locator('article').count()==1
  page.set_viewport_size({'width':375,'height':760})
  assert page.evaluate('document.documentElement.scrollWidth<=375')
  if f.startswith('HSK'):
   page.get_by_text('架构分析 ↗').click()
   assert page.frame_locator('iframe').locator('h1').count()==1
  assert not errors,errors
  page.close()
 browser.close()
