"""Render one section of video.html?detail as a looping clip for the website (the area below the title bar).
  python3 capture_clip.py train out.mp4"""
import subprocess, sys, os
from playwright.sync_api import sync_playwright
HERE=os.path.dirname(os.path.abspath(__file__)); FPS=30; sec=sys.argv[1]; out=sys.argv[2]
with sync_playwright() as p:
    b=p.chromium.launch(args=["--allow-file-access-from-files"]); pg=b.new_page(viewport={"width":1920,"height":1080})
    pg.goto("file://"+HERE+"/video.html?detail"); pg.evaluate("window.ready"); a,bb=pg.evaluate(f"window.TL['{sec}']"); t0,t1=a+0.5,bb-0.45; n=int(round((t1-t0)*FPS))
    ff=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","image2pipe","-framerate",str(FPS),"-c:v","png","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-crf","19","-preset","slow","-movflags","+faststart",out],stdin=subprocess.PIPE)
    for i in range(n):
        pg.evaluate(f"seek({t0+i/FPS})"); ff.stdin.write(pg.screenshot(type="png",clip={"x":0,"y":136,"width":1920,"height":900}))
    ff.stdin.close(); ff.wait(); print("wrote",out,n,"frames"); b.close()
