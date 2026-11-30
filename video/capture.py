"""Render video.html with headless Chromium.
  python3 capture.py stills 1.2,4.0,...   -> stills/t_<time>.png + a contact sheet
  python3 capture.py video out.mp4        -> full 30 fps render
"""
import subprocess, sys, os
from playwright.sync_api import sync_playwright
HERE=os.path.dirname(os.path.abspath(__file__)); FPS=30
mode=sys.argv[1]
with sync_playwright() as p:
    b=p.chromium.launch(args=["--allow-file-access-from-files"]); pg=b.new_page(viewport={"width":1920,"height":1080})
    msgs=[]; pg.on("console", lambda m: msgs.append(m.text)); pg.on("pageerror", lambda e: msgs.append("PAGEERROR "+str(e)))
    pg.goto("file://"+HERE+"/video.html"); pg.evaluate("window.ready"); dur=pg.evaluate("window.DURATION")
    if mode=="stills":
        os.makedirs(HERE+"/stills",exist_ok=True); ts=[float(x) for x in sys.argv[2].split(",")]
        for t in ts:
            pg.evaluate(f"seek({t})"); pg.screenshot(path=f"{HERE}/stills/t_{t:05.1f}.png")
        from PIL import Image
        ims=[Image.open(f"{HERE}/stills/t_{t:05.1f}.png").resize((960,540)) for t in ts]; cols=2; rows=(len(ims)+1)//2
        sheet=Image.new("RGB",(960*cols+10,(540+10)*rows),"#888")
        for i,im in enumerate(ims): sheet.paste(im,((i%cols)*970,(i//cols)*550))
        sheet.save(HERE+"/stills/sheet.png"); print("stills", ts, "duration", dur)
    else:
        out=sys.argv[2]; n=int(round(dur*FPS))
        ff=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","image2pipe","-framerate",str(FPS),"-c:v","png","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-crf","17","-preset","slow","-movflags","+faststart",out],stdin=subprocess.PIPE)
        for i in range(n):
            pg.evaluate(f"seek({i/FPS})"); ff.stdin.write(pg.screenshot(type="png"))
            if i%300==0: print("frame",i,"/",n,flush=True)
        ff.stdin.close(); ff.wait(); print("wrote",out,n,"frames")
    for m in msgs[:8]: print("console:",m)
    b.close()
