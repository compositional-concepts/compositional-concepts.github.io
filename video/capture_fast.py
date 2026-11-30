"""Quick draft render: half resolution, low frame rate.  python3 capture_fast.py out.mp4 [fps]"""
import subprocess, sys, os, time
from playwright.sync_api import sync_playwright
HERE=os.path.dirname(os.path.abspath(__file__)); out=sys.argv[1]; FPS=int(sys.argv[2]) if len(sys.argv)>2 else 10
with sync_playwright() as p:
    b=p.chromium.launch(args=["--allow-file-access-from-files"]); pg=b.new_page(viewport={"width":1920,"height":1080},device_scale_factor=0.5)
    pg.goto("file://"+HERE+"/video.html"); pg.evaluate("window.ready"); dur=pg.evaluate("window.DURATION"); n=int(round(dur*FPS)); t0=time.time()
    ff=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","image2pipe","-framerate",str(FPS),"-c:v","mjpeg","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-crf","23","-preset","veryfast","-r","30","-movflags","+faststart",out],stdin=subprocess.PIPE)
    for i in range(n):
        pg.evaluate(f"seek({i/FPS})"); ff.stdin.write(pg.screenshot(type="jpeg",quality=88))
    ff.stdin.close(); ff.wait(); print("wrote",out,n,"frames in",round(time.time()-t0),"s"); b.close()
