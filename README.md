# COIN project website and overview video

Live site: https://compositional-concepts.github.io/
Repo: https://github.com/compositional-concepts/compositional-concepts.github.io (GitHub Pages serves the `main` branch)
Old address https://dozenducc.github.io/compositional-concept-inference/ redirects to the live site.

The site is hosted by GitHub. It stays up without this machine or any session running.

## Layout of this folder

- The website itself is on the `main` branch of this repo. Check it out next to this branch as `site2/` to use the scripts below.
- `video/` is the source of the overview video.
  - `video.html` is the whole animation: one HTML file, a pure function of time (`seek(t)`).
  - `clips/`, `img/`, `fonts/`, `logo/`, `*.js` data files are its inputs.
  - `coin_video_v12.mp4` is the final render that is on the site.
- `web/inline_preview.py` builds a single-file preview of the site.

## Rendering the video

Needs `python3` with `playwright` (Chromium installed via `playwright install chromium`), `Pillow`, and `ffmpeg`.

```
cd video
python3 capture.py stills 14.0,33.0          # check frames, written to stills/
python3 capture_fast.py draft.mp4 10         # quick half-resolution draft, about 40 s
python3 capture.py video out.mp4             # full 1080p render, about 8 min
python3 capture_clip.py train ../site2/assets/method.mp4   # the labelled method animation for the site
./cut_site.sh out.mp4                        # copies the render and a poster frame into ../site2/assets
```

Editing: timings are in the `TL` table near the top of `video.html`; each slide is one self-contained block marked by a `/* ==== name */` comment.

## Updating the live site

Edit `site2/`, then copy `index.html` and `assets/` into a clone of the repo and push to `main`. Pages redeploys in about a minute.


The paper PDF on the site is built from the Overleaf project; rebuild it there and replace `site2/assets/paper.pdf` when the paper changes.
