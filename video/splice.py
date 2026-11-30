import re,sys
s=open('video.html').read(); new=open(sys.argv[1]).read()
mk=re.compile(r'/\* =+ (.*?) \*/\n')
def split(txt):
    ms=list(mk.finditer(txt)); return [(m.group(1),m.start(),ms[i+1].start() if i+1<len(ms) else len(txt)) for i,m in enumerate(ms)]
drv=s.index('/* ---------------------------------------------------------------- driver */')
head,tail=s[:drv],s[drv:]; old=split(head); key=lambda n:n.split(':')[0].strip()
newd={key(n):new[a:b] for n,a,b in split(new)}
out=head[:old[0][1]]
for n,a,b in old: out+= newd.pop(key(n)) if key(n) in newd else head[a:b]
assert not newd, list(newd)
open('video.html','w').write(out+tail); print('spliced')
