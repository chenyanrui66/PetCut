"""Generate a self-contained Oxford failure report inside the chosen run."""
import argparse
import base64
import csv
import json
from collections import Counter

import numpy as np
from PIL import Image

from petcut.paths import ROOT, project_input

HTML = """<!doctype html><meta charset=utf-8><title>PetCut | Oxford</title>
<style>body{font:16px system-ui;background:#f3f5f7;color:#162738;margin:3%}header{position:sticky;top:0;background:#f3f5f7;padding:10px 0;z-index:1}button{padding:8px;margin:3px;cursor:pointer}article{background:white;border-radius:12px;padding:16px;margin-bottom:16px}section{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;text-align:center}canvas,img{width:100%;height:23vw;object-fit:contain;background:#172432}p{line-height:1.6}</style>
<h2>PetCut / Oxford · IoU &lt; 0.50</h2><header id="bar">黄点为自动提示点　绿色为正确前景　红色为漏抠　蓝色为多抠　灰色为忽略区<br></header><main></main>
<script>
const data=DATA,main=document.querySelector('main');
function show(list){main.replaceChildren();for(const r of list){
let el=document.createElement('article'), img=r.img,gt=r.gt;
el.innerHTML='<b>'+r.name+'</b> · '+r.kind+'<p>IoU '+r.iou.toFixed(3)+'　Precision '+(r.point?r.precision.toFixed(3):'—')+'　Recall '+r.recall.toFixed(3)+'　Point '+r.hit+'</p><section><div>Image + point<canvas></canvas></div><div>Ground truth<canvas></canvas></div><div>Prediction'+(r.mask?'<img src="'+r.mask+'">':'<p>No candidate</p>')+'</div><div>Error map<canvas></canvas></div></section>';
main.append(el);
Promise.all([img,gt,r.mask].map(s=>{if(!s)return null;let a=new Image();a.src=s;return a.decode().then(()=>a)})).then(([a,g,m])=>{
let w=a.width,h=a.height,[c,b,e]=Array.from(el.querySelectorAll('canvas'),v=>{v.width=w;v.height=h;return v.getContext('2d')});
c.drawImage(a,0,0);if(r.point){c.beginPath();c.arc(...r.point,w*.015,0,7);c.fillStyle='yellow';c.fill();c.lineWidth=2;c.stroke()}
b.drawImage(g,0,0);if(m)e.drawImage(m,0,0);
let t=b.getImageData(0,0,w,h),p=e.getImageData(0,0,w,h);
for(let i=0;i<t.data.length;i+=4){let x=t.data[i],y=p.data[i]>0;
t.data.set(x===1?[255,255,255]:x===3?[120,120,120]:[0,0,0],i);
p.data.set([...(x===3?[120,120,120]:x===1?(y?[34,166,112]:[235,66,64]):y?[50,140,255]:[20,30,40]),255],i)}
b.putImageData(t,0,0);e.putImageData(p,0,0)
}).catch(()=>el.append('Image loading failed'))}}
for(let k of ['All',...new Set(data.map(r=>r.kind))]){let l=data.filter(r=>k==='All'||r.kind===k),b=document.createElement('button');b.textContent=k+' ('+l.length+')';b.onclick=()=>show(l);document.querySelector('header').append(b)}show(data)
</script>"""


def uri(path):
    mime = "jpeg" if path.suffix == ".jpg" else "png"
    return f"data:image/{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def review(base, ox):
    rows=[]
    with (base/'results.csv').open() as f:
        for r in csv.DictReader(f):
            score=float(r['iou'])
            if score>=.5: continue
            name=r['name']
            t=np.asarray(Image.open(ox/f'annotations/trimaps/{name}.png'))
            m=np.asarray(Image.open(base/r['mask']))>0 if r['mask'] else np.zeros_like(t,bool)
            tp=int((m&(t==1)).sum())
            fp=int((m&(t==2)).sum())
            fn=int((~m&(t==1)).sum())
            assert abs(tp/(tp+fp+fn)-score)<1e-7
            point=json.loads(r['point'] or 'null')
            hit=['none','foreground','background','boundary'][int(t[point[1],point[0]]) if point else 0]
            kind='No candidate' if not point else 'Missed pixels dominate' if fn>fp else 'Extra pixels dominate'
            rows.append(dict(name=name,iou=score,point=point,hit=hit,kind=kind,precision=tp/max(tp+fp,1),recall=tp/(tp+fn),mask=r['mask'],fp=fp,fn=fn))
    rows.sort(key=lambda r:r['iou'])
    print(Counter((r['kind'],r['hit']) for r in rows))
    for k in set(r['kind'] for r in rows):
        print([(r['name'],round(r['iou'],3),round(r['precision'],3),round(r['recall'],3)) for r in rows if r['kind']==k][:3])
    with (base/'failures.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0] if rows else ['name','iou','point','hit','kind','precision','recall','mask','fp','fn']);w.writeheader();w.writerows(rows)
    for r in rows:
        r['img']=uri(ox/'images'/(r['name']+'.jpg'))
        r['gt']=uri(ox/'annotations/trimaps'/(r['name']+'.png'))
        if r['mask']:r['mask']=uri(base/r['mask'])
    (base/'failures.html').write_text(HTML.replace('DATA',json.dumps(rows)),encoding='utf8')
    print([(r['name'],r['precision'],r['recall']) for r in rows if r['hit']=='foreground' and r['precision']>.99][:4])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=project_input, default=ROOT / "runs/oxford_base")
    parser.add_argument("--ox", type=project_input, default=ROOT / "data/Oxford")
    args = parser.parse_args()
    review(args.run, args.ox)
