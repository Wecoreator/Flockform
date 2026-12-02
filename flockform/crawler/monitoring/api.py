import hmac
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, Response

from .. import db
from .progress import snapshot


def authorize(authorization: str | None = Header(default=None)):
    token = os.getenv("MANAGEMENT_TOKEN")
    if not token or not hmac.compare_digest(authorization or "","Bearer "+token):
        raise HTTPException(401,"Management token required")


app = FastAPI(title="flockform-crawl progress",dependencies=[Depends(authorize)])


@app.get("/health")
def health():
    db.check();return {"status":"ok"}


@app.get("/api/status")
def status(area: str | None=None):
    return snapshot(area)


@app.get("/api/areas/{area_id}/coverage")
def coverage(area_id: str,offset:int=0,limit:int=5000):
    if offset<0 or not 1<=limit<=10000:
        raise HTTPException(400,"Invalid pagination")
    with db.connect() as conn:
        rows = conn.execute('''SELECT s.id,s.region,s.image_id,s.ordinal,s.details,ST_AsGeoJSON(s.geometry::geometry)::jsonb AS geometry,
            CASE WHEN t.result->>'additive'='prior-result-incompatible' THEN 'prior-result-incompatible'
            WHEN t.result->>'additive' IN ('previously-processed','reused-identical-source') THEN 'previously-processed'
            ELSE COALESCE(t.status,s.state) END AS state FROM crawler.samples s LEFT JOIN crawler.tasks t
            ON t.area_id=s.area_id AND t.kind='process' AND t.external_key=s.image_id WHERE s.area_id=%s ORDER BY s.ordinal LIMIT %s OFFSET %s''',(area_id,limit,offset)).fetchall()
    return {"type":"FeatureCollection","features":[{"type":"Feature","geometry":r["geometry"],"properties":{k:v for k,v in r.items() if k!="geometry"}} for r in rows],"limit":limit,"offset":offset,"next_offset":offset+limit if len(rows)==limit else None}


@app.get("/api/areas/{area_id}/regions")
def regions(area_id: str):
    with db.connect() as conn:
        return conn.execute("SELECT region,kind,status,count(*) AS count FROM crawler.tasks WHERE area_id=%s GROUP BY region,kind,status ORDER BY region,kind,status",(area_id,)).fetchall()


@app.get("/api/areas/{area_id}/crops")
def crops(area_id: str,offset:int=0,limit:int=50):
    if offset<0 or not 1<=limit<=200:
        raise HTTPException(400,"Invalid pagination")
    with db.connect() as conn:
        return conn.execute('''SELECT c.id,c.tag_index,c.mask_accepted,c.identity_state,c.duplicate_of,c.geometry,t.external_key AS image_id
            FROM crawler.crops c JOIN crawler.tasks t ON t.id=c.task_id WHERE t.area_id=%s ORDER BY t.ordinal,c.tag_index LIMIT %s OFFSET %s''',(area_id,limit,offset)).fetchall()


@app.get("/api/crops/{crop_id}.jpg")
def crop(crop_id: str):
    with db.connect() as conn:
        row = conn.execute("SELECT crop_jpeg FROM crawler.crops WHERE id=%s",(crop_id,)).fetchone()
    if not row:
        raise HTTPException(404)
    return Response(bytes(row["crop_jpeg"]),media_type="image/jpeg",headers={"Cache-Control":"private,max-age=3600"})


@app.get("/api/areas/{area_id}/duplicate-pairs")
def duplicate_pairs(area_id:str,offset:int=0,limit:int=50):
    if offset<0 or not 1<=limit<=200:
        raise HTTPException(400,"Invalid pagination")
    with db.connect() as conn:
        return conn.execute('''SELECT p.* FROM crawler.duplicate_pairs p JOIN crawler.crops c ON c.id=p.candidate_id
            JOIN crawler.tasks t ON t.id=c.task_id WHERE t.area_id=%s ORDER BY p.candidate_id,p.reference_id LIMIT %s OFFSET %s''',(area_id,limit,offset)).fetchall()


# Keep the page itself public so a browser can load it; the page asks for a token
# held in memory only. No token enters URLs, logs, localStorage or the DB.
public = FastAPI()
public.mount("/private",app)


@public.get("/",response_class=HTMLResponse)
def index():
    return '''<!doctype html><meta charset="utf-8"><title>flockform-crawl progress</title>
<style>body{font:16px system-ui;background:#16191d;color:#eee;padding:24px}pre{white-space:pre-wrap}input,button{padding:8px}img{max-width:240px;max-height:180px;margin:8px}</style>
<h1>Mapillary → full Flockform ingestion</h1><input type="password" id="token" placeholder="Management token"><button id="start">Connect</button><p id="message"></p><pre id="status"></pre><p>Partial preview: first 2,000 camera samples, NOT full-area/wall coverage. Green=done/reused; yellow=pending; red=rejected/dead; blue=nearby same-sequence view suppressed; orange=prior result needs review; grey=eligibility/classification gaps. Full paginated GeoJSON includes selection evidence and prior-result references.</p><svg id="map" viewBox="0 0 1000 550" style="width:100%;max-height:550px;background:#222"></svg><div id="crops"></div>
<script>
async function drawMap(area,headers){const r=await fetch('/private/api/areas/'+area+'/coverage?limit=2000',{headers});if(!r.ok)return;const data=await r.json();const f=data.features;if(!f.length)return;const xs=f.map(v=>v.geometry.coordinates[0]),ys=f.map(v=>v.geometry.coordinates[1]);const xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys);const map=document.getElementById('map');map.replaceChildren();for(const v of f){const c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('cx',20+960*(v.geometry.coordinates[0]-xmin)/Math.max(1e-6,xmax-xmin));c.setAttribute('cy',20+510*(ymax-v.geometry.coordinates[1])/Math.max(1e-6,ymax-ymin));c.setAttribute('r',3);c.setAttribute('fill',({done:'#4d8','previously-processed':'#4d8','same-sequence-nearby-view':'#79a','prior-result-incompatible':'#fa0',rejected:'#f77',dead:'#f33',leased:'#58f',retry:'#fa0',ready:'#fc4',pending:'#fc4'})[v.properties.state]||'#888');const t=document.createElementNS('http://www.w3.org/2000/svg','title');t.textContent=v.properties.state+' '+(v.properties.image_id||'');c.appendChild(t);map.appendChild(c)}}
let token='',timer,urls=[];async function refresh(){try{const h={Authorization:'Bearer '+token};const r=await fetch('/private/api/status',{headers:h});if(!r.ok)throw Error('Authentication or database unavailable');const data=await r.json();document.getElementById('status').textContent=JSON.stringify(data,null,2);document.getElementById('message').textContent='Updated '+new Date().toLocaleTimeString();if(data.areas.length){const a=data.areas[0].id;await drawMap(a,h);const list=await(await fetch('/private/api/areas/'+a+'/crops?limit=24',{headers:h})).json();for(const u of urls)URL.revokeObjectURL(u);urls=[];const box=document.getElementById('crops');box.replaceChildren();for(const c of list){const image=await fetch('/private/api/crops/'+c.id+'.jpg',{headers:h});if(!image.ok)continue;const u=URL.createObjectURL(await image.blob());urls.push(u);const im=document.createElement('img');im.src=u;im.title=c.image_id+' — '+c.identity_state+' — mask accepted: '+c.mask_accepted;box.appendChild(im)}}}catch(e){document.getElementById('message').textContent=e.message}}document.getElementById('start').onclick=()=>{token=document.getElementById('token').value;document.getElementById('token').value='';clearInterval(timer);refresh();timer=setInterval(refresh,5000)};
</script>'''
