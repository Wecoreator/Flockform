"""Select a bounded, diverse set of views BEFORE metadata lookups or GPU work."""
import math
from collections import defaultdict
from datetime import UTC


def allocate_budget(total, weights):
    """Largest-remainder allocation: per-tile limits sum to the exact area limit."""
    if not weights:return []
    weight_sum=sum(weights)
    if weight_sum<=0:raise ValueError('Budget allocation requires positive total area')
    amounts=[total*w/weight_sum for w in weights]
    result=[math.floor(v) for v in amounts]
    for i in sorted(range(len(weights)),key=lambda i:(-(amounts[i]-result[i]),i))[:total-sum(result)]:
        result[i]+=1
    return result


def select_views(records, config, limit):
    """Recent high-quality alternatives per spatial/view slot, spread across cells.

    This is budgeted sampling, not exhaustive coverage. No sequence's walking
    label is inferred from another frame. Every returned ID needs verification.
    """
    if limit<=0:return []
    lat=config.area.polygon().centroid.y
    scale=111320*math.cos(math.radians(lat))
    spacing=config.mapping.sample_spacing_m
    groups=defaultdict(list)
    for r in records:
        cell=(math.floor(r['lon']*scale/spacing),math.floor(r['lat']*111320/spacing))
        heading=r.get('heading')
        if not isinstance(heading,(int,float)) or not math.isfinite(heading):continue
        groups[(cell,int((heading%360)//90))].append(r)
    cells=defaultdict(list)
    window=config.mapping.prefer_latest_days*86400000
    for (cell,direction),rows in groups.items():
        newest=max(r['captured_ms'] for r in rows)
        rows=[r for r in rows if newest-r['captured_ms']<=window]
        rows.sort(key=lambda r:(-r['quality'],-r['captured_ms'],r['image_id']))
        unique={}
        for r in rows:unique.setdefault(r['image_id'],r)
        best=list(unique.values())[:config.mapping.candidates_per_view]
        cells[cell].append((direction,best))
    for cell,views in cells.items():
        views.sort(key=lambda item:(-item[1][0]['quality'],-item[1][0]['captured_ms'],item[0]))
        # After the best view, prefer the most different direction.
        chosen=views[:1]
        while len(chosen)<min(config.mapping.max_views_per_cell,len(views)):
            rest=[v for v in views if v not in chosen]
            chosen.append(max(rest,key=lambda v:(min(min(abs(v[0]-p[0]),4-abs(v[0]-p[0])) for p in chosen),v[1][0]['quality'])))
        cells[cell]=chosen
    ordered=sorted(cells)
    # If budget is smaller than cell count, sample across the whole spatial list,
    # rather than silently spending it on the first dense sequence/left edge.
    if len(ordered)>limit:
        ordered=[ordered[int((i+.5)*len(ordered)/limit)] for i in range(limit)]
    selected=[]
    seen=set()
    for alternative in range(config.mapping.candidates_per_view):
        for view in range(config.mapping.max_views_per_cell):
            for cell in ordered:
                views=cells[cell]
                if view>=len(views) or alternative>=len(views[view][1]):continue
                record=views[view][1][alternative]
                if record['image_id'] not in seen:
                    selected.append(record)
                    seen.add(record['image_id'])
                    if len(selected)==limit:return selected
    return selected


def verified_walking(raw, config):
    """Unknown, non-walking, low quality, old and low-resolution views never qualify."""
    from datetime import datetime
    if raw.get('on_foot') is not True or raw.get('is_pano') is not False:return False
    quality=raw.get('quality_score')
    width=raw.get('width')
    captured=raw.get('captured_at')
    if not isinstance(quality,(int,float)) or not math.isfinite(quality) or quality<config.mapping.minimum_quality:return False
    if not isinstance(width,(int,float)) or not math.isfinite(width) or width<config.mapping.minimum_image_width:return False
    cutoff=datetime(config.mapping.minimum_capture_year,1,1,tzinfo=UTC).timestamp()*1000
    return isinstance(captured,(int,float)) and math.isfinite(captured) and captured>=cutoff
