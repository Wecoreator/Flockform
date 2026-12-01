"""Official zoom-14 coverage tiles for city-scale image discovery."""
import math
from datetime import UTC, datetime

from shapely.geometry import box


def tile_cells(config):
    z=14
    size=2**z
    polygon=config.area.polygon()
    w,s,e,n=polygon.bounds
    def x(lon):return min(size-1,max(0,int((lon+180)/360*size)))
    def y(lat):return min(size-1,max(0,int((1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*size)))
    def lat(row):return math.degrees(math.atan(math.sinh(math.pi*(1-2*row/size))))
    result=[]
    for col in range(x(w),x(e)+1):
        for row in range(y(n),y(s)+1):
            bounds=[max(w,col/size*360-180),max(s,lat(row+1)),
                min(e,(col+1)/size*360-180),min(n,lat(row))]
            if bounds[0]<bounds[2] and bounds[1]<bounds[3] and polygon.intersects(box(*bounds)):
                distance=box(*bounds).centroid.distance(polygon.centroid)
                result.append((distance,{'bbox':bounds,'tile':[z,col,row]}))
    return [payload for _,payload in sorted(result,key=lambda item:(item[0],item[1]['tile']))]


def decode_image_ids(content, minimum_capture_year):
    import mapbox_vector_tile
    layers=mapbox_vector_tile.decode(content)
    cutoff=datetime(minimum_capture_year,1,1,tzinfo=UTC).timestamp()*1000
    ids=set()
    for feature in layers.get('image',{}).get('features',[]):
        props=feature.get('properties',{})
        image_id=str(props.get('id',''))
        if not image_id.isdecimal():
            raise RuntimeError('Coverage tile contains an invalid image ID')
        if props.get('is_pano') in (True,1):continue
        captured=props.get('captured_at')
        if captured is not None and captured<cutoff:continue
        ids.add(image_id)
    return sorted(ids)


def select_tile_ids(content, tile, config, limit):
    """Use the live tile's `foot` field; never enumerate non-walking metadata."""
    import mapbox_vector_tile
    from shapely.geometry import Point

    from .view_selection import select_views
    layers=mapbox_vector_tile.decode(content,default_options={'y_coord_down':True})
    layer=layers.get('image',{})
    features=layer.get('features',[])
    if features and not any('foot' in f.get('properties',{}) for f in features):
        raise RuntimeError("Mapillary tile lacks foot classification; refusing an unbounded metadata scan")
    extent=layer.get('extent',4096)
    z,x,y=tile
    size=2**z
    polygon=config.area.polygon()
    cutoff=datetime(config.mapping.minimum_capture_year,1,1,tzinfo=UTC).timestamp()*1000
    stats={'tile_records':len(features),'walking_in_area':0,'qualified_views':0,'unknown_foot':0}
    records=[]
    for feature in features:
        props=feature.get('properties',{})
        if props.get('foot') is not True:
            if props.get('foot') is None:stats['unknown_foot']+=1
            continue
        geom=feature.get('geometry',{})
        if geom.get('type')!='Point':continue
        px,py=geom['coordinates']
        if not (0<=px<extent and 0<=py<extent):continue  # Tile buffers aren't new coverage.
        lon=(x+px/extent)/size*360-180
        lat=math.degrees(math.atan(math.sinh(math.pi*(1-2*(y+py/extent)/size))))
        if not polygon.covers(Point(lon,lat)):continue
        stats['walking_in_area']+=1
        if props.get('is_pano') is not False:
            stats['panorama_or_unknown_pano'] = stats.get('panorama_or_unknown_pano', 0)+1
            continue
        captured=props.get('captured_at')
        quality=props.get('quality_score')
        if not isinstance(captured,(int,float)) or not math.isfinite(captured) or captured<cutoff:
            stats['old_or_unknown_capture'] = stats.get('old_or_unknown_capture', 0)+1
            continue
        if not isinstance(quality,(int,float)) or not math.isfinite(quality) or quality<config.mapping.minimum_quality:
            stats['low_or_unknown_quality'] = stats.get('low_or_unknown_quality', 0)+1
            continue
        image_id=str(props.get('id',''))
        if not image_id.isdecimal():raise RuntimeError('Coverage tile contains an invalid image ID')
        records.append({'image_id':image_id,'lon':lon,'lat':lat,'captured_ms':captured,
            'quality':quality,'heading':props.get('compass_angle')})
    stats['qualified_views']=len(records)
    # Coverage mode discovers every qualifying ID. Sampling is performed once,
    # after entity verification, with reliable sequence IDs and headings.
    chosen = records if limit is None else select_views(records,config,limit)
    unique = {r['image_id']: r for r in chosen}
    chosen = list(unique.values())
    stats['metadata_candidates']=len(chosen)
    stats['sampling_phase'] = 'after-entity-verification' if limit is None else 'legacy-budgeted-tile-selection'
    stats['selection_limited']=len(chosen)<len(records)
    return [r['image_id'] for r in chosen],stats
