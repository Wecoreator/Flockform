"""Full ingestion with a deferred database commit and durable detection crops.

The caller owns task fencing and commits via ExtractionStore in its transaction.
Source bytes are returned only in memory, never persisted by this service.
"""
from dataclasses import replace
from copy import copy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image


class DeferredStore:
    def __init__(self, lookup):
        self.lookup = lookup
        self.reset()

    def reset(self):
        self.cached = None
        self.payload = None

    def has_extraction(self, digest, version):
        self.cached = self.lookup(digest, version)
        return self.cached is not None

    def photo_id(self, digest):
        return self.cached["photo_id"] if self.cached else 0

    def record_source(self, *args):
        pass

    def ensure_photo(self, *args):
        return 0

    def record_error(self, *args):
        pass  # caller persists errors with its leased task

    def save(self, digest, version, image_path, original, summary, masks, config=None):
        self.payload = {"digest":digest,"version":version,"summary":summary,"masks":masks,"config":config}


class ReferencePipeline:
    def __init__(self, config_yaml, device="cpu", lookup=lambda digest, version: None,
                  high_resolution_loader=None, max_source_pixels=100_000_000,
                  native_cache_lookup=None):
        from flockform.config import load_pipeline_config
        from flockform.artifacts import RunArtifactWriter
        from flockform.ingestion import IngestionService
        self.temp = tempfile.TemporaryDirectory(prefix="flockform-")
        path = Path(self.temp.name)/"config.yaml"
        path.write_text(config_yaml, encoding="utf-8")
        cfg,_ = load_pipeline_config(path,environment_overrides=False)
        cfg = replace(cfg, debug=False, proposals=replace(cfg.proposals,device=device),
                       birefnet=replace(cfg.birefnet,device=device))
        self.high_resolution_loader=high_resolution_loader
        self.native_cache_lookup=native_cache_lookup
        self.max_source_pixels=max_source_pixels
        self.high_resolution_bytes=None
        self.image_id=None
        if high_resolution_loader is not None:
            cfg=replace(cfg,birefnet=replace(cfg.birefnet,fast_path_enabled=False))
        self.crops = []
        self.store = DeferredStore(lookup)
        self.service = IngestionService(cfg,Path(self.temp.name),RunArtifactWriter(cfg,Path(self.temp.name)),
            show_progress=False,store_override=self.store,crop_sink=self.save_crop)
        if high_resolution_loader is not None:
            self.service.segmentation_source_loader=self.load_high_resolution
            self.service.processing_version=sha256((self.service.processing_version+':native-crops-v2').encode()).hexdigest()
        self.version = self.service.processing_version

    def load_high_resolution(self):
        if self.high_resolution_bytes is not None:
            return self.high_resolution_bytes
        data=self.high_resolution_loader(self.image_id)
        with Image.open(BytesIO(data)) as im:
            if im.width*im.height>self.max_source_pixels:
                raise ValueError('Highest-resolution source exceeds pixel safety budget; no silent thumbnail fallback')
        self.high_resolution_bytes=data
        return data

    def save_crop(self, index, rgb, metadata):
        if getattr(self, 'defer_crops', False):
            self.pending_crops.append((index, rgb, metadata))
            return
        out = BytesIO()
        if self.high_resolution_bytes is None:
            Image.fromarray(rgb).save(out,format="JPEG",quality=92)
        else:
            Image.fromarray(rgb).save(out,format="JPEG",quality=98,subsampling=0)
            metadata=dict(metadata,source_sha256=sha256(self.high_resolution_bytes).hexdigest(),jpeg_quality=98,jpeg_subsampling=0)
        data = out.getvalue()
        self.crops.append({"index":index,"jpeg":data,"sha256":sha256(data).hexdigest(),"geometry":metadata})

    def reuse_native(self, analysis):
        if self.high_resolution_loader is None or self.native_cache_lookup is None:
            return None
        cached = self.native_cache_lookup(self.image_id, sha256(analysis).hexdigest(), self.version)
        if cached is None:
            return None
        try:
            manifest = cached['summary']['native_cache']
            if manifest['analysis_sha256'] != sha256(analysis).hexdigest() or manifest['format'] != 1:
                return None
            crops = manifest['crops']
            if not crops or len({c['index'] for c in crops}) != len(crops):
                return None
            data = self.load_high_resolution()
            digest = sha256(data).hexdigest()
            if digest != cached['digest'] or digest != manifest['source_sha256']:
                return None
            with Image.open(BytesIO(data)) as im:
                if list(im.size) != manifest['source_size']:
                    return None
                rgb = np.asarray(im.convert('RGB'))
            with Image.open(BytesIO(analysis)) as im:
                aw, ah = im.size
            sh, sw = rgb.shape[:2]
            if sw < aw or sh < ah or abs((sw/sh)/(aw/ah)-1) > .01:
                return None
            for crop in crops:
                meta = crop['geometry']
                x1, y1, x2, y2 = meta['source_box_xyxy']
                if (not all(isinstance(v, int) for v in (x1, y1, x2, y2))
                        or not (0 <= x1 < x2 <= sw and 0 <= y1 < y2 <= sh)
                        or meta['crop_size'] != [x2-x1, y2-y1]
                        or meta['source_sha256'] != digest):
                    return None
                self.save_crop(crop['index'], rgb[y1:y2, x1:x2], meta)
                if self.crops[-1]['sha256'] != crop['sha256']:
                    return None
            expected = {str(c['index']): c['geometry']['crop_size'] for c in crops}
            masks = cached['masks']
            if {str(m['index']) for m in masks} != set(manifest['masks']):
                return None
            for mask in masks:
                key = str(mask['index'])
                if sha256(mask['normalized']).hexdigest() != manifest['masks'][key]['normalized_sha256']:
                    return None
                if sha256(mask['cleaned']).hexdigest() != manifest['masks'][key]['cleaned_sha256']:
                    return None
                with Image.open(BytesIO(mask['cleaned'])) as im:
                    if list(im.size) != expected[key]:
                        return None
            return dict(digest=digest, version=self.version, summary=cached['summary'],
                        masks=None, config=None, crops=list(self.crops), cache_hit=True,
                        source_bytes=data, source_resolution='original')
        except (KeyError, TypeError, ValueError, OSError):
            return None  # Old/incomplete entries never enable unsafe reuse.
        finally:
            self.crops = []

    def process(self, original, image_id):
        steps = self._process_steps(original, image_id, staged=False)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def fork(self):
        """Private per-image context, borrowing already-initialized model stages.

        The owner must outlive all forks. Model calls require one GPU owner;
        stores, crop buffers, temporary files and result state are not shared.
        """
        child = copy(self)
        child.temp = tempfile.TemporaryDirectory(prefix='flockform-stage-')
        child.store = DeferredStore(self.store.lookup)
        child.crops, child.pending_crops = [], []
        child.high_resolution_bytes = None
        child.service = copy(self.service)
        child.service.run_root = Path(child.temp.name)
        from flockform.artifacts import RunArtifactWriter
        child.service.artifacts = RunArtifactWriter(child.service.cfg, Path(child.temp.name))
        child.service.store = child.service.store_override = child.store
        child.service.photo_ids = []
        child.service.last_result = None
        child.service.crop_sink = child.save_crop
        if child.high_resolution_loader is not None:
            child.service.segmentation_source_loader = child.load_high_resolution
        return child

    def process_steps(self, original, image_id):
        return self._process_steps(original, image_id, staged=True)

    def _process_steps(self, original, image_id, staged=False):
        yield 'lookup'
        self.store.reset()
        self.crops = []
        self.pending_crops = []
        self.defer_crops = False
        self.high_resolution_bytes=None
        self.image_id=str(image_id)
        path = Path(self.temp.name)/(str(image_id)+".jpg")
        try:
            reused = self.reuse_native(original)
            if reused is not None:
                return reused
            self.high_resolution_bytes = None
            path.write_bytes(original)
            self.defer_crops = staged
            if staged:
                yield from self.service.process_image_steps(path, image_id=str(image_id))
                result = dict(self.service.last_result)
            else:
                result = self.service.ingest_image(path,image_id=str(image_id))
            yield 'finish'
            self.defer_crops = False
            for index, rgb, metadata in self.pending_crops:
                self.save_crop(index, rgb, metadata)
            self.pending_crops = []
            if result["cache_hit"]:
                summary = self.store.cached["summary"]
                with Image.open(BytesIO(original)) as im:
                    rgb = np.asarray(im.convert("RGB"))
                w,h = summary["geometry"]["preprocessed_size"]
                for index,b in enumerate(summary.get("proposals",{}).get("boxes_xyxy",[])):
                    sx,sy = rgb.shape[1]/w,rgb.shape[0]/h
                    x1,y1 = max(0,int(np.floor(b[0]*sx))),max(0,int(np.floor(b[1]*sy)))
                    x2,y2 = min(rgb.shape[1],int(np.ceil(b[2]*sx))),min(rgb.shape[0],int(np.ceil(b[3]*sy)))
                    if x2>x1 and y2>y1:
                        self.save_crop(index,rgb[y1:y2,x1:x2],{"box_xyxy":b,"source_box_xyxy":[x1,y1,x2,y2],"coordinate_space":"preprocessed_pixels"})
                payload = {"digest":sha256(original).hexdigest(),"version":self.version,"summary":summary,"masks":None,"config":None}
            else:
                payload = self.store.payload
            if payload is None:
                raise RuntimeError("Full ingestion returned without a persistable extraction")
            output=dict(payload,crops=list(self.crops),cache_hit=result["cache_hit"])
            if self.high_resolution_bytes is not None:
                output.update(source_bytes=self.high_resolution_bytes,source_resolution='original')
                # The worker persists this with the extraction in its fenced commit.
                with Image.open(BytesIO(self.high_resolution_bytes)) as im:
                    source_size = list(im.size)
                payload['summary']['native_cache'] = dict(format=1,
                    analysis_sha256=sha256(original).hexdigest(), source_sha256=payload['digest'],
                    source_size=source_size,
                    crops=[{k: c[k] for k in ('index', 'sha256', 'geometry')} for c in self.crops],
                    masks={str(m.index): {'normalized_sha256': sha256(m.normalized).hexdigest(),
                                         'cleaned_sha256': sha256(m.cleaned).hexdigest()}
                           for m in payload['masks']})
            return output
        finally:
            path.unlink(missing_ok=True)
            self.high_resolution_bytes=None
            self.pending_crops = []

    def close(self):
        self.high_resolution_bytes=None
        self.temp.cleanup()
