"""Reference-only source backend. Never persists downloaded source image bytes."""
import os
import re
from hashlib import sha256

from .asset_storage import AssetReference, verify_original


class MapillaryOriginalStorage:
    def __init__(self, image_id=None, resolution=2048):
        self.image_id, self.resolution = image_id, resolution

    def put(self, original, media_type):
        if not str(self.image_id).isdecimal() or self.resolution not in {256, 512, 1024, 2048, 'original'}:
            raise ValueError("Mapillary source context missing")
        digest = sha256(original).hexdigest()
        return AssetReference("mapillary", f"mapillary/{self.image_id}/{self.resolution}/{digest}", digest, len(original), media_type)

    def get(self, reference):
        if reference.backend != "mapillary":
            raise ValueError("Not a Mapillary asset")
        match = re.fullmatch(r"mapillary/(\d+)/(256|512|1024|2048|original)/([a-f0-9]{64})", reference.key)
        if not match or match[3] != reference.sha256:
            raise ValueError("Invalid Mapillary asset reference")
        token = os.getenv("MAPILLARY_ACCESS_TOKEN") or os.getenv("ACCESS_TOKEN")
        if not token:
            raise RuntimeError("Mapillary access token required to retrieve source")
        import requests  # lazy: only needed to download; keeps put() usable without the ingestion extra
        field = f"thumb_{match[2]}_url"
        try:
            response = requests.get(f"https://graph.mapillary.com/{match[1]}", params={"fields": field},
                headers={"Authorization": f"OAuth {token}"}, timeout=30)
            if not response.ok:
                raise RuntimeError("Mapillary source metadata unavailable")
            url = response.json().get(field)
            if not url or not url.startswith("https://"):
                raise RuntimeError("Mapillary source URL unavailable")
            with requests.get(url, stream=True, timeout=60) as download:
                if not download.ok:
                    raise RuntimeError("Mapillary source image unavailable")
                chunks, total = [], 0
                for chunk in download.iter_content(1024*1024):
                    total += len(chunk)
                    if total > min(reference.byte_size, (128 if match[2]=='original' else 32)*1024**2):
                        raise ValueError("Mapillary source changed or exceeds byte budget")
                    chunks.append(chunk)
                original = b"".join(chunks)
        except requests.RequestException:
            raise RuntimeError("Mapillary source transfer failed (network details withheld)") from None
        verify_original(original, reference)
        return original
