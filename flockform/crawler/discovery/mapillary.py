"""Mapillary Graph API and coverage-tile client used by discovery.

Every request goes through a database-backed rate limiter shared by all workers using the same
access token, and rate-limit responses put the whole credential on cooldown, not just one worker.
"""

import hashlib
import os
import time
from urllib.parse import urlparse

import requests

FIELDS = 'id,geometry,captured_at,compass_angle,sequence,is_pano,on_foot,quality_score,width,height,creator'


class BboxQueryTooLarge(RuntimeError):
    """Mapillary explicitly requested a smaller spatial query, not another retry."""


class RateLimited(RuntimeError):
    """Credential cooldown was recorded; upstream concurrency should back off."""


def bbox_query_too_large(error: object) -> bool:
    """True for Graph's "reduce the amount of data" error, which asks for a smaller bbox."""
    return (
        isinstance(error, dict)
        and error.get('code') == 1
        and 'reduce the amount of data' in str(error.get('message', '')).lower()
    )


def rate_limited(status: int, error: object) -> bool:
    """Mapillary signals Graph limits with HTTP 429 *or* a 4xx "Application request
    limit reached" body (code 4 / error_subcode 1349210). Both must cool down the
    credential, not merely fail the task."""
    if status == 429:
        return True
    return isinstance(error, dict) and (error.get('code') == 4 or error.get('error_subcode') == 1349210)


def sanitize(metadata: dict) -> dict:
    """Drop signed image URLs and credentials from Graph metadata before it is stored."""
    return {k: v for k, v in metadata.items() if not k.endswith('_url') and k not in {'access_token', 'paging'}}


class Client:
    """Rate-limited Mapillary client; ``interval`` is the minimum seconds between requests per credential."""

    def __init__(self, conn, interval: float = 0.2):
        self.conn, self.interval = conn, interval
        self.token = os.getenv('MAPILLARY_ACCESS_TOKEN') or os.getenv('ACCESS_TOKEN')
        if not self.token:
            raise RuntimeError('MAPILLARY_ACCESS_TOKEN is required')
        self.rate_key = 'mapillary:' + hashlib.sha256(self.token.encode()).hexdigest()[:16]
        self.session = requests.Session()

    def rate_limit(self) -> None:
        """Wait for this credential's next request slot."""
        # One limiter per credential across hosts/processes. Reserve slots briefly;
        # never hold a DB transaction while sleeping or downloading.
        # Default: ONE autocommitted upsert instead of BEGIN/INSERT/UPDATE/COMMIT (4 round
        # trips, ~0.5 s per Graph call at 160 ms RTT). Same row, clock and arithmetic.
        from ..worker.io_optimizations import idle_autocommit, reserve_slot

        if idle_autocommit(self.conn):
            time.sleep(reserve_slot(self.conn, self.rate_key, self.interval))
            return
        self._rate_limit_transactional()

    def _rate_limit_transactional(self):
        """Multi-statement limiter for callers that are inside a transaction or pipeline."""
        with self.conn.transaction():
            self.conn.execute(
                'INSERT INTO crawler.rate_limits(key) VALUES (%s) ON CONFLICT DO NOTHING', (self.rate_key,)
            )
            row = self.conn.execute(
                """UPDATE crawler.rate_limits SET next_request=greatest(next_request,now())+%s*interval '1 second'
                WHERE key=%s RETURNING greatest(0,extract(epoch FROM next_request-now())-%s) AS wait""",
                (self.interval, self.rate_key, self.interval),
            ).fetchone()
        time.sleep(float(row['wait']))

    def graph(self, path: str, params: dict) -> dict:
        """One rate-limited Graph API GET; raises a specific error for oversized bbox, rate limit or API failure."""
        self.rate_limit()
        try:
            response = self.session.get(
                'https://graph.mapillary.com/' + path,
                params=params,
                headers={'Authorization': 'OAuth ' + self.token},
                timeout=40,
            )
        except requests.RequestException:
            raise RuntimeError('Mapillary metadata network failure') from None
        try:
            data = response.json()
        except ValueError:
            data = None
        error = data.get('error') if isinstance(data, dict) else None
        if not response.ok or error:
            if path == 'images' and 'bbox' in params and bbox_query_too_large(error):
                raise BboxQueryTooLarge('Mapillary requested a smaller bbox (Graph code 1)')
            if rate_limited(response.status_code, error):
                # Coordinate cooldown across all workers, not merely this request.
                try:
                    wait = max(5, min(3600, int(response.headers.get('Retry-After', '60'))))
                except (TypeError, ValueError):
                    wait = 60
                self.conn.execute(
                    "UPDATE crawler.rate_limits SET next_request=greatest(next_request,now()+%s*interval '1 second') WHERE key=%s",
                    (wait, self.rate_key),
                )
                raise RateLimited(f'Mapillary metadata rate limited (HTTP {response.status_code})')
            if not response.ok:
                code = error.get('code') if isinstance(error, dict) else None
                raise RuntimeError(f'Mapillary metadata HTTP {response.status_code} (Graph code {code})')
            raise RuntimeError('Mapillary metadata returned an API error')
        if not isinstance(data, dict):
            raise RuntimeError('Invalid Mapillary coverage response; mapping is not complete')
        return data

    def images(self, bbox, after=None) -> dict:
        """Graph ``/images`` search for a bbox (up to 2000 records)."""
        # 2000 is Mapillary's documented maximum for /images; fewer, larger pages
        # mean fewer search-API requests and fewer database batches per cell.
        params = {'bbox': ','.join(map(str, bbox)), 'fields': FIELDS, 'limit': 2000}
        if after:
            params['after'] = after
        data = self.graph('images', params)
        if not isinstance(data.get('data'), list):
            raise RuntimeError('Invalid Mapillary coverage response; mapping is not complete')
        return data

    def tile_image_ids(self, tile, minimum_capture_year, *, config=None, limit=None):
        """Candidate image IDs from a coverage tile.

        With ``config`` returns ``(ids, stats)`` using the walking-aware selection; without it, a plain list of IDs.
        """
        from .coverage_tiles import decode_image_ids, select_tile_ids

        z, x, y = tile
        self.rate_limit()
        try:
            response = self.session.get(
                f'https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}',
                params={'access_token': self.token},
                timeout=60,
            )
        except requests.RequestException:
            raise RuntimeError('Mapillary coverage tile network failure') from None
        if response.status_code == 204:
            return ([], {'tile_records': 0, 'metadata_candidates': 0}) if config is not None else []
        if not response.ok:
            raise RuntimeError(f'Mapillary coverage tile HTTP {response.status_code}; tile remains incomplete')
        try:
            if config is not None:
                return select_tile_ids(response.content, tile, config, limit)
            return decode_image_ids(response.content, minimum_capture_year)
        except RuntimeError:
            raise
        except Exception:
            raise RuntimeError('Invalid Mapillary coverage tile; tile remains incomplete') from None

    def image_metadata(self, ids) -> list[dict]:
        """Full metadata for ``ids`` in one request; any missing image is an error, never silently skipped."""
        data = self.graph('', {'ids': ','.join(ids), 'fields': FIELDS})
        rows = []
        for image_id in ids:
            row = data.get(image_id)
            if not isinstance(row, dict) or row.get('error') or str(row.get('id')) != image_id:
                raise RuntimeError(
                    'Mapillary metadata batch incomplete; missing/unavailable image remains an explicit gap'
                )
            rows.append(row)
        return rows

    def image_urls(self, ids, fields):
        """ONE rate-limited Graph request for many images' signed thumbnail URLs.

        Replaces one single-ID Graph call per image and resolution (measured
        0.4-1.0 s each; 40 images resolved in 0.6 s batched). Missing entries are
        simply absent: callers fall back to the per-image lookup.
        """
        ids = [str(i) for i in ids if str(i).isdecimal()]
        if not ids:
            return {}
        data = self.graph('', {'ids': ','.join(ids), 'fields': ','.join(fields)})
        out = {}
        for image_id in ids:
            row = data.get(image_id)
            if isinstance(row, dict) and not row.get('error'):
                urls = {f: row[f] for f in fields if isinstance(row.get(f), str) and urlparse(row[f]).scheme == 'https'}
                if urls:
                    out[image_id] = urls
        return out

    def download(self, image_id, resolution: int, max_bytes: int, url: str | None = None) -> bytes:
        """Download one thumbnail, enforcing ``max_bytes`` while streaming."""
        if not str(image_id).isdecimal():
            raise ValueError('Invalid Mapillary image ID')
        field = f'thumb_{resolution}_url'
        prefetched = url is not None
        if url is None:
            row = self.graph(str(image_id), {'fields': field})
            url = row.get(field, '')
        if urlparse(url).scheme != 'https':
            raise RuntimeError('No valid image URL available')
        try:
            with self.session.get(url, stream=True, timeout=60) as response:
                if not response.ok:
                    if prefetched and response.status_code in (403, 404, 410):
                        # Signed URL expired/rotated since the batch lookup: resolve again.
                        return self.download(image_id, resolution, max_bytes)
                    if response.status_code == 429:
                        raise RateLimited('Mapillary image rate limited (HTTP 429)')
                    raise RuntimeError(f'Mapillary image HTTP {response.status_code}')
                if int(response.headers.get('Content-Length', '0')) > max_bytes:
                    raise ValueError('Image exceeds byte budget')
                chunks, total = [], 0
                for chunk in response.iter_content(1024**2):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError('Image exceeds streaming byte budget')
                    chunks.append(chunk)
                return b''.join(chunks)
        except requests.RequestException:
            raise RuntimeError('Mapillary image transfer failed') from None
