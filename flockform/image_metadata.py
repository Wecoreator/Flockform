"""Small, lossless subset of image/EXIF metadata used for database search."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
import math

from PIL import Image


@dataclass(frozen=True)
class ImageMetadata:
    width: int
    height: int
    latitude: float | None = None
    longitude: float | None = None
    altitude_m: float | None = None
    captured_at_local: datetime | None = None
    capture_utc_offset: str | None = None
    camera_make: str | None = None
    camera_model: str | None = None
    orientation: int | None = None


def _coordinate(values: object, hemisphere: object, positive: str, negative: str,
                limit: float) -> float | None:
    try:
        direction = str(hemisphere).upper()
        if isinstance(hemisphere, bytes):
            direction = hemisphere.decode("ascii").upper()
        if direction not in (positive, negative) or len(values) != 3:
            return None
        degrees, minutes, seconds = (float(value) for value in values)
        if not all(math.isfinite(v) for v in (degrees, minutes, seconds)):
            return None
        if not (0 <= degrees <= limit and 0 <= minutes < 60 and 0 <= seconds < 60):
            return None
        result = degrees + minutes / 60 + seconds / 3600
        if result > limit:
            return None
        return result if direction == positive else -result
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None


def extract_image_metadata(original: bytes) -> ImageMetadata:
    with Image.open(BytesIO(original)) as image:
        width, height = image.size
        exif = image.getexif()
        gps = exif.get_ifd(0x8825) if exif else {}
        latitude = _coordinate(gps.get(2), gps.get(1), "N", "S", 90)
        longitude = _coordinate(gps.get(4), gps.get(3), "E", "W", 180)
        if latitude is None or longitude is None:
            latitude = longitude = None
        altitude = None
        try:
            if 6 in gps:
                altitude = float(gps[6]) * (-1 if gps.get(5) in (1, b"\x01") else 1)
                if not math.isfinite(altitude):
                    altitude = None
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            pass
        captured_at = None
        captured_tag = None
        for tag in (36867, 36868, 306):  # DateTimeOriginal, DateTimeDigitized, DateTime
            try:
                if exif.get(tag):
                    captured_at = datetime.strptime(str(exif[tag]), "%Y:%m:%d %H:%M:%S")
                    captured_tag = tag
                    break
            except ValueError:
                continue
        offset_tag = {36867: 36881, 36868: 36882, 306: 36880}.get(captured_tag)
        offset = str(exif.get(offset_tag)) if offset_tag and exif.get(offset_tag) else None
        if not (offset and len(offset) == 6 and offset[0] in "+-" and offset[1:3].isdigit()
                and offset[3] == ":" and offset[4:6].isdigit()
                and int(offset[1:3]) <= 23 and int(offset[4:6]) < 60):
            offset = None
        return ImageMetadata(width=width, height=height, latitude=latitude, longitude=longitude,
                             altitude_m=altitude, captured_at_local=captured_at,
                             capture_utc_offset=offset,
                             camera_make=str(exif[271]).strip() if exif.get(271) else None,
                             camera_model=str(exif[272]).strip() if exif.get(272) else None,
                             orientation=int(exif[274]) if exif.get(274) else None)
