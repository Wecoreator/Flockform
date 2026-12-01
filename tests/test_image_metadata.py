from datetime import datetime
from io import BytesIO

from PIL import Image, TiffImagePlugin

from flockform.storage.image_metadata import extract_image_metadata


def make_jpeg(exif=None):
    buffer = BytesIO()
    options = {"exif": exif} if exif is not None else {}
    Image.new("RGB", (40, 25)).save(buffer, format="JPEG", **options)
    return buffer.getvalue()


def test_gps_and_capture_metadata_from_original_jpeg():
    rational = TiffImagePlugin.IFDRational
    exif = Image.Exif()
    exif[34853] = {
        1: "S", 2: (rational(52, 1), rational(30, 1), rational(0, 1)),
        3: "W", 4: (rational(13, 1), rational(15, 1), rational(30, 1)),
        5: 1, 6: rational(125, 2),
    }
    exif[36867] = "2023:11:12 13:14:15"
    exif[36881] = "+02:00"
    exif[271] = "Camera Co"
    exif[272] = "Model X"
    exif[274] = 6
    meta = extract_image_metadata(make_jpeg(exif))
    assert (meta.width, meta.height) == (40, 25)
    assert (meta.latitude, meta.longitude, meta.altitude_m) == (-52.5, -13.258333333333333, -62.5)
    assert meta.captured_at_local == datetime(2023, 11, 12, 13, 14, 15)
    assert (meta.capture_utc_offset, meta.camera_make, meta.camera_model, meta.orientation) == (
        "+02:00", "Camera Co", "Model X", 6)


def test_no_gps_does_not_invent_location():
    meta = extract_image_metadata(make_jpeg())
    assert (meta.latitude, meta.longitude, meta.captured_at_local) == (None, None, None)
