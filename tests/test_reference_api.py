from io import BytesIO
from hashlib import sha256

from PIL import Image

from flockform.config import ProposalStageConfig,load_pipeline_config
from flockform.mapillary_storage import MapillaryOriginalStorage


def test_reference_backend_and_cpu_default_preserve_existing_behavior():
    assert ProposalStageConfig().device=="cpu"
    from flockform import config_path
    cfg,_=load_pipeline_config(config_path())
    assert cfg.proposals.device=="cpu"
    stream=BytesIO();Image.new("RGB",(20,20),"red").save(stream,format="JPEG")
    original=stream.getvalue()
    ref=MapillaryOriginalStorage("123",2048).put(original,"image/jpeg")
    assert ref.sha256==sha256(original).hexdigest()
    assert ref.backend=="mapillary"
