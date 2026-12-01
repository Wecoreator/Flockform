from threading import Event, get_ident

import cv2
import numpy as np
from pipeline_helpers import process
from test_native_resolution import picture, setup_fake_stages

from flockform import config_path
from flockform.crawler.worker.stages import pump
from flockform.ingestion import IngestionService, ReferencePipeline


def test_staged_native_results_match_sequential_and_share_models(monkeypatch):
    setup_fake_stages(monkeypatch)
    initialize = IngestionService._initialize_stages
    setups = []
    def once(self):
        if self.preprocessing_stage is None:
            setups.append(get_ident())
            initialize(self)
            from flockform.ingestion.stages.cleanup import PostprocessingCleanupStage
            from flockform.ingestion.stages.normalization import NormalizationStage
            from flockform.masks.skeleton import SkeletonizationStage
            self.cleanup_stage = PostprocessingCleanupStage(self.cfg.postprocessing_cleanup)
            self.normalization_stage = NormalizationStage(self.cfg.normalization)
            self.skeleton_stage = SkeletonizationStage()
            def segment(rgb, crop_index):
                assert get_ident() == main
                mask = np.zeros(rgb.shape[:2], np.uint8)
                cv2.putText(mask, 'TAG', (2, 35), cv2.FONT_HERSHEY_SIMPLEX, .8, 255, 1)
                return mask.astype(np.float32)/255, mask, {}
                yield
            self.segmentation_stage._segment_single_crop_steps = segment
    monkeypatch.setattr(IngestionService, '_initialize_stages', once)
    main = get_ident()
    source_calls = []
    def source(image_id):
        source_calls.append(get_ident())
        return picture((200, 100))
    owner = ReferencePipeline(config_path().read_text(), high_resolution_loader=source)
    children, results = [], []
    try:
        owner.service._initialize_stages()
        expected = process(owner, picture((80, 40)), '123')
        assert len(expected['masks']) == 1
        images = iter(['123', '456'])
        def task(image_id):
            child = owner.fork()
            children.append(child)
            assert child.service.proposal_stage is owner.service.proposal_stage
            assert child.service.segmentation_stage is owner.service.segmentation_stage
            assert child.store is not owner.store
            try:
                result = yield from child.process_steps(picture((80, 40)), image_id)
                results.append(result)
                return True
            finally:
                child.close()
        def claim():
            image_id = next(images, None)
            return task(image_id) if image_id is not None else None
        report = pump(claim, capacity=2, cpu_threads=2, io_threads=2,
                      idle_seconds=.1, stop=Event(), limit=2)
        assert report['completed'] == 2 and len(setups) == 1
        assert all(thread != main for thread in source_calls[1:])
        for actual in results:
            assert actual['crops'] == expected['crops']
            assert actual['digest'] == expected['digest']
            assert actual['version'] == expected['version']
            assert actual['summary'] == expected['summary']
            assert actual['source_bytes'] == expected['source_bytes']
            assert actual['masks'] == expected['masks']
        assert children[0].temp.name != children[1].temp.name
    finally:
        owner.close()
