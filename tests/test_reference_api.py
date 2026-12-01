from flockform.config import ProposalStageConfig, load_pipeline_config


def test_reference_backend_and_cpu_default_preserve_existing_behavior():
    assert ProposalStageConfig().device=="cpu"
    from flockform import config_path
    cfg,_=load_pipeline_config(config_path())
    assert cfg.proposals.device=="cpu"
