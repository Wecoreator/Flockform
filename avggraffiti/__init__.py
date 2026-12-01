"""Public ingestion boundary; legacy src entry points remain supported."""

def config_path():
    from importlib.resources import files
    return files("src").joinpath("config.yaml")
