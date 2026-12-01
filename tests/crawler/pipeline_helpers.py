"""Test helpers: Flockform only offers staged generators (no synchronous `process` / `run`)."""


def drive(steps):
    """Run a staged generator to completion and return its value."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def process(pipeline, original, image_id):
    """What the removed synchronous ReferencePipeline.process did."""
    return drive(pipeline.process_steps(original, image_id))
