import logging
import unittest

from flockform.ingestion.progress import timed_action


class ProgressLoggingTest(unittest.TestCase):
    def test_single_action_logs_start_finish_and_failure(self):
        logger = logging.getLogger("test.progress.action")
        with self.assertLogs(logger, level="INFO") as capture:
            with timed_action(logger, "load model"):
                pass
        self.assertIn("Starting load model", capture.output[0])
        self.assertIn("Finished load model in", capture.output[1])
        with self.assertLogs(logger, level="INFO") as capture:
            with self.assertRaisesRegex(ValueError, "broken"):
                with timed_action(logger, "load model"):
                    raise ValueError("broken")
        self.assertIn("Failed load model after", capture.output[-1])


if __name__ == "__main__":
    unittest.main()
