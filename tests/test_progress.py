import logging
import unittest

from flockform.progress import StageProgress, timed_action


class _Bar:
    n = 0
    total = 2

    def set_postfix_str(self, name, refresh=False):
        self.postfix = name

    def update(self):
        self.n += 1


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

    def test_stage_bar_logs_each_step(self):
        logger = logging.getLogger("test.progress.stage")
        bar = _Bar()
        stage = StageProgress(bar, logger)
        with self.assertLogs(logger, level="INFO") as capture:
            stage.set_postfix_str("trace graphs")
            stage.update()
            stage.set_postfix_str("simplify graphs")
            stage.failed()
        self.assertEqual(bar.n, 1)
        self.assertEqual(bar.postfix, "simplify graphs")
        self.assertIn("Starting force-deform stage: trace graphs (1/2)", capture.output[0])
        self.assertIn("Finished force-deform stage: trace graphs", capture.output[1])
        self.assertIn("Failed force-deform stage: simplify graphs", capture.output[-1])


if __name__ == "__main__":
    unittest.main()
