import unittest
from unittest.mock import patch

from beyond_the_video.errors import ClarityError
from beyond_the_video.llm.openai import OpenAILLM


class LLMClientTests(unittest.TestCase):
    def test_call_budget_checked_before_network(self):
        llm = OpenAILLM("test", "test", max_calls=1)
        llm.calls = 1
        with patch("beyond_the_video.llm.transport.urlopen") as network, self.assertRaisesRegex(ClarityError, "limit"):
            llm.generate("x", "y")
        network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
