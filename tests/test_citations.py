import unittest

from beyond_the_video.citations import link_timestamps

ID = "NuWRAiYnjxw"


class CitationTests(unittest.TestCase):
    def test_bare_timestamps_become_links_except_in_code(self):
        self.assertEqual(link_timestamps("1. A point. [2:25]\n2. Two. [1:02:03, 0:05]", ID),
                         f"1. A point. [2:25](https://youtu.be/{ID}?t=145)\n"
                         f"2. Two. [1:02:03](https://youtu.be/{ID}?t=3723), [0:05](https://youtu.be/{ID}?t=5)")
        for text in ("```python\nx = [1:10]\n```", "Use `[1:10]`.", "Slice x[1:10].", "[2:25](https://youtu.be/x?t=145)",
                     "![1:10](f/1.jpg)"):
            self.assertEqual(link_timestamps(text, ID), text)


if __name__ == "__main__":
    unittest.main()
