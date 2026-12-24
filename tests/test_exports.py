import json
import tempfile
import unittest
from pathlib import Path

from beyond_the_video.exports import save_summary
from beyond_the_video.transcript import Transcript

ID = "NuWRAiYnjxw"


class ExportTests(unittest.TestCase):
    def test_html_export_renders_mermaid_and_escapes_untrusted_markdown(self):
        summary = (
            "## How it works\n\n"
            "```mermaid\nflowchart LR\n  A[Client] --> B[Queue]\n```\n\n"
            "[unsafe](javascript:alert(1)) <script>alert('x')</script>\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            save_summary(Transcript(ID, "en", "test", []), summary, "llm", Path(folder), "test-model")
            page = (Path(folder) / f"{ID}.summary.html").read_text(encoding="utf-8")
        self.assertIn('<pre class="mermaid">flowchart LR', page)
        self.assertIn("cdn.jsdelivr.net/npm/mermaid", page)
        self.assertIn('<h2 id="section-1">How it works</h2>', page)
        self.assertIn("unsafe", page)
        self.assertNotIn('href="javascript:', page)
        self.assertNotIn("<script>alert('x')</script>", page)

    def test_summary_json_includes_token_usage(self):
        usage = {"requests": 2, "input_tokens": 10, "image_tokens": 0, "output_tokens": 5, "thinking_tokens": 0}
        with tempfile.TemporaryDirectory() as folder:
            save_summary(Transcript(ID, "en", "test", []), "Notes", "llm", Path(folder), "test-model", None, usage)
            data = json.loads((Path(folder) / f"{ID}.summary.json").read_text())
        self.assertEqual(data["token_usage"], usage)


if __name__ == "__main__":
    unittest.main()
