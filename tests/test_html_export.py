import unittest

from beyond_the_video.html_export import render_page

ID = "abcdefghijk"


def page(summary, frames=None, **metadata):
    return render_page(ID, summary, "meta", "note", {"frames": frames, **metadata} if frames else None)


def frame(seconds):
    return {"timestamp": seconds, "file": f"frames/{int(seconds)}.jpg"}


class HtmlExportTests(unittest.TestCase):
    def test_frame_appears_once_beside_the_text_that_cites_it(self):
        text = page("## A\n\n* Binary search [1:01].\n  * Again [1:01].\n* Sorting [3:05].\n",
                    [frame(0), frame(61.667), frame(185)])
        self.assertEqual(text.count('src="frames/61.jpg"'), 1)
        self.assertLess(text.index("Binary search"), text.index('src="frames/61.jpg"'))
        self.assertLess(text.index('src="frames/61.jpg"'), text.index("Again"))
        self.assertLess(text.index("Sorting"), text.index('src="frames/185.jpg"'))
        self.assertGreater(text.index('src="frames/0.jpg"'), text.index("Other sampled frames (1)"))

    def test_nearby_citation_matches_but_distant_one_does_not(self):
        text = page("Near [13:08]. Far [20:00].", [frame(801), frame(1300)])
        self.assertLess(text.index('src="frames/801.jpg"'), text.index("Other sampled frames (1)"))
        self.assertGreater(text.index('src="frames/1300.jpg"'), text.index("Other sampled frames (1)"))

    def test_linked_citation_places_frame_and_index_is_replaced(self):
        text = page(f"See [1:01](https://youtu.be/{ID}?t=61).\n\n## Sampled frames\n\nNotice\n\n"
                    f"- [1:01](https://youtu.be/{ID}?t=61) — [View frame](frames/61.jpg)", [frame(61.667)],
                    sampling_notice="Samples may miss visuals.", skipped_frame_count=2)
        self.assertNotIn("View frame", text)
        self.assertNotIn("Other sampled frames", text)
        self.assertIn("Samples may miss visuals. 2 planned frames", text)

    def test_snapshots_placed_by_the_notes_replace_citation_placement(self):
        text = page("* Item [0:05]\n\n  ![The `loop` runs](frames/61.jpg)\n\n* Next", [frame(5), frame(61)])
        self.assertLess(text.index("The <code>loop</code> runs"), text.index("Next"))
        self.assertGreater(text.index('src="frames/5.jpg"'), text.index("Other sampled frames (1)"))
        self.assertEqual(text.split("<main>")[1].count("<ul>"), 1)

    def test_citation_matches_the_whole_time_a_frame_was_on_screen(self):
        text = page("Cited [1:10].", [{**frame(200), "visible_from": 60, "visible_until": 210}, frame(75)])
        self.assertLess(text.index('src="frames/200.jpg"'), text.index("Other sampled frames"))

    def test_beyond_the_video_quote_keeps_code_and_lists(self):
        text = page("> **Beyond the video:** Why:\n>\n> ```python\n> if x:\n>     y()\n> ```\n>\n> - point\n\nAfter")
        self.assertIn('<blockquote class="beyond"><p><strong>Beyond the video:</strong> Why:</p>', text)
        self.assertIn('<code class="language-python">if x:\n    y()</code>', text)
        self.assertIn("point\n</li></ul></blockquote>\n<p>After</p>", text)

    def test_unsafe_frame_paths_are_ignored(self):
        text = page("Cited [0:01].", [{"timestamp": 1, "file": "../secret.jpg"}])
        self.assertNotIn("secret", text)

    def test_plain_citations_become_links(self):
        text = page("Models [33:55, 1:02:03].")
        self.assertIn(f'href="https://youtu.be/{ID}?t=2035">33:55</a>, ', text)
        self.assertIn(f'href="https://youtu.be/{ID}?t=3723">1:02:03</a>', text)

    def test_nested_lists_keep_structure_and_numbering(self):
        text = page("1. One\n   * Child\n\n2. Two\n\nEnd").replace("\n", "")
        self.assertIn("<main><ol><li>One<ul><li>Child</li></ul></li><li>Two</li></ol><p>End</p></main>", text)
        self.assertIn('<ol start="3">', page("3. Three"))

    def test_math_is_marked_but_prices_and_code_are_not(self):
        text = page("Runs in $O(n^2)$ for $1,000$ items.")
        self.assertIn('<span class="math">O(n^2)</span> for 1,000 items', text)
        self.assertIn("katex", text)
        self.assertNotIn("katex", page("Costs $5 and $10, or `$x$`; my_var_name stays."))
        self.assertIn("my_var_name stays", page("my_var_name stays"))

    def test_tables_title_and_contents(self):
        text = page("# Topic & more\n\n## A\n\n| X | Y |\n|---|---|\n| `a|b` | 2 |\n\n## B\n\n## C\n")
        self.assertIn("<h1>Topic &amp; more</h1>", text)
        self.assertEqual(text.count("<h1>"), 1)
        self.assertIn("<td><code>a|b</code></td><td>2</td>", text)
        self.assertIn('<a href="#section-3">C</a>', text)


if __name__ == "__main__":
    unittest.main()
