"""The paths of an ENC or ENCV line: one the engine would split is quoted with the escapes it reads."""
import unittest

from serve.engine.process_control import _enc_path


class EncPath(unittest.TestCase):
    def test_a_simple_path_is_unchanged(self):
        self.assertEqual(_enc_path(r"C:\temp\img.png"), r"C:\temp\img.png")

    def test_a_path_with_a_space_is_quoted_and_escaped(self):
        self.assertEqual(_enc_path(r"C:\tmp space\img.png"), r'"C:\\tmp space\\img.png"')
        self.assertEqual(_enc_path(r'C:\tmp "x"\img.png'), r'"C:\\tmp \"x\"\\img.png"')

    def test_a_line_break_or_nul_is_refused(self):
        for bad in ("a\nb", "a\rb", "a\0b"):
            with self.assertRaises(ValueError):
                _enc_path(bad)



if __name__ == "__main__":
    unittest.main()
