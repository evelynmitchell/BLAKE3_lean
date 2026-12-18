import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counts


class CountsControls(unittest.TestCase):
    def test_counts_multiple_invocations_per_line_and_ignores_strings_and_comments(self):
        src = (
            'fn f() {\n'
            '    let s = "debug_assert!(ok); println!(\\"hi\\"); #[allow(clippy::cast_possible_truncation)]";\n'
            '    // debug_assert!(commented)\n'
            '    /* debug_assert_eq!(1, 1); */\n'
            '    debug_assert!(true); debug_assert_eq!(1, 1);\n'
            '    #[deny(clippy::cast_possible_truncation)]\n'
            '    let x = 1;\n'
            '}\n'
        )
        c = counts.measure_files({"src/x.rs": src})
        self.assertEqual(c["debug_asserts"], 2)
        self.assertEqual(c["truncation_allows"], 0)
        self.assertEqual(c["undocumented_unsafe"], 0)

    def test_detects_allow_truncation_and_undocumented_unsafe(self):
        src = (
            '#[allow(clippy::cast_possible_truncation)]\n'
            'fn bad_allow() {\n'
            '    let _ = unsafe { 1 };\n'
            '}\n'
            '#[expect(clippy::cast_possible_truncation)]\n'
            'fn bad_expect(x: usize) -> u8 {\n'
            '    x as u8\n'
            '}\n'
            '#[expect(clippy :: cast_possible_truncation)]\n'
            'fn bad_spaced_expect(x: usize) -> u8 {\n'
            '    x as u8\n'
            '}\n'
            '#[cfg_attr(unix, expect(clippy :: cast_possible_truncation))]\n'
            'fn bad_cfg_attr_expect(x: usize) -> u8 {\n'
            '    x as u8\n'
            '}\n'
            '#[warn(clippy::cast_possible_truncation)]\n'
            'fn bad_warn(x: usize) -> u8 {\n'
            '    x as u8\n'
            '}\n'
            '# [warn(clippy :: cast_possible_truncation)]\n'
            'fn bad_spaced_hash(x: usize) -> u8 {\n'
            '    x as u8\n'
            '}\n'
            '#[warn(clippy :: r#cast_possible_truncation)]\n'
            'fn bad_raw_ident(x: usize) -> u8 {\n'
            '    x as u8\n'
            '}\n'
            '#[cfg_attr(unix, doc = stringify![local], allow(clippy::cast_possible_truncation))]\n'
            'fn bad_nested_bracket(x: usize) -> u8 {\n'
            '    x as u8\n'
            '}\n'
            '#[allow(clippy\u200e::cast_possible_truncation)]\n'
            'fn bad_unicode_ws(x: usize) -> u8 {\n'
            '    x as u8\n'
            '}\n'
            '# [cfg(test)]\n'
            '# [warn(clippy::cast_possible_truncation)]\n'
            'fn test_only_spaced(x: usize) -> u8 {\n'
            '    x as u8\n'
            '}\n'
        )
        c = counts.measure_files({"src/x.rs": src})
        self.assertEqual(c["truncation_allows"], 9)
        self.assertEqual(c["undocumented_unsafe"], 1)
        # Verify inner crate-level `#![allow(...)]` and spaced `# [cfg(test)]`
        # independently (so a missed count and an unmasked test cannot cancel).
        self.assertEqual(
            counts.measure_files({"src/i.rs": "#![allow(clippy::cast_possible_truncation)]\n"})["truncation_allows"],
            1,
        )
        self.assertEqual(
            counts.measure_files({"src/t.rs": "# [cfg(test)]\n# [allow(clippy::cast_possible_truncation)]\nfn f() {}\n"})["truncation_allows"],
            0,
        )
        self.assertEqual(
            counts.measure_files({"src/u.rs": "#[allow(clippy\u200e::cast_possible_truncation)]\nfn f() {}\n"})["truncation_allows"],
            1,
        )
        self.assertEqual(
            counts.measure_files({"src/n.rs": "#[cfg_attr(unix, doc = stringify![local], allow(clippy::cast_possible_truncation))]\nfn f() {}\n"})["truncation_allows"],
            1,
        )
        # Inert `doc = ...` containing lint-like text (both bracketed and
        # bracket-free) must NOT count as a lint allow.
        self.assertEqual(
            counts.measure_files({"src/d.rs": "#[doc = stringify!([example] allow(clippy::cast_possible_truncation))]\nfn f() {}\n"})["truncation_allows"],
            0,
        )
        self.assertEqual(
            counts.measure_files({"src/d2.rs": "#[doc = stringify!(allow(clippy::cast_possible_truncation))]\nfn f() {}\n"})["truncation_allows"],
            0,
        )
        # Rust whitespace inside cfg predicate (`\u200e`, `all (test, unix)`) must still mask test items.
        self.assertEqual(
            counts.measure_files({"src/w1.rs": "#[cfg(\u200etest\u200f)]\n#[allow(clippy::cast_possible_truncation)]\nfn f() {}\n"})["truncation_allows"],
            0,
        )
        self.assertEqual(
            counts.measure_files({"src/w2.rs": "#[cfg(all (test, unix))]\n#[allow(clippy::cast_possible_truncation)]\nfn f() {}\n"})["truncation_allows"],
            0,
        )
        # Struct-literal test field with `<` comparison must NOT mask following shipped field's allow/unsafe/debug_assert.
        lt_src = (
            "fn f(n: u8, p: *const u8) {\n"
            "    let _ = Flags {\n"
            "        # [cfg(test)] trace: n < 8,\n"
            "        #[allow(clippy::cast_possible_truncation)]\n"
            "        keep: { debug_assert!(n > 0); unsafe { *p } },\n"
            "    };\n"
            "}\n"
        )
        c_lt = counts.measure_files({"src/lt.rs": lt_src})
        self.assertEqual(c_lt["truncation_allows"], 1)
        self.assertEqual(c_lt["undocumented_unsafe"], 1)
        self.assertEqual(c_lt["undocumented_debug_asserts"], 1)

    def test_detects_undocumented_debug_assert_and_silent_narrowings(self):
        src = (
            'fn f(x: usize) -> u8 {\n'
            '    debug_assert_eq !(x, 0);\n'
            '    x.to_le_bytes( )[0]\n'
            '}\n'
        )
        c = counts.measure_files({"src/x.rs": src})
        self.assertEqual(c["debug_asserts"], 1)
        self.assertEqual(c["undocumented_debug_asserts"], 1)
        self.assertEqual(c["silent_narrowings"], 1)
        clean = counts.measure_files({"src/x.rs": "fn f() {}\n"})
        rose = counts.check_counts(clean, c)
        self.assertTrue(any(r.startswith("undocumented_debug_asserts:") for r in rose), rose)
        self.assertTrue(any(r.startswith("silent_narrowings:") for r in rose), rose)
        # Documented `// Debug-only:` debug_assert! is reported for visibility
        # without tripping an arbitrary raw count ceiling.
        doc_src = (
            'fn g(x: usize) {\n'
            '    // Debug-only: caller asserted in release.\n'
            '    debug_assert_eq!(x, 0);\n'
            '}\n'
        )
        c_doc = counts.measure_files({"src/g.rs": doc_src})
        self.assertEqual(c_doc["debug_asserts"], 1)
        self.assertEqual(c_doc["undocumented_debug_asserts"], 0)
        self.assertEqual(counts.check_counts(clean, c_doc), [])

    def test_ignores_cfg_test_items_and_mods_but_checks_cfg_not_test(self):
        src = (
            '#[cfg(test)]\n'
            'mod t { fn x() { debug_assert!(true); } }\n'
            '#[cfg(test)]\n'
            'fn test_helper() { debug_assert!(true); }\n'
            '#[cfg(test)] const ONE_LINE: u8 = 1;\n'
            '#[cfg(not(test))]\n'
            'mod prod { fn y() { debug_assert!(true); } }\n'
            'fn after_closure(x: usize) -> u8 {\n'
            '    #[cfg(test)]\n'
            '    NOTED.with(|n| { n.set(1); });\n'
            '    debug_assert\n'
            '        !(x == 0);\n'
            '    x.to_le_bytes()[0]\n'
            '}\n'
        )
        c = counts.measure_files({"src/x.rs": src})
        self.assertEqual(c["debug_asserts"], 2)
        self.assertEqual(c["undocumented_debug_asserts"], 2)
        self.assertEqual(c["silent_narrowings"], 1)


if __name__ == "__main__":
    unittest.main()
