"""Check the adapter permutations against the GDN activation layout of the base GGUF."""

import unittest

import numpy as np

from convert_looped_qwen_to_gguf import ggml_head_order


class TestLoopedQwenConversion(unittest.TestCase):
    def test_gdn_head_order(self):
        # ggml_repeat tiles the 16 key heads three times. Each output head must
        # select its corresponding row from the training layout which groups by key.
        grouped = np.array([key * 3 + repeat for repeat in range(3) for key in range(16)])
        channels = (128 * grouped[:, None] + np.arange(128)).ravel()
        rows = np.arange(10240 * 2).reshape(10240, 2)
        for prefix in ("core_steps.0.layer.", "coda.0."):
            def convert(proj, data):
                return ggml_head_order(prefix + "linear_attn." + proj, data)

            qkv = convert("in_proj_qkv.lora_b", rows)
            np.testing.assert_array_equal(qkv[:4096], rows[:4096])
            np.testing.assert_array_equal(qkv[4096:], rows[4096 + channels])
            for proj in ("in_proj_a", "in_proj_b"):
                np.testing.assert_array_equal(convert(proj + ".lora_b", rows[:48]), rows[grouped])
            columns = rows[:6144].T
            np.testing.assert_array_equal(convert("out_proj.lora_a", columns), columns[:, channels])
            self.assertIs(convert("in_proj_qkv.lora_a", columns), columns)
            self.assertIs(convert("out_proj.lora_b", rows), rows)
