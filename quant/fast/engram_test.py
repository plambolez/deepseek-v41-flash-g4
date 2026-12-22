"""Check the packed rank index against scalar normalized n-gram lookups."""
import unittest

import numpy as np

from engram import select


class RankTest(unittest.TestCase):
    def test_both_layers_with_padding_and_repeated_rows(self):
        mult = [2**63+3, 17, 7, 11, 5, 2**63+1, 29, 37]
        params = {"ple.layer_multipliers": mult, "ple.head_vocab_sizes": [103]*48,
                  "ple.head_offsets": [103*i for i in range(48)]}
        # First two documents take priority. There are exactly three n-grams
        # of the repeated normalized token with the three leading pads.
        v = np.array([3, 3, 3, 5, 3, 3, 3, 5, 3, 3, 3, 9], dtype="uint64")
        ids, ranks = select(v, np.array([0, 4, 8, 12]), params, 48)
        self.assertTrue(np.all(ids[1:] > ids[:-1]))
        self.assertEqual(sorted(ranks), list(range(48)))
        # Every n-gram contributes 8 heads from each of the 2 layers.
        expected = []
        for j in range(1, 4):
            group = []
            for layer in (0, 1):
                key = 5 * mult[layer*4]
                for i in range(1, j+1):
                    key ^= 3 * mult[layer*4+i]
                offset = layer*24 + (j-1)*8
                group.extend((key % 2**64) % 103 + 103*(offset+i) for i in range(8))
            expected.extend(group)
        self.assertEqual(ids[np.argsort(ranks)].tolist(), expected)
        with self.assertRaises(ValueError):
            select(v, np.array([0, 4, 8, 12]), params, 256)


if __name__ == "__main__":
    unittest.main()
