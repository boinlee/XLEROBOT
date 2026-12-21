"""Small synthetic fixtures. No cameras, weights or robot required."""
import unittest
import numpy as np
from train_labeled_act import CATEGORIES, OBJECT_SIZE, encode_objects


class EncodingTests(unittest.TestCase):
    def test_absent_objects(self):
        for task, names in CATEGORIES.items():
            masks = {name: np.zeros((48,64), np.uint8) for name in names}
            result = encode_objects(task, masks, dict.fromkeys(names))
            self.assertEqual(result.shape, (len(names)*OBJECT_SIZE,))
            self.assertFalse(result.any())

    def test_visible(self):
        mask = np.zeros((48,64),np.uint8)
        mask[12:36,16:48] = 255
        values = encode_objects("cloth_picking", {"cleaning_cloth":mask},
                                {"cleaning_cloth":(16,12,32,24)})
        np.testing.assert_allclose(values[:5], [1,.25,.25,.5,.5])
        self.assertAlmostEqual(float(values[5:].mean()), .25, places=5)

    def test_disagreement(self):
        with self.assertRaises(ValueError):
            encode_objects("cloth_picking", {"cleaning_cloth":np.zeros((4,4))},
                           {"cleaning_cloth":(0,0,1,1)})
