"""
Test suite for the TextDetector class in text_detection.ocr module.
This module tests the functionality of the text detection methods.

"""

import unittest
from unittest.mock import patch, MagicMock
import sys
import os
# Adjust the path to include the src directory to avoid import headache
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from text_detection.ocr import TextDetector

class TestTextDetector(unittest.TestCase):
    """
    Unit tests for the TextDetector class in text_detection.ocr module.
    This module tests the functionality of the text detection methods.  
    """
    def setUp(self):
        keyfile = "path/to/your/key-file.json"
        self.detector = TextDetector(keyfile)
    
    # @patch('text_detection.ocr.TextDetector.detect_text')
    # def test_detect_text(self, mock_detect_text):
    #     mock_detect_text.return_value = ["Sample text"]
    #     image = MagicMock()
    #     result = self.detector.detect_text(image)
    #     self.assertEqual(result, ["Sample text"])
    #     mock_detect_text.assert_called_once_with(image)

    def test_detect_text(self):
        """
        Test the detect_text method.
        """
        image_path = "../_assets/blackboard.jpg"
        result = self.detector.detect_text(image_path)

        # Print result
        print(f"Detected text: {result}")
        for text in result:
            print(f"bounding_poly: {text.bounding_poly.vertices[0]}")
            print(f"Description: {text.description}")

        # Check result
        self.assertTrue(len(result) > 0)

    def tearDown(self):
        return super().tearDown()
    
if __name__ == '__main__':
    unittest.main()
