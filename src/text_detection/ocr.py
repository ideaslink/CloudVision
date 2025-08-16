"""
Text detection
This module provides functionality for Optical Character Recognition (OCR) using Google Cloud Vision API.

"""

from google.cloud import vision
import matplotlib.pyplot as plt

class TextDetector:
    """
    A class to perform text detection using Google Cloud Vision API.
    """
    
    def __init__(self, credentials_path):
        """
        Initializes the TextDetector with Google Cloud Vision API credentials.
        
        :param credentials_path: Path to the Google Cloud service account key file.
        """
        self.client = vision.ImageAnnotatorClient.from_service_account_file(credentials_path)

    def detect_text(self, image_path):
        """
        Detects text in an image using Google Cloud Vision API.
        
        :param image_path: Path to the image file.
        :return: List of detected text annotations.
        """
        with open(image_path, 'rb') as image_file:
            content = image_file.read()
        
        image = vision.Image(content=content)

        # Perform text detection
        response = self.client.text_detection(image=image)
        
        if response.error.message:
            raise Exception(f"Error during text detection: {response.error.message}")
        
        result = response.text_annotations

        # plot bounding boxes
        plt.imshow(plt.imread(image_path))
        ax = plt.gca()
        for text in result:
            vertices = text.bounding_poly.vertices
            # Create a rectangle for each detected text
            rect = plt.Rectangle((vertices[0].x, vertices[0].y),
                                 vertices[2].x - vertices[0].x,
                                 vertices[2].y - vertices[0].y,
                                 linewidth=2, edgecolor='cyan', facecolor='none')
            ax.add_patch(rect)
            # print text description
            plt.annotate(text.description, xy=(vertices[0].x, vertices[0].y), color='cyan')
        plt.axis('off')
        plt.show()

        # for text in result:
        #     print(f"bounding_poly: {text.bounding_poly.vertices[0]}")
        #     print(f"Description: {text.description}")

        return result