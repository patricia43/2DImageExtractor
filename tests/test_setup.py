import cv2, numpy as np

def test_opencv_works():
    img = np.zeros((10, 10, 3), np.uint8)
    assert cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).shape == (10, 10)
