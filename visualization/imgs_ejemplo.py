import os
from PIL import Image
import cv2
import numpy as np

datasetDir = "/home/arvc/Marcos/INVESTIGACION/0_DATASETS/DEPTH_COLD/"

imageDir = f"{datasetDir}/FR_A/Train/1PO-A/t1152904724.901630_x-8.646782_y3.015025_a3.102355.jpeg"

image = Image.open(imageDir)
image = np.array(image).astype(np.uint8)
image = cv2.equalizeHist(image)
image = Image.fromarray(cv2.applyColorMap(image, cv2.COLORMAP_JET).astype(np.uint8))

image.save("ejemplo_color_eq_hist_COLD.png")