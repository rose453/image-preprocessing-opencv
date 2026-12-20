import cv2
import imutils
import numpy as np
from matplotlib import pyplot as plt

plt.figure(figsize=(15, 10))

# 1. Original and Resized
img = cv2.imread('photo.jpeg')
res = imutils.resize(img, width=500, height=500)

plt.subplot(3, 4, 1), plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title('OriginalImage.jpeg'), plt.xticks([]), plt.yticks([])

plt.subplot(3, 4, 2), plt.imshow(cv2.cvtColor(res, cv2.COLOR_BGR2RGB))
plt.title('ResizedImage.jpeg'), plt.xticks([]), plt.yticks([])

# 2. Grayscale and Gaussian Blurs
grayimg = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
plt.subplot(3, 4, 3), plt.imshow(grayimg, cmap='gray')
plt.title('Gray'), plt.xticks([]), plt.yticks([])

gaussianImg = cv2.GaussianBlur(img, (41, 41), 0)
gaussianImg1 = cv2.GaussianBlur(img, (21, 21), 0)

plt.subplot(3, 4, 4), plt.imshow(cv2.cvtColor(gaussianImg, cv2.COLOR_BGR2RGB))
plt.title('gaussianImg'), plt.xticks([]), plt.yticks([])

plt.subplot(3, 4, 5), plt.imshow(cv2.cvtColor(gaussianImg1, cv2.COLOR_BGR2RGB))
plt.title('gaussianImg1'), plt.xticks([]), plt.yticks([])

# 3. Thresholding
img = cv2.imread('photo.jpeg', cv2.IMREAD_GRAYSCALE)
_, th_binary = cv2.threshold(img, 108, 255, cv2.THRESH_BINARY)
_, th_binary_inv = cv2.threshold(img, 108, 255, cv2.THRESH_BINARY_INV)
_, th_trunc = cv2.threshold(img, 108, 255, cv2.THRESH_TRUNC)
_, th_tozero = cv2.threshold(img, 108, 255, cv2.THRESH_TOZERO)
_, th_tozero_inv = cv2.threshold(img, 108, 255, cv2.THRESH_TOZERO_INV)

plt.subplot(3, 4, 6), plt.imshow(th_binary, cmap='gray')
plt.title('binary'), plt.xticks([]), plt.yticks([])

plt.subplot(3, 4, 7), plt.imshow(th_binary_inv, cmap='gray')
plt.title('binary inverse'), plt.xticks([]), plt.yticks([])

plt.subplot(3, 4, 8), plt.imshow(th_trunc, cmap='gray')
plt.title('trunc'), plt.xticks([]), plt.yticks([])

plt.subplot(3, 4, 9), plt.imshow(th_tozero, cmap='gray')
plt.title('To zero'), plt.xticks([]), plt.yticks([])

plt.subplot(3, 4, 10), plt.imshow(th_tozero_inv, cmap='gray')
plt.title('To zero inverse'), plt.xticks([]), plt.yticks([])

# 4. Canny Edge Detection
img = cv2.imread('photo.jpeg', 0)
minthersh = 100
maxthersh = 200
edges = cv2.Canny(img, minthersh, maxthersh)

plt.subplot(3, 4, 11), plt.imshow(edges, cmap='gray')
plt.title('Edge image'), plt.xticks([]), plt.yticks([])

plt.tight_layout()
plt.show()
