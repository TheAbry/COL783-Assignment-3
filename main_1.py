import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from helper import *

img = cv.imread('landscape.png', cv.IMREAD_GRAYSCALE)
M, N = img.shape
cv.imshow('Image', img)
cv.waitKey(0)

my_dct = my_dct_2d(img)
true_dct = dct_2d(img)

# np.savetxt('dct.txt', my_dct, fmt='%s')
# np.savetxt('scipydct.txt', true_dct, fmt='%s')
comp = np.isclose(my_dct, true_dct, atol=1e-5) * 255

cv.imshow('DCT Comparison', comp.astype(np.uint8))
cv.imwrite('dct_comparison.png', comp)
print(f'Correct DCT samples(within 1e-5 error): {100 * (np.sum(comp) // 255) / (M * N)}%')
cv.waitKey(0)

my_idct = my_idct_2d(true_dct)
true_idct = idct_2d(true_dct)

# np.savetxt('idct.txt', my_idct, fmt='%s')
# np.savetxt('scipyidct.txt', true_idct, fmt='%s')
comp = np.isclose(my_idct, true_idct, atol=1e-5) * 255

cv.imshow('IDCT Comparison', comp.astype(np.uint8))
cv.imshow('IDCT Result', quantize(my_idct))
cv.imwrite('idct_comparison.png', comp)
print(f'Correct IDCT samples(within 1e-5 error): {100 * (np.sum(comp) // 255) / (M * N)}%')
cv.waitKey(0)

# now we can use dct_2d and idct_2d functions
f = img
t = dct_2d(f)

plt.figure(figsize=(10,6))
plt.title('Histogram of image')
plt.bar(range(256), img_hist(f), color='blue', edgecolor='black', alpha=0.7)
plt.show()

plt.figure(figsize=(10,6))
plt.title('Histogram of scaled DCT')
plt.bar(range(256), img_hist(t), color='blue', edgecolor='black', alpha=0.7)
plt.show()

def getTopK(img, frac=1/16):
    flat = np.ravel(img)
    topK = int(len(flat) * frac)
    threshold_value = np.partition(flat, -topK)[-topK]
    retained_image = np.where(np.abs(img) >= threshold_value, img, 0)
    return retained_image

top_filtered_t = getTopK(t)
dct_compressed_f = quantize(idct_2d(top_filtered_t))
cv.imshow('DCT Compression', dct_compressed_f)
cv.imwrite('compression_dct.png', dct_compressed_f)
cv.waitKey(0)

print(f'MSE of image obtained by keeping top 1/16th of DCT: {np.mean((f - idct_2d(top_filtered_t))**2)}')
print(f'1/MN times sum of squares of deleted coefficients: {np.mean(np.where((t != 0) & (top_filtered_t == 0), t, 0) ** 2)}')

blocks = [dct_2d(block) for block in get_blocks(f)]
blocks_1 = [idct_2d(getTopK(block)) for block in blocks]
blocks_2 = [idct_2d(block) for block in get_blocks(getTopK(reconstruct_image(f.shape, blocks)))]
dct_block_compressed_f_1 = quantize(reconstruct_image(f.shape, blocks_1))
dct_block_compressed_f_2 = quantize(reconstruct_image(f.shape, blocks_2))
cv.imshow('Local Block DCT Compression', dct_block_compressed_f_1)
cv.imwrite('local_block_compression_dct.png', dct_block_compressed_f_1)
cv.waitKey(0)
cv.imshow('Global Block DCT Compression', dct_block_compressed_f_2)
cv.imwrite('global_block_compression_dct.png', dct_block_compressed_f_2)
cv.waitKey(0)

print(f'MSE of image obtained by keeping top 1/16th of DCT per block: {np.mean((f - reconstruct_image(f.shape, blocks_1))**2)}')
print(f'MSE of image obtained by keeping top 1/16th of DCT across all blocks: {np.mean((f - reconstruct_image(f.shape, blocks_2))**2)}')

cv.destroyAllWindows()