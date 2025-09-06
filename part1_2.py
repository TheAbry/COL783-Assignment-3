import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
import cv2
from helper import *

def scale_block(block):
    min_val = np.min(block)
    max_val = np.max(block)
    
    if max_val - min_val == 0:
        return np.zeros_like(block)  
    
    scaled_block = 255 * (block - min_val) / (max_val - min_val)
    return scaled_block

def scale_haar_transform_image(transformed_image, levels):
    rows, cols = transformed_image.shape
    scaled_image = np.copy(transformed_image)

    half_rows = rows // (2**levels)
    half_cols = cols // (2**levels)
    approximation_block = transformed_image[:half_rows, :half_cols]
    scaled_image[:half_rows, :half_cols] = scale_block(approximation_block)

    for level in range(levels):
        half_rows = rows // (2**(level + 1))
        half_cols = cols // (2**(level + 1))

        horizontal_block = transformed_image[:half_rows, half_cols:2 * half_cols]
        scaled_image[:half_rows, half_cols:2 * half_cols] = scale_block(horizontal_block)
        
        vertical_block = transformed_image[half_rows:2 * half_rows, :half_cols]
        scaled_image[half_rows:2 * half_rows, :half_cols] = scale_block(vertical_block)
        
        diagonal_block = transformed_image[half_rows:2 * half_rows, half_cols:2 * half_cols]
        scaled_image[half_rows:2 * half_rows, half_cols:2 * half_cols] = scale_block(diagonal_block)

    return scaled_image

def haar_1d(x):
    n = len(x)
    s = np.sqrt(2.0)
    y = np.zeros(n)
    k = 1
    while k * 2 <= n:
        k *= 2
    while k > 1:
        k //= 2
        for i in range(k):
            y[i] = (x[2 * i] + x[2 * i + 1]) / s
            y[i + k] = (x[2 * i] - x[2 * i + 1]) / s
        x[:2 * k] = y[:2 * k]
    return x

def haar_2d(img, levels):
    s = np.sqrt(2.0)
    u = np.copy(img).astype(np.float64)
    v = np.copy(u)
    m, n = u.shape
    print(m,n)

    for level in range(1, levels+1):
        m_half = m // (2**level)
        n_half = n // (2**level)

         # Transform rows first (horizontal details)
        for i in range(2 * m_half):
            for j in range(n_half):
                v[i, j] = (u[i, 2 * j] + u[i, 2 * j + 1]) / s
                v[i, j + n_half] = (u[i, 2 * j] - u[i, 2 * j + 1]) / s
        u = v.copy()

        # Transform columns next (vertical details)
        for j in range(2 * n_half):
            for i in range(m_half):
                v[i, j] = (u[2 * i, j] + u[2 * i + 1, j]) / s
                v[i + m_half, j] = (u[2 * i, j] - u[2 * i + 1, j]) / s
        u = v.copy()


    for i in range(1,levels+1):
        m_half = m // (2**i)
        n_half = n // (2**i)

        x = u[:m_half, n_half:2*n_half].copy()
        y = u[m_half:2*m_half, :n_half].copy()

        u[:m_half, n_half:2*n_half] = y
        u[m_half:2*m_half, :n_half] = x


    return u

def haar_2d_inverse(u, levels):
    s = np.sqrt(2.0)
    v = np.copy(u).astype(np.float64)
    m, n = u.shape


    for level in range(levels, 0, -1):
        m_half = m // (2**level)
        n_half = n // (2**level)

        x = u[:m_half, n_half:2*n_half].copy()
        y = u[m_half:2*m_half, :n_half].copy()

        u[:m_half, n_half:2*n_half] = y
        u[m_half:2*m_half, :n_half] = x

        # Transform rows (undo horizontal details)
        for i in range(2 * m_half):
            for j in range(n_half):
                v[i, 2 * j] = (u[i, j] + u[i, j + n_half]) / s
                v[i, 2 * j + 1] = (u[i, j] - u[i, j + n_half]) / s
        u = v.copy()

        # Transform columns (undo vertical details)
        for j in range(2 * n_half):
            for i in range(m_half):
                v[2 * i, j] = (u[i, j] + u[i + m_half, j]) / s
                v[2 * i + 1, j] = (u[i, j] - u[i + m_half, j]) / s
        u = v.copy()

    return u


def create_zone_plate(size=256):
    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2) 
    zone_plate = 255 * (0.5 + 0.5 * np.sin(50 * np.pi * R**2))
    return zone_plate


def plot_detail_coefficients(transformed_image, levels):
    rows, cols = transformed_image.shape

    half_rows = rows // (2**levels)
    half_cols = cols // (2**levels)
    approximation = transformed_image[:half_rows, :half_cols]
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.imshow(approximation, cmap='gray')
    plt.title(f'Approximation Coefficients')

    for level in range(levels):
        half_rows = rows // (2**(level + 1))
        half_cols = cols // (2**(level + 1))

        # Horizontal (top-right)
        horizontal = transformed_image[:half_rows, half_cols:2 * half_cols]
        
        # Vertical (bottom-left)
        vertical = transformed_image[half_rows:2 * half_rows, :half_cols]
        
        # Diagonal (bottom-right)
        diagonal = transformed_image[half_rows:2 * half_rows, half_cols:2 * half_cols]

        plt.figure(figsize=(12, 8))

        plt.subplot(2, 2, 1)
        plt.imshow(horizontal, cmap='gray')
        plt.title(f'Level {level+1} Horizontal Detail Coefficients')

        plt.subplot(2, 2, 2)
        plt.imshow(vertical, cmap='gray')
        plt.title(f'Level {level+1} Vertical Detail Coefficients')

        plt.subplot(2, 2, 3)
        plt.imshow(diagonal, cmap='gray')
        plt.title(f'Level {level+1} Diagonal Detail Coefficients')

        plt.show()


zone_plate_image = create_zone_plate(size=512)

cv2.imshow('zone_plate_image', quantize(zone_plate_image))
cv2.waitKey(0)
cv2.imwrite('zonal_plate_image.png', quantize(zone_plate_image))

# plt.imshow(zone_plate_image, cmap='gray')
# plt.title('Zone Plate Image')
# plt.show()

levels = 5

for levels in range(1, 6):
    transformed_image = haar_2d(zone_plate_image, levels)
    scaled_transform_image = scale_haar_transform_image(transformed_image, levels)
    cv2.imwrite(f'Level_{levels}_transformed_image_zonal.png', quantize(scaled_transform_image))
    reconstructed_image = haar_2d_inverse(transformed_image.copy(), levels)
    reconstructed_image = quantize(reconstructed_image)

transformed_image = haar_2d(zone_plate_image, levels)
scaled_transform_image = scale_haar_transform_image(transformed_image, levels)

cv2.imshow('transformed_image', quantize(scaled_transform_image))

plot_detail_coefficients(transformed_image, levels)

reconstructed_image = haar_2d_inverse(transformed_image.copy(), levels)
reconstructed_image = quantize(reconstructed_image)
cv2.imshow('reconstructed_image', reconstructed_image)
cv2.waitKey(0)

def add_gaussian_noise(image, mean=0, variance=0.01):
    image1 = image.copy()
    noise = np.random.normal(mean, np.sqrt(variance), image1.shape)
    # noisy_image = np.clip(image1 + noise, 0, 255)
    noisy_image = image1 + noise
    return noisy_image, noise

def part_b(test_image, noise_variance, dwt_levels):
    noisy_image, noise = add_gaussian_noise(test_image, variance=noise_variance)
    

    cv2.imwrite('gaussian noise.png', quantize(noisy_image))
    cv2.imwrite('Original_image.png', quantize(test_image))
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(test_image, cmap='gray')
    plt.title('Original Image')

    plt.subplot(1, 3, 2)
    plt.imshow(noisy_image, cmap='gray')
    plt.title('Noisy Image')

    plt.subplot(1, 3, 3)
    plt.imshow(noise, cmap='gray')
    plt.title('Noise')

    plt.show()



    dwt_original = haar_2d(test_image, dwt_levels)
    dwt_noisy = haar_2d(noisy_image, dwt_levels)
    
    cv2.imwrite('original_image_dwt.png', quantize(scale_haar_transform_image(dwt_original, dwt_levels)))
    cv2.imwrite('noisy_image_dwt.png', quantize(scale_haar_transform_image(dwt_noisy, dwt_levels)))



    # difference in the transform domain
    noise_in_transform = dwt_noisy - dwt_original

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 2, 1)
    plt.hist(noise_in_transform.ravel(), bins=1000, density=True, alpha=0.6, color='g')
    mu, std = norm.fit(noise_in_transform.ravel())
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 200)
    p = norm.pdf(x, mu, std)
    plt.plot(x, p, 'k', linewidth=2)
    title = f"Histogram of Noise in DWT Domain\nMean = {mu:.2f}, Std Dev = {std:.2f}"
    plt.title(title)

    plt.subplot(1, 2, 2)
    plt.hist(noise.ravel(), bins=1000, density=True, alpha=0.6, color='g')
    mu, std = norm.fit(noise.ravel())
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 200)
    p = norm.pdf(x, mu, std)
    plt.plot(x, p, 'k', linewidth=2)
    title = f"Histogram of Noise in Spatial Domain\nMean = {mu:.2f}, Std Dev = {std:.2f}"
    plt.title(title)

    plt.show()
    
    return noise_in_transform, mu, std

landscape_image = cv2.imread('cropped_landscape.png', cv2.IMREAD_GRAYSCALE)

noise_variance = 900
dwt_levels = 2
noise_in_transform, mu, std = part_b(landscape_image, noise_variance, dwt_levels)

print(mu, std)


def hard_thresholding(d, t):
    return np.where(np.abs(d) < t, 0, d)

def soft_thresholding(d, t):
    return np.sign(d) * np.maximum(np.abs(d) - t, 0)


def apply_thresholding(transformed_image, t, method='hard'):
    thresholded_image = np.copy(transformed_image)

    

    if method == 'hard':
        thresholded_image = hard_thresholding(thresholded_image, t)
    elif method == 'soft':
        thresholded_image = soft_thresholding(thresholded_image, t)

    return thresholded_image

def calculate_mse(original_image, reconstructed_image):
    return np.mean((original_image - reconstructed_image) ** 2)

def thresholding_and_mse(original_image, noisy_image, levels, threshold_values, iterations=1):
    mse_hard_avg = []
    mse_hard_min = []
    mse_hard_max = []
    
    mse_soft_avg = []
    mse_soft_min = []
    mse_soft_max = []

    for t in threshold_values:
        mse_hard_list = []
        mse_soft_list = []
        
        for _ in range(iterations):
            transformed_image = haar_2d(noisy_image, levels)
            # Hard thresholding
            hard_thresholded_image = apply_thresholding(transformed_image, t, method='hard')
            reconstructed_hard = haar_2d_inverse(hard_thresholded_image.copy(), levels)
            mse_hard_list.append(calculate_mse(original_image, reconstructed_hard))

            # Soft thresholding
            transformed_image = haar_2d(noisy_image, levels)
            soft_thresholded_image = apply_thresholding(transformed_image, t, method='soft')
            reconstructed_soft = haar_2d_inverse(soft_thresholded_image.copy(), levels)
            mse_soft_list.append(calculate_mse(original_image, reconstructed_soft))
        
        # Store average, min, and max MSE for both hard and soft thresholding
        mse_hard_avg.append(np.mean(mse_hard_list))
        mse_hard_min.append(np.min(mse_hard_list))
        mse_hard_max.append(np.max(mse_hard_list))
        
        mse_soft_avg.append(np.mean(mse_soft_list))
        mse_soft_min.append(np.min(mse_soft_list))
        mse_soft_max.append(np.max(mse_soft_list))

    return (mse_hard_avg, mse_hard_min, mse_hard_max), (mse_soft_avg, mse_soft_min, mse_soft_max)


levels = 2
# threshold_values = np.arange(0, 101, 2)
threshold_values = np.linspace(0, 256, 256)
iterations = 1
variance = 400


noisy_image, noise = add_gaussian_noise(landscape_image, variance = variance)

cv2.imwrite('noisy_image_c.png', quantize(noisy_image))

plt.imshow(noisy_image, cmap='gray')
plt.title('Noisy Image')
plt.show()

(mse_hard_avg, mse_hard_min, mse_hard_max), (mse_soft_avg, mse_soft_min, mse_soft_max) = thresholding_and_mse(landscape_image, noisy_image, levels, threshold_values, iterations)

plt.figure(figsize=(10, 5))
plt.errorbar(threshold_values, mse_hard_avg, yerr=[np.subtract(mse_hard_avg, mse_hard_min), np.subtract(mse_hard_max, mse_hard_avg)], label='Hard Thresholding MSE', marker='o', capsize=5)

# Plot MSE for Soft Thresholding
plt.errorbar(threshold_values, mse_soft_avg, yerr=[np.subtract(mse_soft_avg, mse_soft_min), np.subtract(mse_soft_max, mse_soft_avg)], label='Soft Thresholding MSE', marker='o', capsize=5)

# Labels and plot details
plt.xlabel('Threshold Value')
plt.ylabel('Mean Squared Error (MSE)')
plt.title('MSE vs. Threshold Value for Hard and Soft Thresholding (10 Iterations)')
plt.legend()
plt.grid(True)
plt.savefig('MSE_vs_Threshold.png')

best_threshold_hard = threshold_values[np.argmin(mse_hard_avg)]
best_threshold_soft = threshold_values[np.argmin(mse_soft_avg)]

transformed_image = haar_2d(noisy_image, levels)

hard_thresholded_image = apply_thresholding(transformed_image, best_threshold_hard, method='hard')
soft_thresholded_image = apply_thresholding(transformed_image, best_threshold_soft, method='soft')

reconstructed_hard = haar_2d_inverse(hard_thresholded_image.copy(), levels)
reconstructed_soft = haar_2d_inverse(soft_thresholded_image.copy(), levels)



cv2.imwrite(f'reconstructed_hard_{best_threshold_hard}.png', quantize(reconstructed_hard))

cv2.imwrite(f'reconstructed_soft_{best_threshold_soft}.png', quantize(reconstructed_soft))


plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(reconstructed_hard, cmap='gray')
plt.title(f'Reconstructed Image (Hard Thresholding, t={best_threshold_hard:.2f})')

plt.subplot(1, 2, 2)
plt.imshow(reconstructed_soft, cmap='gray')
plt.title(f'Reconstructed Image (Soft Thresholding, t={best_threshold_soft:.2f})')

plt.show()


