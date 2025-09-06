import numpy as np
import scipy.fft as spf

def img_hist(img, buckets=256, L=None):
    if L is None:
        L = np.append(np.linspace(np.min(img), np.max(img), buckets), np.max(img) + 1)
    
    return np.array([np.sum((img >= L[i]) & (img < L[i+1])) for i in range(len(L) - 1)])

def quantize(img):
    return np.clip(np.round(img), 0, 255).astype(np.uint8)

def my_dct_1d(img):
    og = img.shape
    img = img.reshape(1, -1)
    img = img.astype(np.float64)
    M = img.shape[1]

    extended_img = np.concatenate([img, img[:,::-1]],axis=1)
    fft_img = np.fft.fft(extended_img)
    dct_img = fft_img[:,:M]

    dct_img[0][0] *= 1 / np.sqrt(2)
    dct_img *= 1 / np.sqrt(2 * M)
    row_shift = np.exp(-1j * np.pi * np.arange(M) / (2 * M)).reshape(1, -1)
    dct_img *= row_shift

    return np.real(dct_img.reshape(og))

def my_dct_2d(img):
    dct_rows = np.apply_along_axis(my_dct_1d, axis=1, arr=img)
    dct_2d = np.apply_along_axis(my_dct_1d, axis=0, arr=dct_rows)
    
    return dct_2d

def my_idct_1d(img):
    og = img.shape
    img = img.reshape(1, -1)
    img = img.astype(np.complex128)
    M = img.shape[1]

    row_shift = np.exp(1j * np.pi * np.arange(M) / (2 * M)).reshape(1, -1)
    img *= row_shift
    img[0][0] *= np.sqrt(2)
    img *= np.sqrt(2 * M)

    extended_img = np.concatenate((img, np.array([[0]]), np.conj(img[:, :0:-1])), axis=1)
    fft_img = np.fft.ifft(extended_img)
    idct_img = fft_img[:,:M]

    return np.real(idct_img.reshape(og))

def my_idct_2d(img):
    idct_rows = np.apply_along_axis(my_idct_1d, axis=1, arr=img)
    idct_2d = np.apply_along_axis(my_idct_1d, axis=0, arr=idct_rows)
    
    return idct_2d

def dct_2d(img):
    return spf.dct(spf.dct(img, type=2, norm='ortho', axis=0), type=2, norm='ortho', axis=1)

def idct_2d(dct_img):
    return spf.idct(spf.idct(dct_img, type=2, norm='ortho', axis=0), type=2, norm='ortho', axis=1)

def get_blocks(img, b=16):
    blocks = []
    M, N = img.shape
    for i in range(0, M, b):
        for j in range(0, N, b):
            block = img[i:i+b, j:j+b].copy()
            blocks.append(block)
    return blocks

def reconstruct_image(shape, blocks):
    ret = np.zeros(shape, dtype=np.float64)
    M, N = shape
    b = blocks[0].shape[0]

    for i in range(0, M, b):
        for j in range(0, N, b):
            ret[i:i+b, j:j+b] = blocks[(i * N // b + j) // b]
    return ret
