import numpy as np
import cv2 as cv
import scipy.fft as spf
import matplotlib.pyplot as plt
from helper import *
import heapq
from copy import deepcopy

class HuffmanNode(object):
    def  __init__(self, symbol: str | int | float, freq: int | float, lft=None, rgt=None):
        self.symbol = symbol
        self.freq = freq
        self.left = lft
        self.right = rgt
    
    def __lt__(self, other):
        return self.freq < other.freq

class TrieNode:
    def __init__(self):
        self.children = {}
        self.end_of_word = None

class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, binary_key: str, value: str):
        node = self.root
        for bit in binary_key:
            if bit not in node.children:
                node.children[bit] = TrieNode()
            node = node.children[bit]
        node.end_of_word = value

    def decode(self, s: str):
        curr: TrieNode = self.root
        for i in range(len(s)):
            curr = curr.children[s[i]]
            if curr.end_of_word is None: continue
            else:
                return curr.end_of_word, s[i+1:]

Z_jpg = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
])

Z_const = 6 * np.ones((8, 8))

img = cv.imread('landscape.png', cv.IMREAD_GRAYSCALE)
original_size = img.shape[0] * img.shape[1]
blocks = get_blocks(img, 8)

def enc_quantization(blocks: list[np.ndarray], Z: np.ndarray):
    dct_blocks = [dct_2d(block) for block in blocks]
    q_dct_blocks = [np.round(T / Z).astype(np.int64) for T in dct_blocks]
    return q_dct_blocks

def dec_quantization(blocks: list[np.ndarray], Z: np.ndarray):
    q_dct_blocks = [Z * T_hat for T_hat in blocks]
    q_blocks = [idct_2d(block) for block in q_dct_blocks]
    return q_blocks

c_blocks = enc_quantization(blocks, Z_const)
q_blocks = enc_quantization(blocks, Z_jpg)
c_blocks_2 = enc_quantization(blocks, 3 * Z_const // 2)
q_blocks_2 = enc_quantization(blocks, 2 * Z_jpg)

print(f'Constant Matrix (6) % zeroed: {100 * np.mean([np.mean(np.where((blocks[i] != 0) & (c_blocks[i] == 0), 1, 0)) for i in range(len(blocks))])}')
print(f'JPEG Matrix % zeroed: {100 * np.mean([np.mean(np.where((blocks[i] != 0) & (q_blocks[i] == 0), 1, 0)) for i in range(len(blocks))])}')
print(f'Constant Matrix (9) % zeroed: {100 * np.mean([np.mean(np.where((blocks[i] != 0) & (c_blocks_2[i] == 0), 1, 0)) for i in range(len(blocks))])}')
print(f'JPEG Matrix * 2 % zeroed: {100 * np.mean([np.mean(np.where((blocks[i] != 0) & (q_blocks_2[i] == 0), 1, 0)) for i in range(len(blocks))])}')

c_img = reconstruct_image(img.shape, dec_quantization(c_blocks, Z_const))
q_img = reconstruct_image(img.shape, dec_quantization(q_blocks, Z_jpg))
c_img_2 = reconstruct_image(img.shape, dec_quantization(c_blocks_2, 3 * Z_const // 2))
q_img_2 = reconstruct_image(img.shape, dec_quantization(q_blocks_2, 2 * Z_jpg))

print(f'Constant Matrix (6) MSE: {np.mean((img - c_img)**2)}')
print(f'JPEG Matrix MSE: {np.mean((img - q_img)**2)}')
print(f'Constant Matrix (9) MSE: {np.mean((img - c_img_2)**2)}')
print(f'JPEG Matrix * 2 MSE: {np.mean((img - q_img_2)**2)}')

c_img = quantize(c_img)
q_img = quantize(q_img)
c_img_2 = quantize(c_img_2)
q_img_2 = quantize(q_img_2)

cv.imshow('Image', img)
cv.imshow('Constant Z matrix (6)', c_img)
cv.imshow('JPEG Z matrix', q_img)
cv.imwrite('constant_z_matrix.png', c_img)
cv.imwrite('jpeg_z_matrix.png', q_img)
cv.imshow('Constant Z matrix (9)', c_img_2)
cv.imshow('JPEG Z matrix * 2', q_img_2)
cv.imwrite('constant_z_matrix_2.png', c_img_2)
cv.imwrite('jpeg_z_matrix_2.png', q_img_2)
cv.waitKey(0)

def enc_zigzag(Z: np.ndarray):
    assert Z.shape[0] == Z.shape[1]
    n = Z.shape[0]

    mask = []
    for k in range(2*n):
        mask.extend([(k - j, j) for j in range(max(0, k - n + 1), min(k + 1, n))][::-2 * (k % 2) + 1])
    rows, cols = zip(*mask)
    return Z[np.array(rows), np.array(cols)]

def enc_zero_RLE(L: list | np.ndarray):
    ret = [L[0]]
    ct = 0
    for i in L[1:]:
        if i == 0:
            ct += 1
        else:
            ret.append(ct)
            ret.append(i)
            ct = 0
    ret.append("EOB")
    return ret

block = blocks[5232]
q_block = q_blocks[5232]
cv.imshow('Block of image', block)
cv.imwrite('img_block.png', block)
zz_block = enc_zigzag(q_block)
rle_block = enc_zero_RLE(zz_block)
print(f"Quantized coefficients of block:\n{q_block}")
print(f"Coefficients after zigzag + run-length encoding: {rle_block}")
print(f"Compression due to zigzag + run-length encoding: {original_size / sum(len(enc_zero_RLE(enc_zigzag(q_block))) for q_block in q_blocks)}")

def dec_zero_RLE(L: list | np.ndarray, n: int):
    ret = []

    for i in range(len(L)):
        if L[i] == 'EOB':
            ret.extend([0] * (n - len(ret)))
            break
        if i % 2:
            ret.extend([0] * L[i])
        else:
            ret.append(L[i])

    return ret

def dec_zigzag(L: list | np.ndarray):
    n = int(len(L) ** 0.5)
    assert n * n == len(L)

    mask = []
    for k in range(2*n):
        mask.extend([(k - j, j) for j in range(max(0, k - n + 1), min(k + 1, n))][::-2 * (k % 2) + 1])

    Z = np.zeros((n, n))
    for ind, (i, j) in enumerate(mask):
        Z[i, j] = L[ind]

    return Z

# test = np.array(
# [[1, 2, 6, 7, 15],
#  [3, 5, 8, 14, 16],
#  [4, 9, 13, 17, 22],
#  [10, 12, 18, 21, 23],
#  [11, 19, 20, 24, 25]]
# )

# test_zz = enc_zigzag(test)
# print(f"Testing zigzag encoder:\n{test_zz}")
# print(f"Testing zigzag decoder:\n{dec_zigzag(test_zz)}")

# test = [[2, 4, 0, 0, 0, 6, 0], [5, 3, 0, 0, 0, 0, 0], [2, 1, 0, 0, 9, 0, 0], [8, 2, 4, 0, 0, 6, 0]]
# test_rle = [enc_zero_RLE(block) for block in test]
# print(f"Testing RLE encoder:\n{test_rle}")
# print(f"Testing RLE decoder:\n{[dec_zero_RLE(block, 7) for block in test_rle]}")

def list_to_freq(L: list):
    return {item: L.count(item) for item in set(L)}

def get_huffman_code(D: dict):
    mh = [HuffmanNode(k, D[k]) for k in D]
    heapq.heapify(mh)

    while len(mh) > 1:
        rgt = heapq.heappop(mh)
        lft = heapq.heappop(mh)

        new_node = HuffmanNode((lft.symbol, rgt.symbol), lft.freq + rgt.freq, lft, rgt)
        heapq.heappush(mh, new_node)

    H_enc = {}
    H_dec = Trie()

    def isleaf(node: HuffmanNode): return node.left is None and node.right is None
    def rec(node: HuffmanNode, s: str = ""):
        if node is None: return
        if isleaf(node):
            H_enc[node.symbol] = s
            H_dec.insert(s, node.symbol)
        else:

            rec(node.left, s + '0')
            rec(node.right, s + '1')
    
    root = mh[0]
    rec(root, "")

    return H_enc, H_dec

def data_entropy(L: list):
    D = list_to_freq(L)
    H, _ = get_huffman_code(D)
    norm = np.sum([D[x] for x in D])
    D = {x : D[x] / norm for x in D}
    entropy = np.sum([-1 * y * np.log2(y) for y in D.values()])
    avg_len = np.sum([len(H[x]) * D[x] for x in D])
    return entropy, avg_len

def apply_huffman_code(L: list, h_map: dict):
    return ''.join(map(lambda x: h_map[x], L))

def reverse_huffman_code(s: str, h_rev: Trie):
    L = []
    st = s
    while len(st) > 0:
        sym, st = h_rev.decode(st)
        L.append(sym)
    return L

# test_freq = [1, 3, 1, 1, 2, 3, 1, 2, 1, 2]
# hmap, hrev = get_huffman_code(list_to_freq(test_freq))
# print(hmap)
# test_h_enc = apply_huffman_code(test_freq, hmap)
# print(f'Testing Huffman encoding: {test_h_enc}')
# test_h_dec = reverse_huffman_code(test_h_enc, hrev)
# print(f'Testing Huffman decoding: {test_h_dec}')

def enc_huffman(blocks: list, diff: bool = False):
    enc_blocks = deepcopy(blocks)
    
    if diff:
        for i in range(len(enc_blocks) - 1, 0, -1): enc_blocks[i][0] -= enc_blocks[i-1][0]
    e, l = data_entropy([pixel for block in enc_blocks for pixel in block])
    print(f"Data Entropy: {e}, Average Huffman Code Length: {l}")
    DC_coeffs = [block[0] for block in enc_blocks]
    run_lengths = [pixel for block in enc_blocks for pixel in block[1::2]]
    AC_coeffs = [pixel for block in enc_blocks for pixel in block[2::2]]

    H1, T1 = get_huffman_code(list_to_freq(DC_coeffs))
    H2, T2 = get_huffman_code(list_to_freq(run_lengths))
    H3, T3 = get_huffman_code(list_to_freq(AC_coeffs))

    for block in enc_blocks: 
        block[0] = H1[block[0]]
        block[1::2] = list(map(lambda x: H2[x], block[1::2]))
        block[2::2] = list(map(lambda x: H3[x], block[2::2]))
    
    return ''.join([''.join(block) for block in enc_blocks]), T1, T2, T3

def dec_huffman(bitstream: str, T_list: list[Trie], diff: bool = False):
    blocks = []

    state = 0
    T = T_list[state]

    block = []
    st = bitstream
    while len(st) > 0:
        sym, st = T.decode(st)
        block.append(sym)
        if sym == 'EOB':
            state = 0
            blocks.append(block)
            block = []
        elif state == 0 or state == 2:
            state = 1
        elif state == 1:
            state = 2
        T = T_list[state]

    if diff:
        for i in range(1, len(blocks)): blocks[i][0] += blocks[i-1][0]
                
    return blocks

# test = [[2, 0, 4, 3, 6, 'EOB'], [5, 0, 3, 'EOB'], [2, 0, 1, 2, 9, 'EOB'], [8, 0, 2, 0, 4, 2, 6, 'EOB']]
# block_enc_huffman_test, *T = enc_huffman(test)
# print(f"Testing block-wise Huffman encoding (no difference): {block_enc_huffman_test}")
# block_dec_huffman_test = dec_huffman(block_enc_huffman_test, T)
# print(f"Testing block-wise Huffman decoding (no difference): {block_dec_huffman_test}")

# block_enc_huffman_test, *T = enc_huffman(test, True)
# print(f"Testing block-wise Huffman encoding (storing difference): {block_enc_huffman_test}")
# block_dec_huffman_test = dec_huffman(block_enc_huffman_test, T, True)
# print(f"Testing block-wise Huffman decoding (storing difference): {block_dec_huffman_test}")

def enc_jpeg(img, Z, diff=False):
    blocks = get_blocks(img, 8)
    q_blocks = enc_quantization(blocks, Z)
    zigzag_blocks = [enc_zigzag(block) for block in q_blocks]
    rle_blocks = [enc_zero_RLE(block) for block in zigzag_blocks]
    bitstream, *T = enc_huffman(rle_blocks, diff)
    return bitstream, T

def dec_jpeg(bitstream, Z, T, shape, diff=False):
    rle_blocks = dec_huffman(bitstream, T, diff)
    zigzag_blocks = [dec_zero_RLE(block, 64) for block in rle_blocks]
    q_blocks = [dec_zigzag(block) for block in zigzag_blocks]
    blocks = dec_quantization(q_blocks, Z)
    return quantize(reconstruct_image(shape, blocks))

bitstream, T = enc_jpeg(img, Z_jpg)
img1 = dec_jpeg(bitstream, Z_jpg, T, img.shape)
with open('jpeg_no_diff.txt', 'w') as F: F.write(bitstream)
print(f'Storing Original DC Coeff, Compression: {8 * original_size / len(bitstream)}')

bitstream, T = enc_jpeg(img, Z_jpg, True)
img2 = dec_jpeg(bitstream, Z_jpg, T, img.shape, True)
with open('jpeg_diff.txt', 'w') as F: F.write(bitstream)
print(f'Storing Difference DC Coeff, Compression: {8 * original_size / len(bitstream)}')

cv.destroyAllWindows()