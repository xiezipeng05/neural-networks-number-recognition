import numpy as np
import matplotlib.pyplot as plt
import struct
import random
import os
from tqdm import tqdm

DATA_PATH = 'data'
PARAMETER_PATH = "data/weights_bias_parameter.npz"
ALPHA = 0.01
LEARNING_RATE = 0.00001

def readdata (filepath = DATA_PATH, datatype = "train"):
    flag = "train" if datatype == "train" else "t10k"
    
    with open(f"{filepath}/{flag}-images.idx3-ubyte", "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
        data = data.reshape(num, rows * cols)

    with open(f"{filepath}/{flag}-labels.idx1-ubyte", "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    
    return data, labels

def displaydata (data, index = None):
    pictures, labels = data
    if index is None:
        num = pictures.shape[0]
        index = random.randint(0, num - 1)
    plt.imshow(pictures[index].reshape(28, 28), cmap="gray")
    plt.title(f"Index: {index},Label: {labels[index]}")
    plt.show()

def he_init(n_in, n_out, alpha = ALPHA):
    """
    He 初始化
    n_in:  输入层神经元数
    n_out: 输出层神经元数
    a:     Leaky ReLU 的负半轴斜率（默认 0.01）
    """
    gain = np.sqrt(2.0 / (1.0 + alpha ** 2))
    return np.random.randn(n_in, n_out) * (gain / np.sqrt(n_in))

def init_parameters(parameter_path=PARAMETER_PATH):
    """加载或初始化参数"""
    if os.path.exists(parameter_path):
        print(f"加载已存在参数文件：{parameter_path}")
        data = np.load(parameter_path)
        w_1, b_1 = data["w_1"], data["b_1"]
        w_2, b_2 = data["w_2"], data["b_2"]
        w_3, b_3 = data["w_3"], data["b_3"]
    else:
        print("未检测到参数文件，进行He初始化...")
        w_1 = he_init(784, 128, alpha = ALPHA)
        b_1 = np.zeros((1, 128))
        w_2 = he_init(128, 128, alpha = ALPHA)
        b_2 = np.zeros((1, 128))
        w_3 = he_init(128, 10, alpha = ALPHA)
        b_3 = np.zeros((1, 10))
        np.savez(parameter_path, w_1=w_1, b_1=b_1, w_2=w_2, b_2=b_2, w_3=w_3, b_3=b_3)
        print(f"权重和偏置参数已保存到 {parameter_path}")
    print("w_1 均值:", np.mean(w_1))
    print("w_2 均值:", np.mean(w_2))
    return w_1, b_1, w_2, b_2, w_3, b_3

def leaky_relu(x, alpha = ALPHA):
    return np.where(x > 0, x, alpha * x)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def forward(x, w_1, b_1, w_2, b_2, w_3, b_3, return_cache=False):
    z_1 = x @ w_1 + b_1
    a_1 = leaky_relu(z_1)
    z_2 = a_1 @ w_2 + b_2
    a_2 = leaky_relu(z_2)
    z_3 = a_2 @ w_3 + b_3
    a_3 = softmax(z_3)
    if return_cache:
        return a_3, (x, z_1, a_1, z_2, a_2, z_3)
    return a_3

def one_hot(label, num_classes= 10):
    y = np.zeros((1, num_classes), dtype=np.float32)
    y[0, int(label)] = 1.0
    return y

def loss(a_3, y):
    a_3 = np.clip(a_3, 1e-10, 1 - 1e-10)
    return -np.sum(y * np.log(a_3))

def backward(a_3, label, cache, w_1, b_1, w_2, b_2, w_3, b_3, alpha = ALPHA, learning_rate = LEARNING_RATE):
    x, z_1, a_1, z_2, a_2, z_3 = cache
    y = one_hot(label, 10)
    l = loss(a_3, y)
    dl_dz3 = a_3 - y
    dl_dw3 = a_2.T @ dl_dz3
    dl_db3 = dl_dz3
    
    dl_da2 = dl_dz3 @ w_3.T
    dl_dz2 = dl_da2 * np.where(z_2 > 0, 1.0, alpha)
    dl_dw2 = a_1.T @ dl_dz2
    dl_db2 = dl_dz2

    dl_da1 = dl_dz2 @ w_2.T
    dl_dz1 = dl_da1 * np.where(z_1 > 0, 1.0, alpha)
    dl_dw1 = x.T @ dl_dz1
    dl_db1 = dl_dz1
    
    w_1 -= learning_rate * dl_dw1
    b_1 -= learning_rate * dl_db1
    w_2 -= learning_rate * dl_dw2
    b_2 -= learning_rate * dl_db2
    w_3 -= learning_rate * dl_dw3
    b_3 -= learning_rate * dl_db3
    
    return w_1, b_1, w_2, b_2, w_3, b_3

def analysis(a_3, y, cache):
    x, z_1, a_1, z_2, a_2, z_3 = cache
    pred_digit = int(np.argmax(a_3))
    # print (f"预测概率:{a_3}")
    # print (f"预测结果:{pred_digit}")
    # print (f"实际结果:{y}")
    
    if y == pred_digit:
        return True
    else :
        return False
    

class DataSets() :
    def __init__(self):
        self.parameter_path = PARAMETER_PATH
        # 原始数据
        self.train_picture, self.train_label = readdata(datatype="train")
        self.test_picture, self.test_label = readdata(datatype="test")
        # 归一化成输入层数据 [0, 1] 且为浮点数
        self.train_picture = np.asarray(self.train_picture, dtype=np.float32)
        self.train_picture = self.train_picture / 255.0
        self.test_picture = np.asarray(self.test_picture, dtype=np.float32)
        self.test_picture = self.test_picture / 255.0
        # print (self.train_picture[0])
        # print (self.train_picture[0].shape)
        # 权重、偏置矩阵初始化
        self.w_1, self.b_1, self.w_2, self.b_2, self.w_3, self.b_3 = init_parameters(PARAMETER_PATH)


    def get_train_data(self):
        return (self.train_picture.copy(), self.train_label.copy())
    
    def get_test_data(self):
        return (self.test_picture.copy(), self.test_label.copy())

    def get_parameters(self):
        return self.w_1.copy(), self.b_1.copy(), self.w_2.copy(), self.b_2.copy(), self.w_3.copy(), self.b_3.copy()
    
    def save_parameters(self):
        np.savez(self.parameter_path, w_1=self.w_1, b_1=self.b_1, w_2=self.w_2, b_2=self.b_2, w_3=self.w_3, b_3=self.b_3)

def train():
    alpha = ALPHA
    learning_rate = LEARNING_RATE
    
    datasets = DataSets()
    num = datasets.train_picture.shape[0]
    correct = 0
    # 训练
    w_1, b_1, w_2, b_2, w_3, b_3 = datasets.get_parameters()
    for i in tqdm(range(num), desc="训练进度", total = num):
        x = datasets.train_picture[i][None, :]
        y = datasets.train_label[i]
        
        a_3, cache = forward (x, w_1, b_1, w_2, b_2, w_3, b_3, True)
        correct += 1 if analysis(a_3, y, cache) else 0
        if (i+1) % 1000 == 0:
            print(f"步 {i+1}: 累计准确率={correct*100.0/(i+1):.2f}%")
        w_1, b_1, w_2, b_2, w_3, b_3 = backward(a_3, y, cache, w_1, b_1, w_2, b_2, w_3, b_3, alpha, learning_rate)
        
        
        # print("w_1 与 datasets.w_1 是否共享内存：",
        # np.shares_memory(w_1, datasets.w_1))
        # print("id(w_1)=", id(w_1), " id(datasets.w_1)=", id(datasets.w_1))
        # if i == 2:
        #     break
        
    datasets.w_1 = w_1
    datasets.b_1 = b_1
    datasets.w_2 = w_2
    datasets.b_2 = b_2
    datasets.w_3 = w_3
    datasets.b_3 = b_3
    datasets.save_parameters()
    print (f"训练完毕")

def test():
    alpha = ALPHA
    learning_rate = LEARNING_RATE
    
    datasets = DataSets()
    num = datasets.test_picture.shape[0]
    correct = 0
    # 训练
    w_1, b_1, w_2, b_2, w_3, b_3 = datasets.get_parameters()
    for i in tqdm(range(num), desc="测试进度", total = num):
        x = datasets.test_picture[i][None, :]
        y = datasets.test_label[i]
        
        a_3, cache = forward (x, w_1, b_1, w_2, b_2, w_3, b_3, True)
        correct += 1 if analysis(a_3, y, cache) else 0
        w_1, b_1, w_2, b_2, w_3, b_3 = backward(a_3, y, cache, w_1, b_1, w_2, b_2, w_3, b_3, alpha, learning_rate)
        
    print (f"测试完毕，本次测试准确率为{correct*100.0/(i+1):.2f}%")

def main():
    # train()
    test()
        
if __name__ == "__main__" :
    main()
    
    