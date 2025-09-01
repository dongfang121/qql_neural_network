# 手搓神经网络代码说明文档 / Handmade Neural Network Documentation

## 项目介绍 / Project Introduction
这是一个完全基于 NumPy 从零实现的神经网络，未依赖 TensorFlow、PyTorch 等深度学习框架。代码包含神经网络的核心组件（前向传播、反向传播、激活函数、损失计算等），支持批量训练和可视化验证，主要用于解决二维数据的二分类任务。  
This is a neural network fully implemented from scratch using NumPy, without relying on deep learning frameworks like TensorFlow or PyTorch. The code includes core neural network components (forward propagation, backpropagation, activation functions, loss calculation, etc.), supports batch training and visual verification, and is mainly used for binary classification tasks on 2D data.


## 文件清单 / File List
| 文件名                | 功能说明                                  | File Name              | Function Description                                  |
|-----------------------|-------------------------------------------|------------------------|-------------------------------------------------------|
| `neural_network.py`   | 神经网络核心代码（层定义、网络训练、推理）| `neural_network.py`    | Core neural network code (layer definition, training, inference) |
| `CreatedataAndPlot.py`| 依赖文件：生成二分类测试数据 + 绘制结果图  | `CreatedataAndPlot.py` | Dependent file: Generate binary classification test data + plot result graphs |
| `README.md`           | 项目说明文档（本文件）                    | `README.md`            | Project documentation (this file)                      |


## 核心功能 / Core Features
1. **自定义网络结构**：可通过参数配置输入层、隐藏层、输出层的神经元数量  
   **Custom Network Structure**: Configure the number of neurons in input, hidden, and output layers via parameters  
2. **完整训练流程**：包含数据标准化、前向传播、损失计算、反向传播更新权重  
   **Complete Training Pipeline**: Includes data normalization, forward propagation, loss calculation, and backpropagation for weight updates  
3. **智能训练策略**：训练停滞时自动触发强制更新或随机权重重置，避免局部最优  
   **Intelligent Training Strategy**: Automatically triggers forced updates or random weight resets when training stagnates to avoid local optima  
4. **可视化验证**：训练前后自动绘制数据分类结果，直观观察模型效果  
   **Visual Verification**: Automatically plots data classification results before and after training for intuitive model performance observation  


## 环境依赖 / Environment Dependencies
运行代码前需安装以下 Python 库：  
Install the following Python libraries before running the code:  
```bash
# 核心依赖：NumPy（矩阵运算）
# Core dependency: NumPy (for matrix operations)
pip install numpy

# 可视化依赖：matplotlib（CreatedataAndPlot.py 绘图用）
# Visualization dependency: matplotlib (for plotting in CreatedataAndPlot.py)
pip install matplotlib
```


## 关键参数配置 / Key Parameter Configuration
在 `neural_network.py` 顶部可修改以下超参数，调整模型性能：  
Modify the following hyperparameters at the top of `neural_network.py` to adjust model performance:  

| 参数名              | 含义                                  | 默认值                | Parameter Name        | Description                                  | Default Value         |
|---------------------|---------------------------------------|-----------------------|-----------------------|----------------------------------------------|-----------------------|
| `BATCH_SIZE`        | 每次训练的样本数量（批次大小）        | 1000                  | `BATCH_SIZE`          | Number of samples per training batch         | 1000                  |
| `LEARNING_RATE`     | 学习率（权重更新的步长）              | 0.01                  | `LEARNING_RATE`       | Learning rate (step size for weight updates) | 0.01                  |
| `NETWORK_SHAPE`     | 网络结构（[输入层, 隐藏层1, 隐藏层2, ..., 输出层]） | [2, 100, 200, 150, 2] | `NETWORK_SHAPE`       | Network structure ([input, hidden1, hidden2, ..., output]) | [2, 100, 200, 150, 2] |
| `force_train`       | 强制训练开关（性能无提升时仍更新权重） | False                 | `force_train`         | Forced training switch (update weights even if no improvement) | False |
| `random_train`      | 随机更新开关（训练停滞时重置权重）    | False                 | `random_train`        | Random update switch (reset weights when training stagnates) | False |


## 核心函数说明 / Core Function Description
### 1. 数据标准化函数 / Data Normalization Functions
- `normalize(array)`：对二维数组按行标准化（避免梯度爆炸，处理除以 0 问题）  
  `normalize(array)`: Normalize 2D array row-wise (avoids gradient explosion, handles division by zero)  
- `vector_normalize(array)`：对一维向量标准化（用于偏置参数的归一化）  
  `vector_normalize(array)`: Normalize 1D vector (for bias parameter normalization)  

### 2. 激活函数 / Activation Functions
- `activation_ReLU(inputs)`：ReLU 激活函数（隐藏层用，将负值置为 0）  
  `activation_ReLU(inputs)`: ReLU activation function (used in hidden layers, sets negative values to 0)  
- `activation_softmax(inputs)`：Softmax 激活函数（输出层用，将结果转为概率）  
  `activation_softmax(inputs)`: Softmax activation function (used in output layer, converts results to probabilities)  

### 3. 损失与分类函数 / Loss & Classification Functions
- `precise_loss_function(predicted, real)`：连续损失计算（用于梯度更新）  
  `precise_loss_function(predicted, real)`: Continuous loss calculation (for gradient updates)  
- `loss_function(predicted, real)`：二值损失计算（用于判断训练是否提升）  
  `loss_function(predicted, real)`: Binary loss calculation (for judging training improvement)  
- `classify(probabilities)`：根据输出概率分类（取第二列概率四舍五入为整数标签）  
  `classify(probabilities)`: Classify based on output probabilities (rounds the 2nd column to integer labels)  

### 4. 辅助函数 / Auxiliary Function
- `get_final_layer_preAct_demands(predicted_values, target_vector)`：计算输出层前激活值的梯度需求  
  `get_final_layer_preAct_demands(predicted_values, target_vector)`: Calculate gradient demands for pre-activation values of the output layer  


## 类结构说明 / Class Structure Description
### 1. `Layer` 类（单个神经网络层） / `Layer` Class (Single Neural Network Layer)
| 方法名                  | 功能                                  | Method Name                  | Function                                  |
|-------------------------|---------------------------------------|------------------------------|-------------------------------------------|
| `__init__(n_inputs, n_neurons)` | 初始化层的权重（高斯分布）和偏置      | `__init__(n_inputs, n_neurons)` | Initialize layer weights (Gaussian distribution) and biases |
| `layer_forward(inputs)`  | 前向传播：计算输入的加权和 + 偏置     | `layer_forward(inputs)`      | Forward propagation: Calculate weighted sum of inputs + bias |
| `layer_backward(preweights_values, afterweights_demands)` | 反向传播：计算梯度并返回权重更新矩阵  | `layer_backward(preweights_values, afterweights_demands)` | Backpropagation: Calculate gradients and return weight adjustment matrix |
| `get_weight_adjust_matrix(preweights_values, afterweights_demands)` | 计算批次数据的权重调整矩阵            | `get_weight_adjust_matrix(preweights_values, afterweights_demands)` | Calculate weight adjustment matrix for batch data |

### 2. `Network` 类（完整神经网络） / `Network` Class (Complete Neural Network)
| 方法名                  | 功能                                  | Method Name                  | Function                                  |
|-------------------------|---------------------------------------|------------------------------|-------------------------------------------|
| `__init__(network_shape)` | 根据网络结构创建多层网络              | `__init__(network_shape)`     | Create multi-layer network based on network structure |
| `network_forward(inputs)` | 全网络前向传播：返回各层输出          | `network_forward(inputs)`     | Full-network forward propagation: Return outputs of all layers |
| `network_backward(layer_outputs, target_vector)` | 全网络反向传播：更新权重和偏置        | `network_backward(layer_outputs, target_vector)` | Full-network backpropagation: Update weights and biases |
| `one_batch_train(batch)` | 单批次训练：判断训练是否提升性能      | `one_batch_train(batch)`      | Single-batch training: Judge if training improves performance |
| `train(n_entries)`       | 多批次训练：计算提升率并调整训练策略  | `train(n_entries)`           | Multi-batch training: Calculate improvement rate and adjust training strategy |
| `random_update()`        | 随机更新权重：训练停滞时重置网络      | `random_update()`            | Random weight update: Reset network when training stagnates |


## 运行步骤 / Running Steps
1. 将 `neural_network.py` 和 `CreatedataAndPlot.py` 放在同一文件夹  
   Place `neural_network.py` and `CreatedataAndPlot.py` in the same folder  
2. 打开命令行，进入该文件夹，执行命令：  
   Open the command line, navigate to the folder, and run the command:  
   ```bash
   python neural_network.py
   ```
3. 按照命令行提示操作：  
   Follow the command line prompts:  
   - **选择初始网络**：会弹出初始分类效果的图，输入 `Y` 使用该网络，输入 `N` 重新生成  
     **Select Initial Network**: A graph of initial classification results will pop up. Enter `Y` to use the network, or `N` to regenerate  
   - **开始训练**：输入 `Y` 后，再输入训练数据总量（如 `5000` 表示 5 个批次）  
     **Start Training**: After entering `Y`, input the total number of training data entries (e.g., `5000` means 5 batches)  
   - **查看结果**：训练结束后，会自动弹出“真实分类”和“训练后分类”的对比图  
     **View Results**: After training, comparison graphs of "true classification" and "post-training classification" will pop up automatically  
   - **继续训练**：可重复输入 `Y` 和数据量，或输入 `N` 退出  
     **Continue Training**: Repeat entering `Y` and data amount to continue, or enter `N` to exit  


## 训练逻辑说明 / Training Logic Explanation
1. **初始验证**：网络先随机初始化权重，绘制初始分类效果，让用户选择是否使用  
   **Initial Verification**: The network first initializes weights randomly, plots initial classification results, and lets the user choose whether to use it  
2. **批次训练**：  
   **Batch Training**:  
   - 前向传播：计算输入数据的预测结果  
     Forward propagation: Calculate predicted results of input data  
   - 损失计算：对比预测与真实标签，计算损失值  
     Loss calculation: Compare predictions with real labels and calculate loss value  
   - 反向传播：若损失降低，更新权重；否则不更新（或强制更新）  
     Backpropagation: Update weights if loss decreases; otherwise, skip (or force update)  
3. **策略调整**：  
   **Strategy Adjustment**:  
   - 若训练提升率 < 5%：开启 `force_train`（强制更新权重）  
     If training improvement rate < 5%: Enable `force_train` (force weight updates)  
   - 若完全无提升：开启 `random_train`（随机重置权重）  
     If no improvement at all: Enable `random_train` (randomly reset weights)  


## 注意事项 / Notes
1. `CreatedataAndPlot.py` 必须存在，且需包含 `creat_data(num)`（生成数据）和 `plot_data(data, title)`（绘图）两个函数  
   `CreatedataAndPlot.py` must exist and contain two functions: `creat_data(num)` (generate data) and `plot_data(data, title)` (plot graphs)  
2. 若训练时内存不足，可减小 `BATCH_SIZE`（如改为 500）  
   If memory is insufficient during training, reduce `BATCH_SIZE` (e.g., change to 500)  
3. 输出层偏置不参与更新，是为了避免过拟合，若需调整可修改 `network_backward` 中的 `if i != 0` 条件  
   The output layer bias is not updated to avoid overfitting. To adjust this, modify the `if i != 0` condition in `network_backward`  


## 示例运行效果 / Example Running Effect
```
-----------------MAIN----------------------
-----------------TEST----------------------
-------------运行---------------------
# 弹出“Choose network”图
# Pop up "Choose network" graph
Use this network? (Y/N): Y
Train? (Y/N): Y
Enter the number of data entries used to train: 5000
Improved
----------------------------------------------
Improved
----------------------------------------------
...
Improvement rate: 80%
# 弹出“Right classification”和“After training”对比图
# Pop up comparison graphs of "Right classification" and "After training"
Train? (Y/N): N
```