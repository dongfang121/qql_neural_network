import numpy as np
import copy
import math
# 将CreatedataAndPlot导入Neural networks
import CreatedataAndPlot as cp
BATCH_SIZE = 1000
LEARNING_RATE = 0.01 # 学习率
NETWORK_SHAPE = [2,100,200,150,2]
force_train = False

random_train = False
n_improved = 0
n_not_improved = 0

# 标准化函数
def normalize(array):
    # 步骤1：计算每行绝对值的最大值（可能包含0）
    max_number = np.max(np.absolute(array), axis=1, keepdims=True)
    # 步骤2：关键操作——修改 max_number 本身，消除其中的0
    # 逻辑：遍历 max_number 每个元素，若等于0则替换为1e-8，否则保持原数值
    max_number = np.where(max_number == 0, 1e-8, max_number)
    # 步骤3：计算缩放比例（此时 max_number 中已没有0，1/max_number 不会报错）
    scale_rate = 1 / max_number  # 这里不会有除以0，因为0已经被1e-8替换了
    norm = array * scale_rate
    return norm
# 向量标准化函数
def vector_normalize(array):
    # 步骤1：计算每行绝对值的最大值（可能包含0）
    max_number = np.max(np.absolute(array))
    # 步骤2：关键操作——修改 max_number 本身，消除其中的0
    # 逻辑：遍历 max_number 每个元素，若等于0则替换为1e-8，否则保持原数值
    max_number = np.where(max_number == 0, 1e-8, max_number)
    # 步骤3：计算缩放比例（此时 max_number 中已没有0，1/max_number 不会报错）
    scale_rate = 1 / max_number  # 这里不会有除以0，因为0已经被1e-8替换了
    norm = array * scale_rate
    return norm

# 激活函数,ReLU 函数的作用是将所有负值变为 0
def activation_ReLU(inputs):
    return np.maximum(0, inputs)

# 分类函数
def classify(probabilities):
    # 取所有行的第二列
    classification = np.rint(probabilities[:,1]) # rint，r,int，取整数
    return classification

# softmax激活函数
def activation_softmax(inputs):
    max_values = np.max(inputs, axis = 1,
                        keepdims = True # 保持维度信息，竖列或横排
                        )

    slided_inputs = inputs - max_values # 输入值减去最大值

    exp_values = np.exp(slided_inputs) # 指数值
    norm_base = np.sum(exp_values, axis = 1, keepdims = True)
    norm_values = exp_values/norm_base
    return norm_values

# 损失函数1
def precise_loss_function(predicted, real):
    # 定义矩阵形状（空矩阵），行数=输入数据的行数，两列
    real_matrix = np.zeros((len(real),2))
    print(real)
    real_matrix[:,1] = real
    real_matrix[:,0] = 1-real
    print(real_matrix)
    product = np.sum(predicted * real_matrix, axis = 1) # axis=1,横向相加
    return 1-product #  return 之后的代码会被 “跳过”，不会执行

# 损失函数2
def loss_function(predicted, real):
    # 定义矩阵形状（空矩阵），行数=输入数据的行数，两列
    condition = (predicted > 0.5)
    binary_predicted = np.where(condition, 1, 0)
    real_matrix = np.zeros((len(real),2))
    real_matrix[:,1] = real
    real_matrix[:,0] = 1-real
    product = np.sum(binary_predicted * real_matrix, axis = 1) # axis=1,横向相加
    return 1-product #  return 之后的代码会被 “跳过”，不会执行

# 需求函数
def get_final_layer_preAct_demands(predicted_values, target_vector):
    target = np.zeros((len(target_vector),2))
    target[:,1] = target_vector
    target[:,0] = 1 - target_vector
    for i in range(len(target_vector)):
        if np.dot(target[i], predicted_values[i]) > 0.5:
            target[i] = np.array([0,0])
        else:
            target[i]  = (target[i] - 0.5) * 2
    return target


# 定义一个层类（面向对象的层）
class Layer:
    def __init__(self, n_inputs, n_neurons):
        self.weights = np.random.randn(n_inputs, n_neurons)
        self.biases = np.random.randn(n_neurons)
    def layer_forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases
        # self.output = activation_ReLU(sum1)
        return self.output
    # def get_weight_adjust_matrix(self, preweights_values, afterweights_demands):
    #     plain_weights = np.full(self.weights.shape, 1)
    #     weights_adjust_matrix = np.full(self.weights.shape, 0)
    #     plain_weights = plain_weights.T
    #     for i in range(BATCH_SIZE):
    #         weights_adjust_matrix += (plain_weights.T * preweights_values[i,:]).T * afterweights_demands[i,:]
    #         weights_adjust_matrix = weights_adjust_matrix/BATCH_SIZE
    #         return weights_adjust_matrix
    def layer_backward(self, preweights_values, afterweights_demands):
        preweights_demands = np.dot(afterweights_demands, self.weights.T)

        condition = (preweights_values > 0)
        value_derivatives = np.where(condition, 1, 0)
        preActs_demands = value_derivatives * preweights_demands
        norm_preActs_demands = normalize(preActs_demands)
        weight_adjust_matrix = self.get_weight_adjust_matrix(preweights_values, afterweights_demands)
        norm_weight_adjust_matrix = normalize(weight_adjust_matrix)
        return (norm_preActs_demands, norm_weight_adjust_matrix)

    def get_weight_adjust_matrix(self, preweights_values, afterweights_demands):
        plain_weights = np.full(self.weights.shape, 1) # 同样的形状
        weights_adjust_matrix = np.full(self.weights.shape,0.0) # 建立全为0的矩阵
        plain_weights_T = plain_weights.T # .T转置
        for i in range(BATCH_SIZE):
            weights_adjust_matrix += (plain_weights.T * preweights_values[i,:]).T * afterweights_demands[i, :]# 第i行所有列
        weights_adjust_matrix = weights_adjust_matrix/BATCH_SIZE
        return weights_adjust_matrix

# 定义一个网络类（面向对象的网络）
class Network:
    def __init__(self, network_shape):
        # 这个实例需要有一个 shape 属性，它的值是传入的 network_shape
        self.shape = network_shape
        self.layers = []
        for i in range(len(network_shape)-1): #权重矩阵层数较神经元层数少一个
            # i = 0,1,2,3
            # 对应神经元个数2,3,4,2
            layer = Layer(network_shape[i], network_shape[i+1])
            self.layers.append(layer)
    # 前馈运算
    def network_forward(self, inputs):
        outputs = [inputs]
        for i in range(len(self.layers)):
            layer_sum = self.layers[i].layer_forward(outputs[i])
            if i < len(self.layers)-1:
                layer_output = activation_ReLU(layer_sum)
                layer_output = normalize(layer_output) # 标准化 0-1
            else:
                layer_output = activation_softmax(layer_sum)
            outputs.append(layer_output)
        # print(outputs)
        return outputs
    # 反向传播函数
    def network_backward(self, layer_outputs, target_vector):
        backup_network = copy.deepcopy(self) # 备用网络
        preAct_demands = get_final_layer_preAct_demands(layer_outputs [-1], target_vector)
        for i in range(len(self.layers)): # 有几层，循环几次
            layer = backup_network.layers[len(self.layers)-(1+i)] # 倒序
            # 最后一层biases不修正，避免过拟合
            if i != 0:
                layer.biases += LEARNING_RATE * np.mean(preAct_demands, axis = 0) # 竖着取平均
                layer.biases = vector_normalize(layer.biases)
            outputs = layer_outputs[len(layer_outputs)-(2+i)]
            results_list = layer.layer_backward(outputs, preAct_demands)
            preAct_demands = results_list[0]
            weights_adjust_matrix = results_list[1]
            layer.weights += LEARNING_RATE * weights_adjust_matrix
            layer.weights = normalize(layer.weights)
        return backup_network

    # 单批次训练
    def one_batch_train(self, batch):
        global force_train, random_train, n_improved, n_not_improved
        inputs = batch[:, (0, 1)]  # 所有行的前两列
        targets = copy.deepcopy(batch[:, 2]).astype(int)  # 标准答案，整数
        outputs = self.network_forward(inputs)
        precise_loss = precise_loss_function(outputs[-1], targets)
        loss = loss_function(outputs[-1], targets)
        if np.mean(precise_loss) <= 0.1:
            print("No need for training")
        else:
            backup_network = self.network_backward(outputs, targets)
            backup_outputs = backup_network.network_forward(inputs)
            backup_precise_loss = precise_loss_function(backup_outputs[-1], targets)
            backup_loss = loss_function(backup_outputs[-1], targets)

            if np.mean(precise_loss) >= np.mean(backup_precise_loss) or np.mean(loss) >= np.mean(backup_loss):
                for i in range(len(self.layers)):
                    self.layers[i].weights = backup_network.layers[i].weights.copy()
                    self.layers[i].biases = backup_network.layers[i].biases.copy()
                print("Improved")
                n_improved += 1
            else:
                if force_train == True:
                    for i in range(len(self.layers)):
                        self.layers[i].weights = backup_network.layers[i].weights.copy()
                        self.layers[i].biases = backup_network.layers[i].biases.copy()
                    print("Force train")
                if random_train == True:
                    self.random_update()
                    print("Random update")
                else:
                    print("No improvement")
                n_not_improved += 1
        print("----------------------------------------------")

    # 多批次训练
    def train(self, n_entries):
        global force_train, random_train, n_improved, n_not_improved
        # force_train = False
        # random_train = False
        n_improved = 0
        n_not_improved = 0

        n_batches = math.ceil(n_entries/BATCH_SIZE) # ceil, 向上取整；floor，向下取整
        for i in range(n_batches):
            batch = cp.creat_data(BATCH_SIZE)
            self.one_batch_train(batch)
        improvement_rate = n_improved / (n_improved + n_not_improved)
        print("Improvement rate:")
        print(format(improvement_rate, ".0%"))
        if improvement_rate < 0.05:
            force_train = True
        else:
            force_train = False
        if n_improved == 0:
            random_train = True # 随机更新
        else:
            random_train = False

        data = cp.creat_data(100) # 用新生成的数据验证
        cp.plot_data(data, "Right classification")
        inputs = data[:, (0,1)]
        outputs = self.network_forward(inputs)
        classification = classify(outputs[-1])
        data[:, 2] = classification
        cp.plot_data(data, "After training")

    # 随机更新
    def random_update(self):
        random_network = Network(NETWORK_SHAPE)
        for i in range(len(self.layers)):
            weights_change = random_network.layers[i].weights
            biases_change = random_network.layers[i].biases
            self.layers[i].weights += weights_change
            self.layers[i].biases += biases_change




print("-----------------MAIN----------------------")

def main():
    data = cp.creat_data(BATCH_SIZE) # 生成数据，试验网络效果如何

    # 选择起始网络
    use_this_network = "n" # no
    while use_this_network != "Y" and use_this_network != "y":
        network = Network(NETWORK_SHAPE)
        inputs = data[:, (0, 1)]
        outputs = network.network_forward(inputs)
        classification = classify(outputs[-1])
        data[:, 2] = classification
        cp.plot_data(data, "Choose network")
        use_this_network = input("Use this network? (Y/N):\n")
    # 进行训练
    do_train = input("Train? (Y/N):\n")
    while do_train == "Y" or do_train == "y" or do_train.isnumeric() == True:
        if do_train.isnumeric() == True:
            n_entries = int(do_train)
        else:
            n_entries = int(input("Enter the number of data entries used to train:\n"))
        network.train(n_entries)
        do_train = input("Train? (Y/N):\n")
# 演示训练效果
    inputs = data[:, (0, 1)]
    outputs = network.network_forward(inputs)
    classification = classify(outputs[-1])
    data[:, 2] = classification
    cp.plot_data(data, "After training")

print("-----------------TEST----------------------")
# if __name__ == "__main__":
#     main()
def test():
    pass

print("-------------运行---------------------")
main()
