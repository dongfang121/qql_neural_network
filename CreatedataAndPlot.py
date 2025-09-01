# 生成数据和可视化
import numpy as np
import math
import random
import matplotlib.pyplot as plot

NUM_OF_DATA = 10 # 10行数据

def tag_entry(x,y):
    if x**2 + y**2 < 1:
        tag = 0
    else:
        tag = 1
    return tag


def creat_data(num_of_data):
    # 创建一个空的 Python 列表 entry_list，
    # 用于临时存储生成的每条数据
    # （“entry” 指 “数据条目”，这里即单个数据样本）
    entry_list = []
    for i in range(num_of_data):
        # 生成-2~2的随机浮点数
        x = random.uniform(-2,2)
        y = random.uniform(-2,2)
        tag = tag_entry(x,y)
        entry = [x,y,tag]
        # entry = [x,y] # 没有tag
        entry_list.append(entry) # 将这条二维数据添加到列表 entry_list 中
    return np.array(entry_list) # 把列表转换成数组

#===========可视化=================
def plot_data(data, title):
    color = []
    for i in data[:,2]:# 所有行的第三个数据（从0开始排序，第0,1,2列）
        if i == 0:
            color.append("pink")
        else:
            color.append("green")
    plot.scatter(data[:,0], data[:,1], c=color) # c即颜色
    plot.title(title)
    plot.show()

#----------------------------
# 如果当前脚本是被直接运行的，就执行下面缩进的代码
# 区分 “脚本直接运行” 和 “脚本被作为模块导入” 两种场景，避免不必要的代码执行：
# 当你直接运行脚本时，通常希望执行一些测试、演示或主逻辑（比如你的代码中打印生成的数据）。
# 当这个脚本被其他脚本导入时（比如作为一个工具模块被复用），
# 通常不希望自动执行这些测试代码，只希望使用其中的函数（如 creat_data、tag_entry）。
if __name__ == "__main__":
    data = creat_data(NUM_OF_DATA)
    print(data)
    plot_data(data, "title")



