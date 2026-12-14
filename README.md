## YOLOV7：You Only Look Once目标检测模型在pytorch当中的实现
---

## 目录
1. [仓库更新 Top News](#仓库更新)
2. [相关仓库 Related code](#相关仓库)
3. [性能情况 Performance](#性能情况)
4. [所需环境 Environment](#所需环境)
5. [文件下载 Download](#文件下载)
6. [训练步骤 How2train](#训练步骤)
7. [预测步骤 How2predict](#预测步骤)
8. [评估步骤 How2eval](#评估步骤)
9. [参考资料 Reference](#Reference)

## Top News
**`2022-07`**:**仓库创建，支持step、cos学习率下降法、支持adam、sgd优化器选择、支持学习率根据batch_size自适应调整、新增图片裁剪、支持多GPU训练、支持各个种类目标数量计算、支持heatmap、支持EMA。**  

## 相关仓库
| 模型 | 路径 |
| :----- | :----- |
YoloV3 | https://github.com/bubbliiiing/yolo3-pytorch  
Efficientnet-Yolo3 | https://github.com/bubbliiiing/efficientnet-yolo3-pytorch  
YoloV4 | https://github.com/bubbliiiing/yolov4-pytorch
YoloV4-tiny | https://github.com/bubbliiiing/yolov4-tiny-pytorch
Mobilenet-Yolov4 | https://github.com/bubbliiiing/mobilenet-yolov4-pytorch
YoloV5-V5.0 | https://github.com/bubbliiiing/yolov5-pytorch
YoloV5-V6.1 | https://github.com/bubbliiiing/yolov5-v6.1-pytorch
YoloX | https://github.com/bubbliiiing/yolox-pytorch
YoloV7 | https://github.com/bubbliiiing/yolov7-pytorch
YoloV7-tiny | https://github.com/bubbliiiing/yolov7-tiny-pytorch

## 性能情况
| 训练数据集 | 权值文件名称 | 测试数据集 | 输入图片大小 | mAP 0.5:0.95 | mAP 0.5 |
| :-----: | :-----: | :------: | :------: | :------: | :-----: |
| COCO-Train2017 | [yolov7_weights.pth](https://github.com/bubbliiiing/yolov7-pytorch/releases/download/v1.0/yolov7_weights.pth) | COCO-Val2017 | 640x640 | 50.7 | 69.2
| COCO-Train2017 | [yolov7_x_weights.pth](https://github.com/bubbliiiing/yolov7-pytorch/releases/download/v1.0/yolov7_x_weights.pth) | COCO-Val2017 | 640x640 | 52.4 | 70.5

## 所需环境
The proposed network was implemented and evaluated using the following environment:
Python 3.9，PyTorch 2.5.1，CUDA 11.8
The required Python packages and their corresponding versions are listed in the requirements.txt file. To reproduce the experiments, users should first configure the software environment and install the required dependencies before running the training and evaluation scripts.。

## 文件下载
训练所需的权值可在百度网盘中下载。  
链接: https://pan.baidu.com/s/124uNL4JaXDUJin3-VkIT6w?pwd=ng5p     
提取码: ng5p    

VOC数据集下载地址如下，里面已经包括了训练集、测试集、验证集（与测试集一样），无需再次划分：  
链接: https://pan.baidu.com/s/11TYw2icm00iALqdCecvrSA?pwd=tsgf     
提取码: tsgf   

## 训练步骤
### a、训练数据集
1. 数据集的准备   
**本文使用VOC格式数据进行训练，训练前需要准备数据集包括潜在滑坡标注样本以及相应辅助坡度数据集，数据集样例下载路径在文件下载部分  

2. 数据集的处理   
修改voc_annotation.py里面的参数配置，包括分类文件的路径、滑坡样本数据集路径以及训练集和测试集的比例，最后运行voc_annotation.py生成根目录下的2007_train.txt和2007_val.txt。
同样的，修改voc_annotation_slope.py里面的参数配置，包括分类文件的路径、坡度辅助样本数据集路径以及训练集和测试集的比例，最后运行voc_annotation_slope.py生成根目录下的2007_train_slope.txt和2007_val_slope.txt。

3. 修改train.py文件里面的参数，
   train.py 文件主要用于配置和执行 YOLOv7 模型的训练过程，主要包括预训练权重、输入图像尺寸、训练轮数、批次大小、优化器及学习率等参数的设置。
   
4. 开始网络训练   
直接运行train.py即可开始训练。   

5. 训练结果预测   
训练结果预测需要用到两个文件，分别是yolo.py和predict.py。我们首先需要去yolo.py里面修改model_path以及classes_path，这两个参数必须要修改。   
**model_path指向训练好的权值文件，在logs文件夹里。   
classes_path指向检测类别所对应的txt。**   
完成修改后就可以运行predict.py进行检测了。运行后输入图片路径即可检测。
6. 地理分割评估
   为评估所提模型的空间泛化能力，我们采用地理分隔的数据划分开展了一项额外实验。将研究区划分为训练区域和测试区域，并在两者之间设置中间缓冲区。缓冲区内的样本被排除，以降低空间依赖性以及潜在的信息泄漏。最终数据集包含800个训练图像块和100个测试图像块。

7. 程序运行出现问题欢迎随时交流，邮箱：zdx1601386842@163.com
