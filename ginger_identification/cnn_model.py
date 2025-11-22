import numpy as np
import tensorflow as tf
import os
import math
from Evaluation_indexes import *
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
print("Tensorflow version " + tf.__version__)
tf.set_random_seed(0)

from NIR_processing import *

def cnn_label(label):
    new_label = []
    for i in range(len(label)):
        if label[i] == 0:
            new_label.append([0,0,1])
        elif label[i] == 1:
            new_label.append([0,1,0])
        else:
            new_label.append([1,0,0])
    return new_label

def weight_variable(shape):
    initial = tf.truncated_normal(shape, stddev=0.1)  # 截断正态分布，此函数原型为尺寸、均值、标准差
    return tf.Variable(initial)

def bias_variable(shape):
    initial = tf.constant(0.1, shape=shape)
    return tf.Variable(initial)

def conv1d(x, W):
    return tf.nn.conv1d(x, W, 6, padding='SAME')  # strides第0位和第3为一定为1，剩下的是卷积的横向和纵向步长

def max_pool(x):
    return tf.nn.pool(x, window_shape=[2], pooling_type="AVG", padding='SAME')

def CNN_mode(tr_set,tr_y,te_set,te_y,y_label):#保持不变
    flag = 1
    while flag == 1:  # 判别，剔除不收敛模型
        x = tf.placeholder("float", shape=[None, 576])
        y_ = tf.placeholder("float", shape=[None, 3])
        step = tf.placeholder(tf.int32)

        # 图像转化为一个四维张量，第一个参数代表样本数量，-1表示不定，第二三参数代表图像尺寸，最后一个参数代表图像通道数
        x_image = tf.reshape(x, [-1, 576, 1])

        #    第一层卷积加池化
        w_conv1 = weight_variable([5, 1, 32])  # 第一二参数值得卷积核尺寸大小，即patch，第三个参数是图像通道数，第四个参数是卷积核的数目，代表会出现多少个卷积特征
        b_conv1 = bias_variable([32])

        h_conv1 = tf.nn.relu(conv1d(x_image, w_conv1) + b_conv1)
        h_pool1 = max_pool(h_conv1)

        # 第二层卷积加池化
        w_conv2 = weight_variable([5, 32, 64])  # 多通道卷积，卷积出64个特征
        b_conv2 = bias_variable([64])

        h_conv2 = tf.nn.relu(conv1d(h_pool1, w_conv2) + b_conv2)
        h_pool2 = max_pool(h_conv2)

        # 原图像尺寸28*28，第一轮图像缩小为14*14，共有32张，第二轮后图像缩小为7*7，共有64张

        w_fc1 = weight_variable([16 * 64, 1024])
        b_fc1 = bias_variable([1024])

        h_pool2_flat = tf.reshape(h_pool2, [-1, 16 * 64])  # 展开，第一个参数为样本数量，-1未知
        f_fc1 = tf.nn.relu(tf.matmul(h_pool2_flat, w_fc1) + b_fc1)

        # dropout操作，减少过拟合
        keep_prob = tf.placeholder(tf.float32)
        h_fc1_drop = tf.nn.dropout(f_fc1, keep_prob)

        w_fc2 = weight_variable([1024, 3])
        b_fc2 = bias_variable([3])
        Ylogits = tf.matmul(h_fc1_drop, w_fc2) + b_fc2
        y = tf.nn.softmax(Ylogits)

        # cross-entropy loss function (= -sum(Y_i * log(Yi)) ), normalised for batches of 100  images
        # TensorFlow provides the softmax_cross_entropy_with_logits function to avoid numerical stability
        # problems with log(0) which is NaN
        cross_entropy = tf.nn.softmax_cross_entropy_with_logits(logits=Ylogits, labels=y_)
        cross_entropy = tf.reduce_mean(cross_entropy) * 100

        # accuracy of the trained model, between 0 (worst) and 1 (best)
        correct_prediction = tf.equal(tf.argmax(y, 1), tf.argmax(y_, 1))
        accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))

        # training step
        # the learning rate is: # 0.0001 + 0.003 * (1/e)^(step/2000)), i.e. exponential decay from 0.003->0.0001
        lr = 0.0001 + tf.train.exponential_decay(0.003, step, 2000, 1 / math.e)
        train_step = tf.train.AdamOptimizer(lr).minimize(cross_entropy)

        sess = tf.InteractiveSession()
        sess.run(tf.initialize_all_variables())

        acc = []
        crosse = []
        for i in range(100):
            for k in range(10):
                n = i * 10 + k

                [a, c] = sess.run([accuracy, cross_entropy],
                                          feed_dict={x: tr_set, y_: tr_y, step: n, keep_prob: 1.0})
                acc.append(a)
                crosse.append(c)
                # print( "第"+str(i) + "test: accuracy:" + str(a) + " loss: " + str(c))  # 预处理的测试准确率及损失值
                bbconv1 = sess.run(b_conv1)
                train_step.run(feed_dict={x: tr_set, y_: tr_y, step: n, keep_prob: 0.5})
                bbconv1 = sess.run(b_conv1)
                maxacc = max(acc)
        if maxacc > 0.9:  # 检测训练集的准确率，剔除不收敛的训练模型

            [a, predict] = sess.run([accuracy, y],
                                    feed_dict={x: te_set, y_: te_y, step: i, keep_prob: 1.0})  # 预测集的准确率及结果
            print(a)
            new_result = []
            for i in range(len(predict)):  # 将预测结果统一化为标签形式
                if predict[i][2] >= predict[i][1] and predict[i][2] >= predict[i][0]:
                    new_result.append(0)
                if predict[i][1] >= predict[i][2] and predict[i][1] >= predict[i][0]:
                    new_result.append(1)
                if predict[i][0] >= predict[i][2] and predict[i][0] >= predict[i][1]:
                    new_result.append(2)

            print(new_result)
            print(y_label)


            print(classification_report(y_label, new_result, digits=4))
            flag = 0
        tf.reset_default_graph()
        sess.close()  # 释放显卡内存，tensorflow-gpu会占满
    return predict#预测结果与模型准确率