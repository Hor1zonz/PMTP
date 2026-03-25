# 基于DecoderLayer的transformer结构的适配，除了上述文件的修改，还需要改以下几个部分:
    A.config.json中增加image token index
    ![alt text](image.png)
    B.投机解码要支持当前NTP 的model_type
    ![alt text](image-1.png)
    ![alt text](image-2.png)
    C.主体模型load权重时忽略mtp部分
    ![alt text](image-3.png)