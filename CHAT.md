# Hibiscus 对话实验

Hibiscus 的随机森林负责 Titanic 估分；gpt-oss-20b 通过 Ollama 做普通交流、澄清参数和调用预测。模型计算后的百分数由 Python 直接展示，不让语言模型重写。问答只保留最近六轮在进程内，不写日志。原有训练和竞赛流程不变。

1. 安装并运行 [Ollama](https://ollama.com/)，执行 `ollama pull gpt-oss:20b`。
2. 同 README 安装 Python 依赖，下载 Kaggle 的 `train.csv` 至 `data/`。
3. 运行 `python chat.py --style style.example.txt`。也可以加 `--once "你好"` 单次运行。
4. 试着说：「预测一位 22 岁男乘客，Mr，三等舱，票价 7.25，从 S 港登船，1 个兄弟姐妹或配偶、0 个父母或子女同行。」
5. 回归测试：`python -m unittest -v test_chat`；使用本地模拟服务，不需要 Ollama 权重。

表达偏好来自本地 style 文件，并不修改 gpt-oss 权重。后续若要微调，先准备有授权的对话样例和独立评测集，不把私人聊天或 Titanic 测试标签直接拿去训练。当前只走本机回环地址，没有联网搜索、命令执行、对外服务或 TokiChat 应用接入。
